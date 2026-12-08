"""Cloud Vision client for waste classification and installation assistance.

One request carries the full camera frame (for the badge) and a padded waste
crop. The service always returns a usable result and falls back to YOLO's
class when Gemini/Groq is missing or unavailable. Gemini is preferred; Groq is
kept as an automatic rollback provider.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from config import get_config
from event_logic import fallback_category, normalize_category
from utils import BadgeInfo, WastePick, safe_crop

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VisionResult:
    student_name: Optional[str]
    class_name: Optional[str]
    badge_found: bool
    waste_name: str
    category: str
    confidence: float
    source: str
    raw: Optional[dict] = None
    material_family: Optional[str] = None
    object_bbox: Optional[tuple[float, float, float, float]] = None


class VisionService:
    def __init__(
        self,
        provider_override: Optional[str] = None,
        retry_attempts: int = 3,
    ) -> None:
        cfg = get_config()
        requested_value = provider_override or cfg.vision_provider
        requested = requested_value if requested_value in {"gemini", "groq"} else "gemini"
        if requested == "gemini" and cfg.gemini_api_key.strip():
            self.provider = "gemini"
            self._api_key = cfg.gemini_api_key.strip()
            self._model = cfg.gemini_model
            self._timeout = cfg.gemini_timeout_seconds
            self._thinking_level = cfg.gemini_thinking_level
        elif cfg.groq_api_key.strip():
            self.provider = "groq"
            self._api_key = cfg.groq_api_key.strip()
            self._model = cfg.groq_model
            self._timeout = cfg.groq_timeout_seconds
            self._thinking_level = ""
            if requested == "gemini":
                logger.warning("Gemini key is empty; using Groq rollback provider")
        elif cfg.gemini_api_key.strip():
            self.provider = "gemini"
            self._api_key = cfg.gemini_api_key.strip()
            self._model = cfg.gemini_model
            self._timeout = cfg.gemini_timeout_seconds
            self._thinking_level = cfg.gemini_thinking_level
        else:
            self.provider = requested
            self._api_key = ""
            self._model = cfg.gemini_model if requested == "gemini" else cfg.groq_model
            self._timeout = (
                cfg.gemini_timeout_seconds if requested == "gemini"
                else cfg.groq_timeout_seconds
            )
            self._thinking_level = cfg.gemini_thinking_level if requested == "gemini" else ""
        self.enabled = bool(self._api_key)
        self._retry_attempts = max(1, int(retry_attempts))
        self._client = None
        if not self.enabled:
            logger.warning("No cloud vision key is configured — using local fallback")
            return
        try:
            import httpx  # type: ignore
            if self.provider == "gemini":
                self._client = httpx.Client(
                    base_url="https://generativelanguage.googleapis.com/v1beta",
                    headers={"x-goog-api-key": self._api_key},
                    timeout=self._timeout,
                )
            else:
                self._client = httpx.Client(
                    base_url="https://api.groq.com/openai/v1",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    timeout=self._timeout,
                )
        except Exception as exc:
            logger.error("%s client init failed: %s", self.provider, exc)
            self.enabled = False

    def _request_json(
        self,
        prompt: str,
        images: list[np.ndarray],
        *,
        temperature: float,
        max_tokens: int,
    ) -> dict:
        if self._client is None:
            raise RuntimeError("cloud vision client is disabled")
        encoded = [
            _encode_jpeg(image, max_width=width, quality=quality)
            for image, width, quality in (
                (images[0], 768 if len(images) > 1 else 1280, 76 if len(images) > 1 else 84),
                *((image, 512, 82) for image in images[1:]),
            )
        ]
        if self.provider == "gemini":
            parts: list[dict] = [{"text": prompt}]
            parts.extend(
                {"inline_data": {"mime_type": "image/jpeg", "data": data}}
                for data in encoded
            )
            request_body = {
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {
                    "temperature": temperature,
                    "maxOutputTokens": max_tokens,
                    "responseMimeType": "application/json",
                },
            }
            if self._model.startswith("gemini-3.8"):
                # 3.8 defaults to medium thinking. Waste localisation is a
                # latency-sensitive visual task, for which Google recommends
                # the supported low level rather than disabling thinking.
                request_body["generationConfig"]["thinkingConfig"] = {
                    "thinkingLevel": (
                        self._thinking_level
                        if self._thinking_level in {"low", "medium", "high"}
                        else "low"
                    )
                }
            response = None
            retry_attempts = max(1, int(getattr(self, "_retry_attempts", 3)))
            for attempt in range(retry_attempts):
                response = self._client.post(
                    f"/models/{self._model}:generateContent",
                    json=request_body,
                )
                if (
                    response.status_code not in {429, 500, 502, 503, 504}
                    or attempt == retry_attempts - 1
                ):
                    break
                delay = 0.4 * (2 ** attempt)
                logger.warning(
                    "Gemini transient HTTP %s; retrying in %.1fs",
                    response.status_code,
                    delay,
                )
                time.sleep(delay)
            assert response is not None
            response.raise_for_status()
            payload = response.json()
            content = payload["candidates"][0]["content"]["parts"][0]["text"]
        else:
            content_parts: list[dict] = [{"type": "text", "text": prompt}]
            content_parts.extend(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{data}"},
                }
                for data in encoded
            )
            request_body = {
                    "model": self._model,
                    "temperature": temperature,
                    "max_completion_tokens": max_tokens,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": content_parts}],
                }
            response = None
            retry_attempts = max(1, int(getattr(self, "_retry_attempts", 1)))
            for attempt in range(retry_attempts):
                response = self._client.post("/chat/completions", json=request_body)
                if (
                    response.status_code not in {429, 500, 502, 503, 504}
                    or attempt == retry_attempts - 1
                ):
                    break
                try:
                    retry_after = float(response.headers.get("retry-after", ""))
                except (TypeError, ValueError):
                    retry_after = 2.5 * (attempt + 1)
                delay = min(8.0, max(1.0, retry_after))
                logger.warning(
                    "Groq transient HTTP %s; retrying in %.1fs",
                    response.status_code,
                    delay,
                )
                time.sleep(delay)
            assert response is not None
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
        return _parse_json(content)

    def analyze(
        self,
        frame: np.ndarray,
        waste: WastePick,
        local_badge: BadgeInfo,
        reflectance_hint: Optional[dict] = None,
    ) -> VisionResult:
        fallback = self._fallback(waste, local_badge)
        if not self.enabled or self._client is None:
            return fallback

        crop = safe_crop(frame, waste.bbox, padding=0.25)
        try:
            data = self._request_json(
                _PROMPT.format(
                    yolo_hint=waste.class_name,
                    reflectance_hint=json.dumps(
                        reflectance_hint or {"available": False}, ensure_ascii=False
                    ),
                ),
                [frame, crop],
                temperature=0.1,
                max_tokens=350,
            )
        except Exception as exc:
            logger.error("%s vision request failed: %s", self.provider, exc)
            return fallback

        student_name = _clean_optional(data.get("student_name"))
        class_name = _clean_optional(data.get("class_name"))
        badge_found = bool(data.get("badge_found") and student_name and class_name)
        if not badge_found and local_badge.found:
            student_name = local_badge.student_name
            class_name = local_badge.class_name
            badge_found = True

        waste_name = _clean_optional(data.get("waste_name")) or waste.class_name
        category = normalize_category(str(data.get("category", "")))
        if category == "unknown":
            category = fallback_category(waste.class_name)
        try:
            confidence = min(1.0, max(0.0, float(data.get("confidence", waste.confidence))))
        except (TypeError, ValueError):
            confidence = waste.confidence
        return VisionResult(
            student_name=student_name,
            class_name=class_name,
            badge_found=badge_found,
            waste_name=waste_name,
            category=category,
            confidence=confidence,
            source=self.provider,
            raw=data,
            material_family=_clean_optional(data.get("material_family")),
        )

    def classify_waste(self, frame: np.ndarray, waste: WastePick) -> VisionResult:
        """Classify one stable detector crop without blocking the camera loop."""
        fallback = self._fallback(waste, BadgeInfo(None, None, False))
        if not self.enabled or self._client is None or frame is None or frame.size == 0:
            return fallback
        crop = safe_crop(frame, waste.bbox, padding=0.18)
        if crop.size == 0:
            return fallback
        try:
            data = self._request_json(
                _WASTE_ONLY_PROMPT.format(yolo_hint=waste.class_name),
                [frame, crop],
                temperature=0.0,
                max_tokens=180,
            )
            if data.get("object_present") is not True:
                return fallback
            object_bbox = _validated_bbox(data.get("bbox"))
            if object_bbox is None:
                return fallback
            waste_name = _clean_optional(data.get("waste_name")) or waste.class_name
            category = normalize_category(str(data.get("category", "")))
            if category == "unknown":
                category = fallback_category(waste.class_name)
            try:
                confidence = min(1.0, max(0.0, float(data.get("confidence", waste.confidence))))
            except (TypeError, ValueError):
                confidence = waste.confidence
            return VisionResult(
                student_name=None,
                class_name=None,
                badge_found=False,
                waste_name=waste_name,
                category=category,
                confidence=confidence,
                source=f"{self.provider}_live_crop",
                raw=data,
                material_family=_clean_optional(data.get("material_family")),
                object_bbox=object_bbox,
            )
        except Exception as exc:
            logger.warning("%s live waste classification failed: %s", self.provider, exc)
            return fallback

    def identify_student(self, frame: np.ndarray) -> BadgeInfo:
        """Read the badge before disposal so the kiosk can greet the student.

        This is deliberately rate-limited by the caller and only runs while a
        person is visible.  It never infers identity from a face.
        """
        if not self.enabled or self._client is None or frame is None or frame.size == 0:
            return BadgeInfo(None, None, False)
        try:
            data = self._request_json(
                _BADGE_PROMPT,
                [frame],
                temperature=0.0,
                max_tokens=180,
            )
            student_name = _clean_optional(data.get("student_name"))
            class_name = _clean_optional(data.get("class_name"))
            found = bool(data.get("badge_found") and student_name and class_name)
            if not found:
                return BadgeInfo(None, None, False)
            return BadgeInfo(student_name, class_name, True, raw_text=json.dumps(data, ensure_ascii=False))
        except Exception as exc:
            logger.warning("%s badge pre-scan failed: %s", self.provider, exc)
            return BadgeInfo(None, None, False)

    def locate_bin_mouths(self, frame: np.ndarray) -> Optional[dict]:
        """Locate two real trash-bin mouths once during installation.

        The returned polygons use normalized image coordinates. Strict local
        geometry checks reject malformed or hallucinated responses.
        """
        if not self.enabled or self._client is None or frame is None or frame.size == 0:
            return None
        try:
            data = self._request_json(
                _BIN_PROMPT,
                [frame],
                temperature=0.0,
                max_tokens=300,
            )
            if not data.get("two_bins_visible") or float(data.get("confidence", 0)) < 0.55:
                return None
            left = _validated_polygon(data.get("image_left_mouth"))
            right = _validated_polygon(data.get("image_right_mouth"))
            if left is None or right is None:
                return None
            left_cx = sum(p[0] for p in left) / len(left)
            right_cx = sum(p[0] for p in right) / len(right)
            if left_cx >= right_cx or right_cx - left_cx < 0.15:
                return None
            left_category = normalize_category(str(data.get("image_left_category", "")))
            right_category = normalize_category(str(data.get("image_right_category", "")))
            # This installation uses exactly one organic and one inorganic
            # bin. If the handwritten labels are not readable, geometry still
            # remains useful and the project default is explicit.
            if {left_category, right_category} != {"organic", "inorganic"}:
                left_category, right_category = "organic", "inorganic"
            return {
                "image_left": left,
                "image_right": right,
                "image_left_category": left_category,
                "image_right_category": right_category,
                "confidence": min(1.0, max(0.0, float(data.get("confidence", 0)))),
                "partly_occluded": bool(data.get("partly_occluded", False)),
                "source": self.provider,
            }
        except Exception as exc:
            logger.warning("%s bin locator failed: %s", self.provider, exc)
            return None

    @staticmethod
    def _fallback(waste: WastePick, badge: BadgeInfo) -> VisionResult:
        return VisionResult(
            student_name=badge.student_name if badge.found else None,
            class_name=badge.class_name if badge.found else None,
            badge_found=badge.found,
            waste_name=waste.class_name,
            category=fallback_category(waste.class_name),
            confidence=waste.confidence,
            source="local_fallback",
        )


_PROMPT = """You analyze a smart school trash-bin camera. These are two views
from the SAME moment: image 1 is the full scene and image 2 is a tight crop of
the waste. Your main task is to identify the physical waste item in image 2.
Separately, read a student badge from image 1 only when it is truly visible.
The local detector hint is {yolo_hint!r}; use it as supporting evidence, not as
unquestionable truth.

Optional optical material evidence from a calibrated display-light scan is:
{reflectance_hint}. Treat it only as supporting material evidence. If it says
available=false or valid=false, ignore it. Never let it override what is
clearly visible by itself.

Return ONLY one JSON object with these exact keys:
{{"badge_found": true, "student_name": "...", "class_name": "...",
  "waste_name": "Vietnamese common name", "category": "organic|inorganic",
  "material_family": "food|fruit|vegetable|leaf|paper|cardboard|plastic|glass|metal|mixed|unknown",
  "confidence": 0.0}}

Rules: organic means food scraps, leaves, fruit/vegetable matter and other
biodegradable waste. Everything else such as plastic, glass, metal, paper and
cardboard is inorganic for this two-bin project. waste_name must describe the
actual visible object, not merely repeat the detector hint. If the precise item
is unclear, use a conservative Vietnamese description such as "rác không rõ"
and still choose the most likely category. confidence is confidence in WASTE
classification only.

Vietnamese school badges often contain a school header such as "TRƯỜNG THCS VÀ
THPT TRẦN ĐẠI NGHĨA" plus a separate student-name field. NEVER return the school
name as student_name. The student's personal name is normally the large green
text in the lower/left field (for example "HÀ VY"), and the class is the short
green code beside it (for example "7A7"). Read rotated text in its natural
orientation. Never invent badge text: if the personal-name field or class field
is not legible, absent, too small, occluded, or only a person's face/clothing is
visible, use badge_found=false and null for both badge fields. A face is NEVER
enough to infer a name or class. Never copy a name from prior examples.
confidence is a number from 0 to 1."""


_WASTE_ONLY_PROMPT = """Bạn nhận hai ảnh cùng thời điểm từ robot phân loại rác
học đường. Ảnh 1 là toàn cảnh; ảnh 2 là crop chuyển động và có thể chứa cả tay
hoặc crop chưa chuẩn. Chỉ xác định MỘT vật rời đang được học sinh cầm, di chuyển
hoặc đưa về phía miệng thùng. Gợi ý detector local là {yolo_hint!r}, nhưng có
thể sai hoàn toàn nên không được sao chép nhãn nếu hình ảnh không xác nhận.

Chỉ trả về đúng một JSON object:
{{"object_present":true, "waste_name":"tên ngắn bằng tiếng Việt", "category":"organic|inorganic|unknown",
"material_family":"food|fruit|vegetable|leaf|paper|cardboard|plastic|glass|metal|mixed|unknown",
"confidence":0.0, "bbox":[x1,y1,x2,y2]}}

bbox phải bao đúng vật chính trên ẢNH 1, tọa độ chuẩn hóa 0..1. Không bao người,
bàn tay hoặc toàn bộ ảnh. Hai thân thùng, miệng thùng, màn hình, mặt bàn, nền,
điện thoại đặt yên và hai tờ giấy ghi HỮU CƠ/VÔ CƠ dán trên thùng là cấu trúc
cố định, TUYỆT ĐỐI không phải vật rác candidate. Nếu chỉ thấy tay/người/thùng,
hoặc không có một vật rời rõ ràng đang được cầm/di chuyển, trả object_present=false,
waste_name="không có vật", category="unknown", material_family="unknown",
confidence=0 và bbox=null. Nếu bbox không chắc chắn thì cũng phải trả
object_present=false; không bịa nhãn cụ thể.

organic chỉ gồm thức ăn thừa, lá, trái cây, rau củ và chất dễ phân hủy. Nhựa,
kim loại, thủy tinh, giấy, carton và bao bì hỗn hợp là inorganic trong hệ hai
thùng này. Không mô tả người, bàn tay hay hậu cảnh."""


_BADGE_PROMPT = """Read the student's wearable school badge in this image.
Return ONLY JSON with exactly these keys:
{"badge_found": true, "student_name": "...", "class_name": "..."}

The school header may say "TRƯỜNG THCS VÀ THPT TRẦN ĐẠI NGHĨA"; that is never
the student's name. The personal name is typically large green text and the
class is a short code such as 7A7. Account for rotation and perspective. Never
identify a person from their face, clothing, or previous examples. If BOTH the
personal name and class are not clearly legible, return badge_found=false and
null for both text fields."""


_BIN_PROMPT = """This is a fixed school smart-trash station camera. Find exactly
TWO physical trash bins. Outline the ENTRY/MOUTH at the top of each bin, never
the whole body. Ignore a person, a held object and room furniture. Read visible
Vietnamese labels such as HỮU CƠ and VÔ CƠ to assign the category. Return ONLY JSON:
{"two_bins_visible": true, "confidence": 0.0,
 "image_left_mouth": [[x,y],[x,y],[x,y],[x,y]],
 "image_right_mouth": [[x,y],[x,y],[x,y],[x,y]],
 "image_left_category":"organic|inorganic|unknown",
 "image_right_category":"organic|inorganic|unknown",
 "partly_occluded":false}

x and y are normalized 0..1 image coordinates. Points must go around each
entry in clockwise order. image_left/right refer to the image, not the student.
The temporary bins may have a sheet of paper hanging over part of the upper
rim. If both bin bodies, their top rims/entry direction and labels are still
unambiguous, return a CONSERVATIVE four-point entry region immediately inside
the visible top rim and set partly_occluded=true. Do not outline the paper.
A toilet, chair, ceiling light, random cardboard box, shadow or painted
rectangle is not a trash bin. If two physical bins cannot be distinguished,
return two_bins_visible=false, confidence=0 and null polygons. Never invent a
third bin and never use the held object as a bin."""


def _encode_jpeg(image: np.ndarray, max_width: int, quality: int) -> str:
    if image.shape[1] > max_width:
        scale = max_width / image.shape[1]
        image = cv2.resize(image, (max_width, max(1, int(image.shape[0] * scale))))
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode image for cloud vision")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _parse_json(content: str) -> dict:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            raise ValueError("Cloud vision returned no JSON object")
        return json.loads(match.group(0))


def _clean_optional(value: object) -> Optional[str]:
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value)).strip()
    if not text or text.lower() in {"null", "none", "unknown", "không rõ"}:
        return None
    return text[:120]


def _validated_bbox(value: object) -> Optional[tuple[float, float, float, float]]:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(item) for item in value)
    except (TypeError, ValueError):
        return None
    if not all(0.0 <= item <= 1.0 for item in (x1, y1, x2, y2)):
        return None
    if x2 - x1 < 0.03 or y2 - y1 < 0.03:
        return None
    if (x2 - x1) * (y2 - y1) > 0.80:
        return None
    return (x1, y1, x2, y2)


def _validated_polygon(value: object) -> Optional[list[tuple[float, float]]]:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        points = [(float(p[0]), float(p[1])) for p in value]
    except (TypeError, ValueError, IndexError):
        return None
    if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in points):
        return None
    area = abs(sum(
        points[i][0] * points[(i + 1) % 4][1]
        - points[(i + 1) % 4][0] * points[i][1]
        for i in range(4)
    )) / 2.0
    if not 0.002 <= area <= 0.30:
        return None
    return points


_service_lock = threading.Lock()
_service: Optional[VisionService] = None


def get_cloud_vision() -> VisionService:
    global _service
    with _service_lock:
        if _service is None:
            _service = VisionService()
        return _service


# Compatibility alias for older modules and stored playback scripts.
GroqVisionService = VisionService
get_groq_vision = get_cloud_vision
