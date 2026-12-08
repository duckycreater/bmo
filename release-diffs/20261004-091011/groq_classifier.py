"""Groq Vision client for badge OCR and waste classification.

One request carries the full camera frame (for the badge) and a padded waste
crop. The service always returns a usable result and falls back to YOLO's
class when Groq is missing or unavailable.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import threading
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


class GroqVisionService:
    def __init__(self) -> None:
        cfg = get_config()
        self._api_key = cfg.groq_api_key.strip()
        self._model = cfg.groq_model
        self._timeout = cfg.groq_timeout_seconds
        self.enabled = bool(self._api_key)
        self._client = None
        if not self.enabled:
            logger.warning("GROQ_API_KEY is empty — using local YOLO/OCR fallback")
            return
        try:
            import httpx  # type: ignore
            self._client = httpx.Client(
                base_url="https://api.groq.com/openai/v1",
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=self._timeout,
            )
        except Exception as exc:
            logger.error("Groq client init failed: %s", exc)
            self.enabled = False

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
            full_url = _to_data_url(frame, max_width=960, quality=75)
            crop_url = _to_data_url(crop, max_width=640, quality=82)
            response = self._client.post(
                "/chat/completions",
                json={
                    "model": self._model,
                    "temperature": 0.1,
                    "max_completion_tokens": 350,
                    "response_format": {"type": "json_object"},
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": _PROMPT.format(
                                yolo_hint=waste.class_name,
                                reflectance_hint=json.dumps(
                                    reflectance_hint or {"available": False},
                                    ensure_ascii=False,
                                ),
                            )},
                            {"type": "image_url", "image_url": {"url": full_url}},
                            {"type": "image_url", "image_url": {"url": crop_url}},
                        ],
                    }],
                },
            )
            response.raise_for_status()
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
            data = _parse_json(content)
        except Exception as exc:
            logger.error("Groq vision request failed: %s", exc)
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
            source="groq",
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
            full_url = _to_data_url(frame, max_width=960, quality=78)
            crop_url = _to_data_url(crop, max_width=640, quality=84)
            response = self._client.post(
                "/chat/completions",
                json={
                    "model": self._model,
                    "temperature": 0.0,
                    "max_completion_tokens": 180,
                    "response_format": {"type": "json_object"},
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": _WASTE_ONLY_PROMPT.format(
                                yolo_hint=waste.class_name,
                            )},
                            {"type": "image_url", "image_url": {"url": full_url}},
                            {"type": "image_url", "image_url": {"url": crop_url}},
                        ],
                    }],
                },
            )
            response.raise_for_status()
            data = _parse_json(response.json()["choices"][0]["message"]["content"])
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
                source="groq_live_crop",
                raw=data,
                material_family=_clean_optional(data.get("material_family")),
                object_bbox=_validated_bbox(data.get("bbox")),
            )
        except Exception as exc:
            logger.warning("Groq live waste classification failed: %s", exc)
            return fallback

    def identify_student(self, frame: np.ndarray) -> BadgeInfo:
        """Read the badge before disposal so the kiosk can greet the student.

        This is deliberately rate-limited by the caller and only runs while a
        person is visible.  It never infers identity from a face.
        """
        if not self.enabled or self._client is None or frame is None or frame.size == 0:
            return BadgeInfo(None, None, False)
        try:
            image_url = _to_data_url(frame, max_width=1280, quality=82)
            response = self._client.post(
                "/chat/completions",
                json={
                    "model": self._model,
                    "temperature": 0.0,
                    "max_completion_tokens": 180,
                    "response_format": {"type": "json_object"},
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": _BADGE_PROMPT},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    }],
                },
            )
            response.raise_for_status()
            payload = response.json()
            data = _parse_json(payload["choices"][0]["message"]["content"])
            student_name = _clean_optional(data.get("student_name"))
            class_name = _clean_optional(data.get("class_name"))
            found = bool(data.get("badge_found") and student_name and class_name)
            if not found:
                return BadgeInfo(None, None, False)
            return BadgeInfo(student_name, class_name, True, raw_text=json.dumps(data, ensure_ascii=False))
        except Exception as exc:
            logger.warning("Groq badge pre-scan failed: %s", exc)
            return BadgeInfo(None, None, False)

    def locate_bin_mouths(self, frame: np.ndarray) -> Optional[dict]:
        """Locate two real trash-bin mouths once during installation.

        The returned polygons use normalized image coordinates. Strict local
        geometry checks reject malformed or hallucinated responses.
        """
        if not self.enabled or self._client is None or frame is None or frame.size == 0:
            return None
        try:
            image_url = _to_data_url(frame, max_width=1280, quality=85)
            response = self._client.post(
                "/chat/completions",
                json={
                    "model": self._model,
                    "temperature": 0.0,
                    "max_completion_tokens": 300,
                    "response_format": {"type": "json_object"},
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": _BIN_PROMPT},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    }],
                },
            )
            response.raise_for_status()
            data = _parse_json(response.json()["choices"][0]["message"]["content"])
            if not data.get("two_bins_visible") or float(data.get("confidence", 0)) < 0.70:
                return None
            left = _validated_polygon(data.get("image_left_mouth"))
            right = _validated_polygon(data.get("image_right_mouth"))
            if left is None or right is None:
                return None
            left_cx = sum(p[0] for p in left) / len(left)
            right_cx = sum(p[0] for p in right) / len(right)
            if left_cx >= right_cx or right_cx - left_cx < 0.15:
                return None
            return {"image_left": left, "image_right": right, "source": "groq"}
        except Exception as exc:
            logger.warning("Groq bin locator failed: %s", exc)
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
học đường. Ảnh 1 là toàn cảnh; ảnh 2 là crop candidate và có thể crop chưa
chuẩn. Hãy xác định vật rác mà học sinh đang cầm/đưa sát camera. Gợi ý detector
local là {yolo_hint!r}, nhưng có thể sai nên phải ưu tiên hình ảnh.

Chỉ trả về đúng một JSON object:
{{"waste_name":"tên ngắn bằng tiếng Việt", "category":"organic|inorganic|unknown",
"material_family":"food|fruit|vegetable|leaf|paper|cardboard|plastic|glass|metal|mixed|unknown",
"confidence":0.0, "bbox":[x1,y1,x2,y2]}}

bbox phải bao đúng vật chính trên ẢNH 1, tọa độ chuẩn hóa 0..1. Không bao người,
bàn tay hoặc toàn bộ ảnh. Nếu không định vị chắc chắn thì bbox=null.

organic chỉ gồm thức ăn thừa, lá, trái cây, rau củ và chất dễ phân hủy. Nhựa,
kim loại, thủy tinh, giấy, carton và bao bì hỗn hợp là inorganic trong hệ hai
thùng này. Không mô tả người, bàn tay hay hậu cảnh. Nếu ảnh không đủ rõ, dùng
"rác không rõ" và confidence thấp; không bịa nhãn cụ thể."""


_BADGE_PROMPT = """Read the student's wearable school badge in this image.
Return ONLY JSON with exactly these keys:
{"badge_found": true, "student_name": "...", "class_name": "..."}

The school header may say "TRƯỜNG THCS VÀ THPT TRẦN ĐẠI NGHĨA"; that is never
the student's name. The personal name is typically large green text and the
class is a short code such as 7A7. Account for rotation and perspective. Never
identify a person from their face, clothing, or previous examples. If BOTH the
personal name and class are not clearly legible, return badge_found=false and
null for both text fields."""


_BIN_PROMPT = """This is a fixed smart trash station camera. Find exactly TWO
physical trash bins and outline the visible opening/mouth of each bin, not the
whole bin body. Return ONLY JSON:
{"two_bins_visible": true, "confidence": 0.0,
 "image_left_mouth": [[x,y],[x,y],[x,y],[x,y]],
 "image_right_mouth": [[x,y],[x,y],[x,y],[x,y]]}

x and y are normalized 0..1 image coordinates. Points must go around each
opening in clockwise order. image_left/right refer to the image, not the
student. A toilet, chair, ceiling light, box, shadow or painted rectangle is
not a trash bin. If two distinct bin openings are not clearly visible, return
two_bins_visible=false, confidence=0 and null polygons. Never guess."""


def _to_data_url(image: np.ndarray, max_width: int, quality: int) -> str:
    if image.shape[1] > max_width:
        scale = max_width / image.shape[1]
        image = cv2.resize(image, (max_width, max(1, int(image.shape[0] * scale))))
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode image for Groq")
    data = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{data}"


def _parse_json(content: str) -> dict:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            raise ValueError("Groq returned no JSON object")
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
_service: Optional[GroqVisionService] = None


def get_groq_vision() -> GroqVisionService:
    global _service
    with _service_lock:
        if _service is None:
            _service = GroqVisionService()
        return _service
