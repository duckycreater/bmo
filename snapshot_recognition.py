"""Still-image waste recognition for the Pi 5 snapshot kiosk.

This module deliberately has no detector fallback.  Pass one localises the
presented object in the whole photograph.  Pass two receives only the crop and
identifies the object/material, so a stale YOLO label cannot bias the answer.
"""
from __future__ import annotations

import time
import logging
import math
import threading
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Optional

import cv2
import numpy as np

from event_logic import normalize_category

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SnapshotCandidate:
    bbox: tuple[float, float, float, float]
    confidence: float
    visual_description: str = ""

    def as_dict(self) -> dict:
        data = asdict(self)
        data["bbox"] = list(self.bbox)
        return data


@dataclass(frozen=True)
class SnapshotResult:
    snapshot_id: str
    status: str
    waste_name: str = ""
    category: str = "unknown"
    bbox: Optional[tuple[float, float, float, float]] = None
    bin_recommendation: str = ""
    confidence: float = 0.0
    reason: str = ""
    elapsed_ms: float = 0.0
    candidates: tuple[SnapshotCandidate, ...] = field(default_factory=tuple)
    source: str = "gemini_snapshot"
    material_family: str = ""
    burst_quality: float = 0.0
    temporal_uncertainty: float = 0.0
    view_consensus: float = 0.0
    decision_entropy: float = 1.0
    burst_diagnostics: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        data = asdict(self)
        data["bbox"] = list(self.bbox) if self.bbox else None
        data["candidates"] = [item.as_dict() for item in self.candidates]
        return data


_LOCALISE_PROMPT = r"""
Bạn là bộ định vị vật thể cho robot phân loại rác học đường. Hãy xem TOÀN BỘ
ảnh tĩnh và tìm vật hoặc các vật mà người dùng cố ý đưa ra trước camera để nhận
diện. Vật có thể được giữ yên và có thể có bàn tay cầm.

TUYỆT ĐỐI KHÔNG chọn: bàn tay/cánh tay/người; thân hoặc miệng thùng rác; chữ
HỮU CƠ/VÔ CƠ và giấy nhãn dán trên thùng; màn hình robot; bàn, tường, sàn, dây
cáp hay đồ nền ở xa. Nếu chỉ có tay, thùng và nền thì objects phải rỗng.

Chỉ trả JSON:
{"objects":[{"bbox":[x1,y1,x2,y2],"confidence":0.0,
"visual_description":"mô tả hình dạng/màu sắc, không đoán tên vật"}],
"image_quality":"good|blurred|occluded","reason":"ngắn gọn"}

Tọa độ bbox chuẩn hóa 0..1 theo ảnh, ôm sát vật, x1<x2 và y1<y2. Tối đa 3
vật nổi bật. Không dùng kiến thức từ lần nhận diện trước vì đây là ảnh độc lập.
"""

_VERIFY_PROMPT = r"""
Ảnh này là một crop độc lập lấy từ camera robot. Không có nhãn dự đoán trước.
Hãy gọi tên VẬT THỂ VẬT LÝ NỔI BẬT được người dùng cầm/đưa ra trước camera.
Vật vẫn hợp lệ dù còn sử dụng được, có giá trị hoặc không phải rác thông thường:
điện thoại, đồ điện tử, đồ dùng học tập, hộp, chai, cốc, bao bì, thức ăn... đều
phải được nhận diện. Bỏ qua bàn tay/cánh tay quanh vật.

Quy tắc bắt buộc của dự án:
- thức ăn, rau, củ, quả, vỏ trái cây, lá cây -> organic
- giấy, carton, nhựa, kim loại, thủy tinh, điện tử và vật liệu hỗn hợp -> inorganic

Chỉ trả JSON:
{"object_present":true,"waste_name_vi":"tên cụ thể bằng tiếng Việt",
"material_family":"food|plant|paper|cardboard|plastic|metal|glass|electronics|mixed|other",
"category":"organic|inorganic|unknown","confidence":0.0,
"image_quality":"good|blurred|occluded","reason":"ngắn gọn"}

Chỉ đặt object_present=false khi crop thực sự chỉ có tay/thùng/nền, hoặc không
có vật thể liền mạch nào đủ rõ để gọi tên. Bàn tay che một phần nhỏ không phải
lý do từ chối. Nếu là điện thoại, hãy trả tên "điện thoại" và inorganic.
"""

_MULTIVIEW_VERIFY_PROMPT = r"""
Bạn nhận nhiều ảnh crop LIÊN TIẾP của cùng một vùng vật thể, theo đúng thứ tự
ảnh 0, 1, 2... Mỗi ảnh là một phép đo độc lập sau khi robot đã bù rung camera.
Hãy nhận xét TỪNG ẢNH RIÊNG; không sao chép kết luận giữa các ảnh. Bỏ qua bàn
tay/cánh tay. Nếu một ảnh mờ, bị che hoặc không có vật thì phải ghi đúng như vậy.

Quy tắc dự án:
- thức ăn, rau, củ, quả, vỏ trái cây, lá cây -> organic
- giấy, carton, nhựa, kim loại, thủy tinh, điện tử, hỗn hợp -> inorganic

Chỉ trả JSON:
{"views":[{"index":0,"object_present":true,
"waste_name_vi":"tên cụ thể","material_family":"food|plant|paper|cardboard|plastic|metal|glass|electronics|mixed|other",
"category":"organic|inorganic|unknown","confidence":0.0,
"image_quality":"good|blurred|occluded"}]}

Phải có đúng một phần tử cho mỗi ảnh đầu vào và index không lặp. Confidence là
độ chắc chắn riêng của ảnh đó, không phải tỷ lệ chính xác toàn hệ thống.
"""


class SnapshotRecognizer:
    """Two-pass recognizer operating on one immutable BGR photograph."""

    def __init__(self, vision_service) -> None:
        self.vision = vision_service

    def analyze(self, frame: np.ndarray, snapshot_id: str) -> SnapshotResult:
        started = time.monotonic()
        if frame is None or frame.size == 0:
            return self._result(snapshot_id, "ERROR", started, reason="Ảnh chụp rỗng")
        if not getattr(self.vision, "enabled", False):
            return self._result(
                snapshot_id, "ERROR", started,
                reason="Chưa cấu hình Gemini API; không dùng kết quả thay thế",
            )
        try:
            data = self.vision._request_json(
                _LOCALISE_PROMPT, [frame], temperature=0.0, max_tokens=500
            )
        except Exception as exc:
            return self._result(
                snapshot_id, "ERROR", started,
                reason=_friendly_cloud_error(exc),
            )

        if str(data.get("image_quality", "")).lower() in {"blurred", "occluded"}:
            return self._result(
                snapshot_id, "UNCERTAIN", started,
                reason="Ảnh mờ hoặc vật bị che — chụp lại",
            )
        raw_objects = data.get("objects")
        if not isinstance(raw_objects, list):
            raw_objects = []
        candidates: list[SnapshotCandidate] = []
        for item in raw_objects[:3]:
            if not isinstance(item, dict):
                continue
            bbox = _validated_bbox(item.get("bbox"))
            confidence = _confidence(item.get("confidence"))
            if bbox is None or confidence < 0.35:
                continue
            candidates.append(SnapshotCandidate(
                bbox=bbox,
                confidence=confidence,
                visual_description=str(item.get("visual_description", ""))[:120],
            ))

        if not candidates:
            return self._result(
                snapshot_id, "UNCERTAIN", started,
                reason="Chưa thấy vật cần nhận diện — đưa vật gần camera và chụp lại",
            )
        if len(candidates) > 1:
            return self._result(
                snapshot_id, "MULTIPLE", started,
                reason="Có nhiều vật — chạm vào vật muốn nhận diện",
                candidates=tuple(candidates),
            )
        return self.verify(frame, candidates[0], snapshot_id, started_at=started)

    def analyze_burst(self, burst, snapshot_id: str) -> SnapshotResult:
        """Localise on the robust fused image, then verify across real views.

        ``burst`` is intentionally duck-typed to keep the cloud recognizer
        independent from the camera/fusion implementation and easy to unit
        test on x86.
        """
        started = time.monotonic()
        frame = burst.packet.frame
        diagnostics = burst.diagnostics()
        if not burst.accepted:
            return self._result(
                snapshot_id, "UNCERTAIN", started,
                reason=f"Burst không đủ ổn định — {burst.reason}",
                burst_quality=float(burst.quality),
                temporal_uncertainty=float(burst.temporal_uncertainty),
                burst_diagnostics=diagnostics,
            )
        if not getattr(self.vision, "enabled", False):
            return self._result(
                snapshot_id, "ERROR", started,
                reason="Chưa cấu hình dịch vụ thị giác",
                burst_quality=float(burst.quality),
                temporal_uncertainty=float(burst.temporal_uncertainty),
                burst_diagnostics=diagnostics,
            )
        try:
            data = self.vision._request_json(
                _LOCALISE_PROMPT, [frame], temperature=0.0, max_tokens=500
            )
        except Exception as exc:
            return self._result(
                snapshot_id, "ERROR", started, reason=_friendly_cloud_error(exc),
                burst_quality=float(burst.quality),
                temporal_uncertainty=float(burst.temporal_uncertainty),
                burst_diagnostics=diagnostics,
            )
        raw_objects = data.get("objects")
        if not isinstance(raw_objects, list):
            raw_objects = []
        candidates = []
        for item in raw_objects[:3]:
            if not isinstance(item, dict):
                continue
            bbox = _validated_bbox(item.get("bbox"))
            confidence = _confidence(item.get("confidence"))
            if bbox is not None and confidence >= 0.35:
                candidates.append(SnapshotCandidate(
                    bbox, confidence,
                    str(item.get("visual_description", ""))[:120],
                ))
        if not candidates:
            return self._result(
                snapshot_id, "UNCERTAIN", started,
                reason="Chưa thấy vật cần nhận diện trong burst",
                burst_quality=float(burst.quality),
                temporal_uncertainty=float(burst.temporal_uncertainty),
                burst_diagnostics=diagnostics,
            )
        if len(candidates) > 1:
            return self._result(
                snapshot_id, "MULTIPLE", started,
                reason="Có nhiều vật — chạm vào vật muốn nhận diện",
                candidates=tuple(candidates),
                burst_quality=float(burst.quality),
                temporal_uncertainty=float(burst.temporal_uncertainty),
                burst_diagnostics=diagnostics,
            )
        return self.verify_multiview(
            burst, candidates[0], snapshot_id, started_at=started
        )

    def verify_multiview(
        self, burst, candidate: SnapshotCandidate, snapshot_id: str,
        *, started_at: Optional[float] = None,
    ) -> SnapshotResult:
        """Fuse independent per-view evidence in calibrated log-odds space."""
        started = started_at if started_at is not None else time.monotonic()
        diagnostics = burst.diagnostics()
        ranked_crops: list[tuple[float, int, np.ndarray, float]] = []
        # These are consecutive temporal observations, not independent camera
        # viewpoints.  Rank them relatively and let the cloud verifier report
        # blur/occlusion.  A fixed Laplacian cutoff used to reject clear,
        # low-texture objects (especially transparent PET bottles) before the
        # verifier ever saw them.
        for frame, weight in zip(burst.aligned_frames, burst.view_weights):
            crop = crop_normalized(frame, candidate.bbox, padding=0.03)
            if crop.size and min(crop.shape[:2]) >= 32:
                ranked_crops.append(
                    (_blur_score(crop), len(ranked_crops), crop, float(weight))
                )
        ranked_crops.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        selected = ranked_crops[:3]
        crops = [item[2] for item in selected]
        weights = [item[3] for item in selected]
        if len(crops) < 2:
            return self._result(
                snapshot_id, "UNCERTAIN", started, bbox=candidate.bbox,
                reason="Không đủ góc nhìn rõ để kiểm định nhất quán",
                candidates=(candidate,), burst_quality=float(burst.quality),
                temporal_uncertainty=float(burst.temporal_uncertainty),
                burst_diagnostics=diagnostics,
            )
        # The original weights are normalized across every accepted burst
        # frame, while only the best temporal observations are sent here.
        # Renormalize the selected subset or unanimous evidence is
        # accidentally weakened merely because unselected frames exist.
        selected_weight = sum(max(1e-4, weight) for weight in weights)
        weights = [max(1e-4, weight) / selected_weight for weight in weights]
        try:
            data = self.vision._request_json(
                _MULTIVIEW_VERIFY_PROMPT, crops, temperature=0.0, max_tokens=700
            )
        except Exception as exc:
            return self._result(
                snapshot_id, "ERROR", started, bbox=candidate.bbox,
                reason=_friendly_cloud_error(exc), burst_quality=float(burst.quality),
                temporal_uncertainty=float(burst.temporal_uncertainty),
                burst_diagnostics=diagnostics,
            )
        raw_views = data.get("views")
        if not isinstance(raw_views, list):
            raw_views = []
        observations = []
        for item in raw_views:
            if not isinstance(item, dict) or item.get("object_present") is not True:
                continue
            try:
                index = int(item.get("index"))
            except (TypeError, ValueError):
                continue
            if not 0 <= index < len(crops):
                continue
            if str(item.get("image_quality", "")).lower() in {"blurred", "occluded"}:
                continue
            name = str(item.get("waste_name_vi", "")).strip()
            material = str(item.get("material_family", "")).strip().lower()
            category = _project_category(name, material, item.get("category"))
            confidence = _confidence(item.get("confidence"))
            if name and category in {"organic", "inorganic"} and confidence >= 0.40:
                observations.append((index, name, material, category, confidence))
        if len(observations) < 2:
            return self._result(
                snapshot_id, "UNCERTAIN", started, bbox=candidate.bbox,
                reason="AI không xác nhận được vật trên ít nhất hai góc nhìn",
                candidates=(candidate,), burst_quality=float(burst.quality),
                temporal_uncertainty=float(burst.temporal_uncertainty),
                burst_diagnostics=diagnostics,
            )

        # Each confidence c is mapped to P(predicted class)=0.5+0.49c.  The
        # normalized weighted mean measures temporal consistency; consecutive
        # frames are deliberately not claimed as statistically independent.
        log_odds = 0.0
        organic_weight = 0.0
        inorganic_weight = 0.0
        ranked = []
        for index, name, material, category, confidence in observations:
            weight = max(1e-4, weights[index])
            p = min(0.99, 0.5 + 0.49 * confidence)
            evidence = math.log(p / (1.0 - p))
            sign = 1.0 if category == "organic" else -1.0
            log_odds += weight * sign * evidence
            if category == "organic":
                organic_weight += weight
            else:
                inorganic_weight += weight
            ranked.append((weight * confidence, name, material, category))
        posterior_organic = 1.0 / (1.0 + math.exp(-log_odds))
        category = "organic" if posterior_organic >= 0.5 else "inorganic"
        posterior = max(posterior_organic, 1.0 - posterior_organic)
        total_weight = organic_weight + inorganic_weight
        consensus = max(organic_weight, inorganic_weight) / max(1e-9, total_weight)
        entropy = _binary_entropy(posterior_organic)
        matching = [item for item in ranked if item[3] == category]
        matching.sort(reverse=True)
        _, name, material, _ = matching[0]
        # Selective classification: conflicting evidence is explicitly rejected.
        if consensus < 0.67 or posterior < 0.78 or entropy > 0.76:
            return self._result(
                snapshot_id, "UNCERTAIN", started, bbox=candidate.bbox,
                reason="Các góc nhìn mâu thuẫn — hệ thống chủ động không kết luận",
                candidates=(candidate,), confidence=posterior,
                burst_quality=float(burst.quality),
                temporal_uncertainty=float(burst.temporal_uncertainty),
                view_consensus=consensus, decision_entropy=entropy,
                burst_diagnostics=diagnostics,
            )
        return self._result(
            snapshot_id, "RESULT", started, waste_name=name, category=category,
            bbox=candidate.bbox,
            bin_recommendation="image_left" if category == "organic" else "image_right",
            confidence=min(candidate.confidence, posterior),
            reason=(
                f"{len(observations)} góc nhìn; đồng thuận {consensus:.0%}; "
                f"entropy {entropy:.3f}"
            ),
            candidates=(candidate,), material_family=material,
            burst_quality=float(burst.quality),
            temporal_uncertainty=float(burst.temporal_uncertainty),
            view_consensus=consensus, decision_entropy=entropy,
            burst_diagnostics=diagnostics,
        )

    def verify(
        self,
        frame: np.ndarray,
        candidate: SnapshotCandidate,
        snapshot_id: str,
        *,
        started_at: Optional[float] = None,
    ) -> SnapshotResult:
        started = started_at if started_at is not None else time.monotonic()
        crop = crop_normalized(frame, candidate.bbox, padding=0.08)
        if crop.size == 0 or min(crop.shape[:2]) < 32:
            return self._result(
                snapshot_id, "UNCERTAIN", started,
                bbox=candidate.bbox, reason="Khung vật không hợp lệ — chụp lại",
            )
        if _blur_score(crop) < 18.0:
            return self._result(
                snapshot_id, "UNCERTAIN", started,
                bbox=candidate.bbox, reason="Vật bị mờ — giữ yên và chụp lại",
            )
        try:
            data = self.vision._request_json(
                _VERIFY_PROMPT, [crop], temperature=0.0, max_tokens=300
            )
        except Exception as exc:
            return self._result(
                snapshot_id, "ERROR", started,
                bbox=candidate.bbox, reason=_friendly_cloud_error(exc),
            )
        quality = str(data.get("image_quality", "")).lower()
        confidence = _confidence(data.get("confidence"))
        name = str(data.get("waste_name_vi", "")).strip()
        material = str(data.get("material_family", "")).strip().lower()
        if data.get("object_present") is not True or quality in {"blurred", "occluded"}:
            return self._result(
                snapshot_id, "UNCERTAIN", started, bbox=candidate.bbox,
                reason="Chưa xác định rõ vật — chụp lại",
            )
        if not name or confidence < 0.55:
            return self._result(
                snapshot_id, "UNCERTAIN", started, bbox=candidate.bbox,
                reason="Kết quả chưa đủ chắc chắn — chụp lại",
            )
        category = _project_category(name, material, data.get("category"))
        if category not in {"organic", "inorganic"}:
            return self._result(
                snapshot_id, "UNCERTAIN", started, bbox=candidate.bbox,
                reason="Chưa xác định được nhóm vật liệu — chụp lại",
            )
        return self._result(
            snapshot_id, "RESULT", started,
            waste_name=name,
            category=category,
            bbox=candidate.bbox,
            bin_recommendation="image_left" if category == "organic" else "image_right",
            confidence=min(confidence, candidate.confidence),
            reason=str(data.get("reason", ""))[:180],
            candidates=(candidate,),
            material_family=material,
        )

    def _result(self, snapshot_id: str, status: str, started: float, **kwargs) -> SnapshotResult:
        provider = getattr(
            self.vision, "last_provider", getattr(self.vision, "provider", "cloud")
        )
        kwargs.setdefault("source", f"{provider}_snapshot")
        return SnapshotResult(
            snapshot_id=snapshot_id,
            status=status,
            elapsed_ms=(time.monotonic() - started) * 1000.0,
            **kwargs,
        )


class SnapshotCloudRouter:
    """Gemini primary with a short-lived Groq circuit breaker.

    The fallback performs the same two independent image passes. It never
    reuses a YOLO label or a previous result. This keeps the kiosk useful when
    Google accepts the key/model but its generation backend stalls.
    """

    def __init__(self, primary, fallback=None, open_seconds: float = 300.0) -> None:
        self.primary = primary
        self.fallback = fallback
        self.open_seconds = max(10.0, open_seconds)
        self.enabled = bool(
            getattr(primary, "enabled", False) or getattr(fallback, "enabled", False)
        )
        self.last_provider = getattr(primary, "provider", "gemini")
        self._open_until = 0.0
        self._lock = threading.Lock()

    def _request_json(self, prompt, images, **kwargs):
        with self._lock:
            use_primary = time.monotonic() >= self._open_until
        if use_primary and getattr(self.primary, "enabled", False):
            try:
                data = self.primary._request_json(prompt, images, **kwargs)
                self.last_provider = getattr(self.primary, "provider", "gemini")
                return data
            except Exception as exc:
                if not getattr(self.fallback, "enabled", False):
                    raise
                with self._lock:
                    self._open_until = time.monotonic() + self.open_seconds
                logger.warning(
                    "Primary snapshot vision unavailable (%s); opening fallback circuit for %.0fs",
                    type(exc).__name__, self.open_seconds,
                )
        if getattr(self.fallback, "enabled", False):
            self.last_provider = getattr(self.fallback, "provider", "groq")
            try:
                return self.fallback._request_json(prompt, images, **kwargs)
            except Exception as exc:
                # Preserve the provider in the public error.  Previously a
                # Groq 429 was incorrectly displayed as "Gemini hết quota".
                raise RuntimeError(
                    f"{self.last_provider} request failed: {exc}"
                ) from exc
        raise RuntimeError("No snapshot vision provider is available")


def crop_normalized(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float],
    padding: float = 0.0,
) -> np.ndarray:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    pad_x = (x2 - x1) * padding
    pad_y = (y2 - y1) * padding
    left = max(0, int((x1 - pad_x) * width))
    top = max(0, int((y1 - pad_y) * height))
    right = min(width, int((x2 + pad_x) * width + 0.5))
    bottom = min(height, int((y2 + pad_y) * height + 0.5))
    return frame[top:bottom, left:right].copy()


def _validated_bbox(value) -> Optional[tuple[float, float, float, float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        coords = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    # Some Gemini vision examples use 0..1000 normalized coordinates.
    if max(coords) > 1.5 and max(coords) <= 1000.0:
        coords = [item / 1000.0 for item in coords]
    x1, y1, x2, y2 = coords
    if not all(np.isfinite(coords)):
        return None
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        return None
    if (x2 - x1) * (y2 - y1) < 0.002:
        return None
    return x1, y1, x2, y2


def _confidence(value) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _binary_entropy(probability: float) -> float:
    """Binary Shannon entropy normalized to [0, 1]."""
    p = min(1.0 - 1e-12, max(1e-12, float(probability)))
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


def _blur_score(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _plain(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text.lower())
        if unicodedata.category(ch) != "Mn"
    )


def _project_category(name: str, material: str, model_category) -> str:
    text = _plain(f"{name} {material}")
    organic = ("food", "plant", "thuc an", "rau", "cu ", "qua", "vo trai", "la cay")
    inorganic = (
        "paper", "cardboard", "plastic", "metal", "glass", "electronics", "mixed",
        "giay", "carton", "nhua", "kim loai", "thuy tinh", "dien thoai", "dien tu",
    )
    if any(word in text for word in organic):
        return "organic"
    if any(word in text for word in inorganic):
        return "inorganic"
    return normalize_category(str(model_category or ""))


def _friendly_cloud_error(exc: Exception) -> str:
    text = str(exc).lower()
    provider = "Groq" if "groq" in text else "Gemini"
    if "429" in text or "quota" in text or "resource_exhausted" in text:
        return f"{provider} đang giới hạn lượt gọi — chờ vài giây rồi chụp lại"
    if "401" in text or "403" in text or "api key" in text:
        return f"{provider} từ chối API key hoặc model — kiểm tra cấu hình"
    if "timeout" in text or "timed out" in text:
        return f"Mạng chậm, {provider} quá thời gian — thử lại"
    return f"Không kết nối được {provider} — kiểm tra Wi-Fi rồi thử lại"
