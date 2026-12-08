"""Application configuration loaded from environment / .env.

Single source of truth for tunables. Importing this module never crashes on
missing env vars — they are only validated when `get_config()` is called.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

# Load .env exactly once at import time so any subsequent code that reads
# os.environ sees the same values.
load_dotenv()


def _get_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Env var {key}={raw!r} is not an integer") from exc


def _get_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Env var {key}={raw!r} is not a float") from exc


def _get_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_str(key: str, default: str) -> str:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw


@dataclass(frozen=True)
class BadgeRegion:
    """Rectangle in pixel coordinates where the student badge is expected."""

    x1: int
    y1: int
    x2: int
    y2: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass(frozen=True)
class Config:
    """Runtime configuration. Build via `get_config()`."""

    # Supabase
    supabase_url: str
    supabase_secret_key: str
    supabase_publishable_key: str
    supabase_jwks_url: str
    supabase_table: str
    supabase_bucket: str

    # Device
    device_id: str
    app_mode: str

    # Camera
    camera_width: int
    camera_height: int
    camera_fps: int
    event_camera_width: int
    event_camera_height: int

    # Badge crop region
    badge_region: BadgeRegion

    # YOLO
    model_path: str
    waste_model_path: str
    waste_yolo_confidence: float
    general_detector_every: int
    yolo_confidence: float
    yolo_iou: float
    yolo_img_size: int
    yolo_threads: int

    # OCR
    ocr_lang: str
    ocr_use_angle_cls: bool

    # Cloud vision (Gemini primary; Groq retained as rollback)
    vision_provider: str
    gemini_api_key: str
    gemini_model: str
    gemini_timeout_seconds: float
    gemini_thinking_level: str
    groq_api_key: str
    groq_model: str
    groq_timeout_seconds: float

    # Loop
    loop_sleep_seconds: float
    upload_on_console_only: bool
    event_stable_frames: int
    event_clear_frames: int
    event_cooldown_seconds: float
    motion_fallback_enabled: bool
    motion_min_area_ratio: float
    motion_max_area_ratio: float

    # Bin geometry / scoring. A front-facing camera mirrors the student's
    # left/right, hence image-right is student-left by default.
    bin_split_x_ratio: float
    student_left_is_image_right: bool
    bin_tracking_enabled: bool
    auto_bin_tracking_enabled: bool
    correct_score_delta: int
    wrong_score_delta: int
    bin_zones_path: str
    identity_scan_interval_seconds: float
    identity_clear_frames: int
    badge_node_enabled: bool
    badge_node_url: str
    badge_node_poll_seconds: float
    badge_node_timeout_seconds: float
    badge_node_disconnect_grace_seconds: float
    local_db_path: str
    robot_api_url: str
    robot_shared_secret: str
    robot_api_timeout_seconds: float

    # Computational-vision evidence pipeline
    flux_mode: str
    vision_calibration_path: str
    evidence_root: str
    evidence_max_gb: float
    snapshot_evidence_root: str
    snapshot_evidence_max_gb: float
    snapshot_burst_enabled: bool
    snapshot_burst_count: int
    snapshot_burst_interval_seconds: float
    snapshot_burst_min_quality: float
    reflectance_enabled: bool
    reflectance_white_calibration_path: str
    maintenance_debug: bool

    # Logging
    log_level: str

    # Local preview + MJPEG stream
    stream_enabled: bool
    stream_host: str
    stream_port: int
    stream_max_fps: float
    show_window: bool
    show_fullscreen: bool

    @property
    def is_supabase_configured(self) -> bool:
        """True only if URL and the server-side secret key look real
        (not placeholder).
        """
        url = self.supabase_url
        key = self.supabase_secret_key
        if not url or not key:
            return False
        if "YOUR" in url.upper() or "YOUR" in key.upper():
            return False
        if "YOUR-PROJECT" in url.upper():
            return False
        if not url.startswith(("http://", "https://")):
            return False
        return True


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Build a `Config` from the current process environment.

    `SUPABASE_SECRET_KEY` is preferred. If only the legacy `SUPABASE_KEY`
    is set, we use it as the secret key (backward compatibility).
    """
    secret = _get_str("SUPABASE_SECRET_KEY", "") or _get_str("SUPABASE_KEY", "")
    return Config(
        supabase_url=_get_str("SUPABASE_URL", "https://your-project.supabase.co"),
        supabase_secret_key=secret,
        supabase_publishable_key=_get_str("SUPABASE_PUBLISHABLE_KEY", ""),
        supabase_jwks_url=_get_str(
            "SUPABASE_JWKS_URL",
            "https://your-project.supabase.co/auth/v1/.well-known/jwks.json",
        ),
        supabase_table=_get_str("SUPABASE_TABLE", "waste_events"),
        supabase_bucket=_get_str("SUPABASE_BUCKET", "waste_images"),
        device_id=_get_str("DEVICE_ID", "raspberry-pi-01"),
        app_mode=_get_str("APP_MODE", "snapshot").strip().lower(),
        camera_width=_get_int("CAMERA_WIDTH", 640),
        camera_height=_get_int("CAMERA_HEIGHT", 480),
        camera_fps=_get_int("CAMERA_FPS", 30),
        event_camera_width=max(640, _get_int("EVENT_CAMERA_WIDTH", 1920)),
        event_camera_height=max(480, _get_int("EVENT_CAMERA_HEIGHT", 1440)),
        badge_region=BadgeRegion(
            x1=_get_int("BADGE_REGION_X1", 0),
            y1=_get_int("BADGE_REGION_Y1", 0),
            x2=_get_int("BADGE_REGION_X2", 640),
            y2=_get_int("BADGE_REGION_Y2", 480),
        ),
        model_path=_get_str("MODEL_PATH", "models/bmo-waste-world.pt"),
        waste_model_path=_get_str("WASTE_MODEL_PATH", "models/bmo-waste-world.pt"),
        waste_yolo_confidence=_get_float("WASTE_YOLO_CONFIDENCE", 0.15),
        general_detector_every=max(1, _get_int("GENERAL_DETECTOR_EVERY", 4)),
        yolo_confidence=_get_float("YOLO_CONFIDENCE", 0.20),
        yolo_iou=_get_float("YOLO_IOU", 0.45),
        yolo_img_size=_get_int("YOLO_IMG_SIZE", 416),
        yolo_threads=max(1, _get_int("YOLO_THREADS", 2)),
        ocr_lang=_get_str("OCR_LANG", "vi"),
        ocr_use_angle_cls=_get_bool("OCR_USE_ANGLE_CLS", True),
        vision_provider=_get_str("VISION_PROVIDER", "gemini").strip().lower(),
        gemini_api_key=(
            _get_str("GEMINI_API_KEY", "") or _get_str("GOOGLE_API_KEY", "")
        ),
        gemini_model=_get_str("GEMINI_MODEL", "gemini-3.8-flash"),
        gemini_timeout_seconds=_get_float("GEMINI_TIMEOUT_SECONDS", 12.0),
        gemini_thinking_level=_get_str("GEMINI_THINKING_LEVEL", "low").strip().lower(),
        groq_api_key=_get_str("GROQ_API_KEY", ""),
        groq_model=_get_str("GROQ_MODEL", "qwen/qwen3.8-27b"),
        groq_timeout_seconds=_get_float("GROQ_TIMEOUT_SECONDS", 30.0),
        loop_sleep_seconds=_get_float("LOOP_SLEEP_SECONDS", 0.01),
        upload_on_console_only=_get_bool("UPLOAD_ON_CONSOLE_ONLY", False),
        event_stable_frames=max(1, _get_int("EVENT_STABLE_FRAMES", 3)),
        event_clear_frames=max(1, _get_int("EVENT_CLEAR_FRAMES", 5)),
        event_cooldown_seconds=max(0.0, _get_float("EVENT_COOLDOWN_SECONDS", 12.0)),
        motion_fallback_enabled=_get_bool("MOTION_FALLBACK_ENABLED", True),
        motion_min_area_ratio=max(0.001, _get_float("MOTION_MIN_AREA_RATIO", 0.008)),
        motion_max_area_ratio=min(0.95, _get_float("MOTION_MAX_AREA_RATIO", 0.72)),
        bin_split_x_ratio=min(1.0, max(0.0, _get_float("BIN_SPLIT_X_RATIO", 0.5))),
        student_left_is_image_right=_get_bool("STUDENT_LEFT_IS_IMAGE_RIGHT", True),
        bin_tracking_enabled=_get_bool("BIN_TRACKING_ENABLED", False),
        auto_bin_tracking_enabled=_get_bool("AUTO_BIN_TRACKING_ENABLED", False),
        correct_score_delta=_get_int("CORRECT_SCORE_DELTA", 10),
        wrong_score_delta=_get_int("WRONG_SCORE_DELTA", 0),
        bin_zones_path=_get_str("BIN_ZONES_PATH", "data/bin_zones.json"),
        identity_scan_interval_seconds=max(
            12.0, _get_float("IDENTITY_SCAN_INTERVAL_SECONDS", 12.0)
        ),
        identity_clear_frames=max(3, _get_int("IDENTITY_CLEAR_FRAMES", 12)),
        badge_node_enabled=_get_bool("BADGE_NODE_ENABLED", True),
        badge_node_url=_get_str("BADGE_NODE_URL", "http://bmo-badge.local:8081"),
        badge_node_poll_seconds=max(
            0.10, _get_float("BADGE_NODE_POLL_SECONDS", 0.25)
        ),
        badge_node_timeout_seconds=max(
            0.15, _get_float("BADGE_NODE_TIMEOUT_SECONDS", 0.60)
        ),
        badge_node_disconnect_grace_seconds=max(
            0.0, _get_float("BADGE_NODE_DISCONNECT_GRACE_SECONDS", 2.0)
        ),
        local_db_path=_get_str("LOCAL_DB_PATH", "data/events.db"),
        robot_api_url=_get_str("BMO_WEB_API_URL", "").rstrip("/"),
        robot_shared_secret=_get_str("BMO_ROBOT_SHARED_SECRET", ""),
        robot_api_timeout_seconds=max(2.0, _get_float("BMO_ROBOT_API_TIMEOUT_SECONDS", 8.0)),
        flux_mode=_get_str("FLUX_MODE", "shadow").strip().lower(),
        vision_calibration_path=_get_str(
            "VISION_CALIBRATION_PATH", "data/vision_calibration.json"
        ),
        evidence_root=_get_str("EVIDENCE_ROOT", "data/evidence"),
        evidence_max_gb=max(0.25, _get_float("EVIDENCE_MAX_GB", 20.0)),
        snapshot_evidence_root=_get_str("SNAPSHOT_EVIDENCE_ROOT", "data/snapshots"),
        snapshot_evidence_max_gb=max(
            0.10, _get_float("SNAPSHOT_EVIDENCE_MAX_GB", 10.0)
        ),
        snapshot_burst_enabled=_get_bool("SNAPSHOT_BURST_ENABLED", True),
        snapshot_burst_count=min(9, max(3, _get_int("SNAPSHOT_BURST_COUNT", 7))),
        snapshot_burst_interval_seconds=min(
            0.12, max(0.0, _get_float("SNAPSHOT_BURST_INTERVAL_SECONDS", 0.025))
        ),
        snapshot_burst_min_quality=min(
            0.90, max(0.10, _get_float("SNAPSHOT_BURST_MIN_QUALITY", 0.38))
        ),
        reflectance_enabled=_get_bool("REFLECTANCE_ENABLED", True),
        reflectance_white_calibration_path=_get_str(
            "REFLECTANCE_WHITE_CALIBRATION_PATH", "data/reflectance_white.json"
        ),
        maintenance_debug=_get_bool("MAINTENANCE_DEBUG", False),
        log_level=_get_str("LOG_LEVEL", "INFO"),
        stream_enabled=_get_bool("STREAM_ENABLED", True),
        stream_host=_get_str("STREAM_HOST", "0.0.0.0"),
        stream_port=_get_int("STREAM_PORT", 8000),
        stream_max_fps=max(1.0, _get_float("STREAM_MAX_FPS", 2.0)),
        show_window=_get_bool("SHOW_WINDOW", True),
        show_fullscreen=_get_bool("SHOW_FULLSCREEN", True),
    )
