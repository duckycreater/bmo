"""Supabase event uploader via the PostgREST + Storage HTTP APIs.

We intentionally bypass `supabase.create_client` because `supabase-py` 2.7.4
does not understand the new key format (`sb_secret_*` / `sb_publishable_*`)
introduced by Supabase in 2025 — it forwards them verbatim as JWTs and the
API rejects them with `Invalid API key`. Both key formats work fine when we
set the `apikey` and `Authorization: Bearer` headers ourselves.

If Supabase isn't configured (placeholder URL/key), the service runs in a
no-op mode and the app falls back to console-only operation. All exceptions
are caught and logged — they never crash the main loop.
"""
from __future__ import annotations

import json
import logging
import threading
from typing import Optional
from uuid import uuid4

import cv2
import numpy as np

from config import get_config

logger = logging.getLogger(__name__)


def _encode_jpeg(image_bgr: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("cv2.imencode failed for jpeg")
    return bytes(buf)


class SupabaseService:
    """Lazy Supabase wrapper backed by httpx. Disabled mode is a valid state."""

    def __init__(self, url: Optional[str] = None, key: Optional[str] = None,
                 table: Optional[str] = None, bucket: Optional[str] = None) -> None:
        cfg = get_config()
        self._url = (url if url is not None else cfg.supabase_url).rstrip("/")
        self._key = key if key is not None else cfg.supabase_secret_key
        self._table = table if table is not None else cfg.supabase_table
        self._bucket = bucket if bucket is not None else cfg.supabase_bucket
        self.enabled = cfg.is_supabase_configured
        self._client = None
        if not self.enabled:
            logger.warning(
                "Supabase URL/key look like placeholders — running in console-only mode. "
                "Edit .env to enable uploads."
            )
            return
        try:
            import httpx  # type: ignore
        except Exception as exc:
            logger.error("httpx import failed: %s", exc)
            self.enabled = False
            return
        # Short-lived client per call would be wasteful; keep one around.
        self._client = httpx.Client(
            base_url=self._url,
            headers={
                "apikey": self._key,
                "Authorization": f"Bearer {self._key}",
            },
            timeout=10.0,
        )
        logger.info(
            "Supabase REST client ready (table=%s, bucket=%s, url=%s)",
            self._table, self._bucket, self._url,
        )

    # ------------------------------------------------------------------
    def upload_event(
        self,
        event_key: str,
        occurred_at: str,
        student_name: str,
        class_name: str,
        waste_type: str,
        waste_category: str,
        actual_side: str,
        expected_side: Optional[str],
        is_correct: Optional[bool],
        score_delta: int,
        confidence: float,
        source: str,
        image_bgr: Optional[np.ndarray] = None,
        device_id: Optional[str] = None,
    ) -> Optional[dict]:
        """Insert a `waste_events` row, optionally uploading an image first.

        Returns the inserted row dict (or None if disabled / error).
        """
        if not self.enabled or self._client is None:
            return None
        if device_id is None:
            device_id = get_config().device_id

        image_url: Optional[str] = None
        try:
            if image_bgr is not None and self._bucket:
                image_url = self._upload_image(image_bgr, device_id)
        except Exception as exc:
            logger.error("Image upload failed: %s", exc)
            image_url = None

        legacy_row = {
            "student_name": student_name,
            "class_name": class_name,
            "waste_type": waste_type,
            "confidence": float(confidence),
            "image_url": image_url,
            "device_id": device_id,
        }
        row = {
            **legacy_row,
            "event_key": event_key,
            "occurred_at": occurred_at,
            "waste_category": waste_category,
            "actual_side": actual_side,
            "expected_side": expected_side,
            "is_correct": is_correct,
            "score_delta": int(score_delta),
            "classification_source": source,
        }
        return self._insert_row(row, fallback_row=legacy_row)

    # ------------------------------------------------------------------
    def _insert_row(self, row: dict, fallback_row: Optional[dict] = None) -> Optional[dict]:
        """Insert one row via PostgREST and return the inserted record.

        Uses the `Prefer: return=representation` header so PostgREST echoes
        the inserted row back in the response body.
        """
        try:
            resp = self._client.post(
                f"/rest/v1/{self._table}",
                headers={
                    "Content-Type": "application/json",
                    "Prefer": "return=representation",
                },
                content=json.dumps(row),
            )
        except Exception as exc:
            logger.error("Supabase insert HTTP error: %s", exc)
            return None
        if resp.status_code >= 300:
            # Keep an existing v1 Supabase project usable before the included
            # migration is applied. The complete event is already durable in
            # local SQLite; this fallback only omits the new scoring columns.
            if fallback_row is not None and resp.status_code == 400:
                logger.warning(
                    "Supabase schema is still v1; uploading legacy columns. "
                    "Run supabase/schema.sql to sync scoring fields."
                )
                return self._insert_row(fallback_row)
            logger.error(
                "Supabase insert failed (HTTP %d): %s",
                resp.status_code, resp.text[:300],
            )
            return None
        try:
            data = resp.json()
        except Exception as exc:
            logger.error("Supabase insert returned non-JSON: %s", exc)
            return None
        if isinstance(data, list) and data:
            return data[0]
        if isinstance(data, dict):
            return data
        return None

    # ------------------------------------------------------------------
    def _upload_image(self, image_bgr: np.ndarray, device_id: str) -> str:
        """Upload a JPEG to the configured bucket via the Storage REST API.

        The bucket is created as private; we don't generate a public URL —
        instead we return a signed URL the dashboard can use to view it.
        """
        data = _encode_jpeg(image_bgr)
        path = f"{device_id}/{uuid4().hex}.jpg"
        # Path must be percent-encoded for spaces / unicode.
        from urllib.parse import quote

        encoded_path = quote(path, safe="/")

        # 1) Upload.
        upload_resp = self._client.post(
            f"/storage/v1/object/{self._bucket}/{encoded_path}",
            headers={
                "Content-Type": "image/jpeg",
                "x-upsert": "true",
            },
            content=data,
        )
        if upload_resp.status_code >= 300:
            raise RuntimeError(
                f"Storage upload failed (HTTP {upload_resp.status_code}): "
                f"{upload_resp.text[:200]}"
            )

        # 2) Create a signed URL (bucket is private in MVP).
        sign_resp = self._client.post(
            f"/storage/v1/object/sign/{self._bucket}/{encoded_path}",
            headers={"Content-Type": "application/json"},
            content=json.dumps({"expiresIn": 60 * 60 * 24 * 7}),  # 7 days
        )
        if sign_resp.status_code < 300:
            try:
                payload = sign_resp.json()
            except Exception:
                payload = {}
            signed = (
                payload.get("signedURL")
                or payload.get("signedUrl")
                or payload.get("signed_url")
                or ""
            )
            if signed:
                # Supabase returns a path; prefix with the host so the
                # absolute URL works in a browser.
                if signed.startswith("http"):
                    return signed
                return f"{self._url}{signed}"
        # Fallback: just store the storage path so the dashboard can resolve it.
        return f"storage://{self._bucket}/{path}"


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------
_service_lock = threading.Lock()
_service: Optional[SupabaseService] = None


def get_supabase() -> SupabaseService:
    """Return the shared SupabaseService instance."""
    global _service
    with _service_lock:
        if _service is None:
            _service = SupabaseService()
        return _service


def upload_event(
    event_key: str,
    occurred_at: str,
    student_name: str,
    class_name: str,
    waste_type: str,
    waste_category: str,
    actual_side: str,
    expected_side: Optional[str],
    is_correct: Optional[bool],
    score_delta: int,
    confidence: float,
    source: str,
    image_bgr: Optional[np.ndarray] = None,
    device_id: Optional[str] = None,
) -> Optional[dict]:
    """Convenience wrapper around the shared service."""
    return get_supabase().upload_event(
        event_key=event_key,
        occurred_at=occurred_at,
        student_name=student_name,
        class_name=class_name,
        waste_type=waste_type,
        waste_category=waste_category,
        actual_side=actual_side,
        expected_side=expected_side,
        is_correct=is_correct,
        score_delta=score_delta,
        confidence=confidence,
        source=source,
        image_bgr=image_bgr,
        device_id=device_id,
    )
