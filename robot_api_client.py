"""Authenticated BMO web API client with deterministic request signing."""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Optional


class RobotApiError(RuntimeError):
    def __init__(self, message: str, *, status: int = 0, code: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass(frozen=True)
class VerifiedIdentity:
    session_id: str
    identity_token: str
    account_id: str
    nickname: str
    full_name: str
    class_name: str
    can_earn_points: bool
    expires_at: int


def stable_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class RobotApiClient:
    def __init__(self, base_url: str, shared_secret: str, device_id: str, timeout: float = 8.0):
        self.base_url = base_url.rstrip("/")
        self.shared_secret = shared_secret.encode("utf-8")
        self.device_id = device_id
        self.timeout = max(1.0, float(timeout))

    @property
    def configured(self) -> bool:
        return self.base_url.startswith(("http://", "https://")) and len(self.shared_secret) >= 24

    def verify_badge(self, session_id: str, observation: dict) -> VerifiedIdentity:
        # Pi 4 event keys include the OCR name (Unicode and spaces), while the
        # signed web protocol deliberately accepts only an ASCII identifier.
        # Hashing preserves stable idempotency without leaking a student's
        # name into protocol/document IDs.
        raw_observation_id = str(observation["event_key"])
        observation_id = "badge-" + hashlib.sha256(
            raw_observation_id.encode("utf-8")
        ).hexdigest()
        payload = {
            "session_id": session_id,
            "device_id": self.device_id,
            "method": "badge",
            "badge": {
                "student_name": observation["student_name"],
                "class_name": observation["class_name"],
                "observation_id": observation_id,
                "observed_at_ms": int(observation["observed_at_ms"]),
                "source_camera": observation.get("source_camera") or "pi4_camera",
                "confidence": float(observation["confidence"]),
            },
        }
        return self._identity(self._request("POST", "/api/robot/v2/identity", payload))

    def verify_pin(self, session_id: str, account_id: str, pin: str) -> VerifiedIdentity:
        payload = {
            "session_id": session_id,
            "device_id": self.device_id,
            "method": "pin",
            "account_id": account_id,
            "pin": pin,
        }
        return self._identity(self._request("POST", "/api/robot/v2/identity", payload))

    def post_event(self, payload: dict) -> dict:
        body = dict(payload)
        body["device_id"] = self.device_id
        response = self._request("POST", "/api/robot/v2/events", body)
        return dict(response["receipt"])

    def get_event(self, event_id: str) -> Optional[dict]:
        path = "/api/robot/v2/events/" + urllib.parse.quote(event_id, safe="")
        try:
            response = self._request("GET", path, {})
        except RobotApiError as exc:
            if exc.status == 404:
                return None
            raise
        return dict(response["receipt"])

    def _request(self, method: str, path: str, payload: dict) -> dict:
        if not self.configured:
            raise RobotApiError("Robot API is not configured", code="unconfigured")
        timestamp = str(int(time.time() * 1000))
        nonce = secrets.token_hex(16)
        body_text = stable_json(payload)
        canonical = "\n".join((method.upper(), path, timestamp, nonce, body_text))
        signature = hmac.new(self.shared_secret, canonical.encode("utf-8"), hashlib.sha256).hexdigest()
        request = urllib.request.Request(
            self.base_url + path,
            data=body_text.encode("utf-8") if method.upper() != "GET" else None,
            method=method.upper(),
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "X-BMO-Timestamp": timestamp,
                "X-BMO-Nonce": nonce,
                "X-BMO-Signature": signature,
                "Connection": "close",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read(256 * 1024).decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read(64 * 1024).decode("utf-8", "replace")
            try:
                detail = json.loads(raw)
            except json.JSONDecodeError:
                detail = {}
            raise RobotApiError(
                str(detail.get("error") or detail.get("message") or f"HTTP {exc.code}"),
                status=exc.code,
                code=str(detail.get("code") or "http_error"),
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RobotApiError("Không kết nối được máy chủ BMO", code="network_error") from exc

    @staticmethod
    def _identity(payload: dict) -> VerifiedIdentity:
        return VerifiedIdentity(
            session_id=str(payload["session_id"]),
            identity_token=str(payload["identity_token"]),
            account_id=str(payload["account_id"]),
            nickname=str(payload["nickname"]),
            full_name=str(payload["full_name"]),
            class_name=str(payload["class_name"]),
            can_earn_points=bool(payload["can_earn_points"]),
            expires_at=int(payload["expires_at"]),
        )
