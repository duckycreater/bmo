import hashlib
import json
from unittest.mock import Mock

from robot_api_client import RobotApiClient, stable_json


def test_stable_json_matches_server_wire_format():
    assert stable_json({"b": 2, "a": {"d": 4, "c": 3}}) == '{"a":{"c":3,"d":4},"b":2}'
    assert stable_json({"name": "chai nhựa"}) == '{"name":"chai nhựa"}'


def test_client_rejects_placeholder_configuration():
    client = RobotApiClient("", "short", "pi5")
    assert client.configured is False


def test_badge_observation_id_is_stable_ascii_hash():
    client = RobotApiClient("https://example.test", "s" * 32, "raspberry-pi-01")
    client._request = Mock(return_value={
        "session_id": "session-12345678",
        "identity_token": "a" * 64,
        "account_id": "account-1",
        "nickname": "minhduc",
        "full_name": "Nguyễn Hoàng Sơn",
        "class_name": "8A3",
        "can_earn_points": True,
        "expires_at": 123,
    })
    event_key = "20261101T052702:HOÀNG SƠN:8A3"
    client.verify_badge("session-12345678", {
        "student_name": "HOÀNG SƠN",
        "class_name": "8A3",
        "event_key": event_key,
        "observed_at_ms": 1793485622000,
        "source_camera": "pi5_camera_lan",
        "confidence": 0.95,
    })
    payload = client._request.call_args.args[2]
    assert payload["badge"]["observation_id"] == (
        "badge-" + hashlib.sha256(event_key.encode("utf-8")).hexdigest()
    )
