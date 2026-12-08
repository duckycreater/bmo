from __future__ import annotations

import numpy as np

from groq_classifier import VisionService
from utils import WastePick


class _Response:
    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _Client:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.path = ""
        self.body: dict = {}

    def post(self, path: str, json: dict) -> _Response:
        self.path = path
        self.body = json
        return _Response(self.payload)


def _service(provider: str, payload: dict) -> tuple[VisionService, _Client]:
    service = VisionService.__new__(VisionService)
    service.provider = provider
    service._model = "gemini-3.5-flash-lite" if provider == "gemini" else "rollback"
    service.enabled = True
    client = _Client(payload)
    service._client = client
    return service, client


def test_gemini_uses_inline_images_and_json_response_mode() -> None:
    service, client = _service(
        "gemini",
        {
            "candidates": [{
                "content": {"parts": [{"text": '{"category":"organic"}'}]}
            }]
        },
    )
    result = service._request_json(
        "classify", [np.zeros((40, 60, 3), dtype=np.uint8)],
        temperature=0.0, max_tokens=180,
    )
    assert result == {"category": "organic"}
    assert client.path == "/models/gemini-3.5-flash-lite:generateContent"
    assert client.body["generationConfig"]["responseMimeType"] == "application/json"
    parts = client.body["contents"][0]["parts"]
    assert parts[0] == {"text": "classify"}
    assert parts[1]["inline_data"]["mime_type"] == "image/jpeg"
    assert not parts[1]["inline_data"]["data"].startswith("data:")


def test_groq_rollback_keeps_openai_compatible_payload() -> None:
    service, client = _service(
        "groq",
        {"choices": [{"message": {"content": '{"category":"inorganic"}'}}]},
    )
    result = service._request_json(
        "classify", [np.zeros((40, 60, 3), dtype=np.uint8)],
        temperature=0.0, max_tokens=180,
    )
    assert result == {"category": "inorganic"}
    assert client.path == "/chat/completions"
    assert client.body["response_format"] == {"type": "json_object"}
    image_url = client.body["messages"][0]["content"][1]["image_url"]["url"]
    assert image_url.startswith("data:image/jpeg;base64,")


def test_live_classifier_rejects_static_scene_without_presented_object() -> None:
    service, _ = _service(
        "gemini",
        {"candidates": [{"content": {"parts": [{"text": (
            '{"object_present":false,"waste_name":"không có vật",'
            '"category":"unknown","confidence":0,"bbox":null}'
        )}]}}]},
    )
    result = service.classify_waste(
        np.zeros((120, 160, 3), dtype=np.uint8),
        WastePick("book", 0.9, (10, 20, 100, 110)),
    )
    assert result.source == "local_fallback"


def test_live_classifier_requires_and_uses_gemini_object_box() -> None:
    service, _ = _service(
        "gemini",
        {"candidates": [{"content": {"parts": [{"text": (
            '{"object_present":true,"waste_name":"chai nhựa",'
            '"category":"inorganic","material_family":"plastic",'
            '"confidence":0.91,"bbox":[0.2,0.1,0.6,0.8]}'
        )}]}}]},
    )
    result = service.classify_waste(
        np.zeros((120, 160, 3), dtype=np.uint8),
        WastePick("unclassified_object", 0.5, (10, 20, 100, 110)),
    )
    assert result.source == "gemini_live_crop"
    assert result.waste_name == "chai nhựa"
    assert result.object_bbox == (0.2, 0.1, 0.6, 0.8)


def test_groq_bin_locator_returns_mouths_and_label_categories() -> None:
    content = (
        '{"two_bins_visible":true,"confidence":0.84,'
        '"image_left_mouth":[[0.05,0.45],[0.42,0.45],[0.42,0.70],[0.05,0.70]],'
        '"image_right_mouth":[[0.58,0.45],[0.95,0.45],[0.95,0.70],[0.58,0.70]],'
        '"image_left_category":"organic","image_right_category":"inorganic",'
        '"partly_occluded":true}'
    )
    service, _ = _service(
        "groq", {"choices": [{"message": {"content": content}}]}
    )
    result = service.locate_bin_mouths(np.zeros((480, 640, 3), np.uint8))
    assert result is not None
    assert result["image_left_category"] == "organic"
    assert result["image_right_category"] == "inorganic"
    assert result["partly_occluded"] is True
