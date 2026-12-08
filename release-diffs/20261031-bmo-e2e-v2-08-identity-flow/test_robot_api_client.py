import json

from robot_api_client import RobotApiClient, stable_json


def test_stable_json_matches_server_wire_format():
    assert stable_json({"b": 2, "a": {"d": 4, "c": 3}}) == '{"a":{"c":3,"d":4},"b":2}'
    assert stable_json({"name": "chai nhựa"}) == '{"name":"chai nhựa"}'


def test_client_rejects_placeholder_configuration():
    client = RobotApiClient("", "short", "pi5")
    assert client.configured is False
