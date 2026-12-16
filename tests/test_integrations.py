"""Tests for Phase 20 — Local REST Service Auth/Rate-Limiting, Envelopes & ActionBridge Safety."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from gestures.integrations import (
    ActionBridge,
    LocalRESTService,
    VersionedEventEnvelope,
    format_mqtt_message,
    format_ros2_message,
    format_websocket_json,
)


def test_event_envelope_and_protocol_formatters():
    env = VersionedEventEnvelope(event_type="gesture.started", payload={"gesture": "PINCH"}, timestamp=10.5)
    restored = VersionedEventEnvelope.from_json(env.to_json())
    assert restored.event_type == "gesture.started"
    assert restored.payload["gesture"] == "PINCH"

    mqtt = format_mqtt_message(env)
    assert mqtt["topic"] == "gestures/events/gesture.started"
    ros2 = format_ros2_message(env)
    assert ros2["event_type"] == "gesture.started"
    assert "PINCH" in format_websocket_json(env)

    with pytest.raises(ValueError):
        VersionedEventEnvelope(event_type="bad", payload={}, schema_version="2.0.0")


def test_local_rest_service_auth_validation_and_roundtrip():
    with LocalRESTService(host="127.0.0.1", port=0, auth_token="secret-tok", rate_limit_requests=20) as svc:
        addr = svc.bound_address
        assert addr is not None and addr[0] == "127.0.0.1"
        base = f"http://{addr[0]}:{addr[1]}"

        with urllib.request.urlopen(f"{base}/health", timeout=3) as resp:
            assert json.loads(resp.read().decode("utf-8"))["status"] == "ok"

        # Unauthorized access rejected
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{base}/events", timeout=3)
        assert exc.value.code == 401

        # Authenticated POST + GET round-trip
        body = VersionedEventEnvelope("gesture.held", {"id": "WAVE"}, timestamp=1.0).to_json().encode("utf-8")
        req = urllib.request.Request(
            f"{base}/events",
            data=body,
            headers={"Authorization": "Bearer secret-tok", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            assert resp.status == 202

        get_req = urllib.request.Request(f"{base}/events", headers={"Authorization": "Bearer secret-tok"})
        with urllib.request.urlopen(get_req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert len(data["events"]) == 1
            assert data["events"][0]["event_type"] == "gesture.held"


def test_action_bridge_dry_run_and_emergency_stop():
    fired = []
    bridge_dry = ActionBridge(dry_run=True)
    bridge_dry.bind("PINCH", "started", fired.append)
    assert bridge_dry.dispatch("PINCH", "started", {"x": 1}) is False
    assert fired == []

    bridge_live = ActionBridge(dry_run=False)
    bridge_live.bind("PINCH", "started", fired.append)
    assert bridge_live.dispatch("PINCH", "started", {"x": 2}) is True
    assert fired == [{"x": 2}]

    bridge_live.emergency_stop()
    assert bridge_live.dispatch("PINCH", "started", {"x": 3}) is False
    assert fired == [{"x": 2}]
    bridge_live.reset_emergency_stop()
    assert bridge_live.dispatch("PINCH", "started", {"x": 4}) is True
    assert len(fired) == 2
