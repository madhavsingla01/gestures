"""Offline contract tests for the reference ONNX backend plugin."""

from __future__ import annotations

from typing import Any

import numpy as np

from gestures.plugins import assert_backend_plugin, assert_plugin_conforms
from gestures_onnx import ONNXReferenceBackend, PLUGIN_MANIFEST


class _FakeInput:
    name = "images"


class _FakeSession:
    def __init__(self) -> None:
        self.last_feed: dict[str, Any] | None = None

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput()]

    def run(self, _output_names: Any, feed: dict[str, Any]) -> list[np.ndarray]:
        self.last_feed = feed
        return [np.array([[0.85]], dtype=np.float32)]


def test_onnx_reference_backend_offline_contract() -> None:
    session = _FakeSession()
    backend = ONNXReferenceBackend(
        model_path="dummy.onnx",
        session_factory=lambda _path, _providers, _opts: session,
    )
    assert_plugin_conforms(PLUGIN_MANIFEST, backend)
    res = assert_backend_plugin(backend, sample_image=np.full((8, 8, 3), 255, dtype=np.uint8))
    assert res.detected is True
    assert res.confidence == [0.8500000238418579] or abs(res.confidence[0] - 0.85) < 1e-6
    assert session.last_feed is not None and "images" in session.last_feed
    assert session.last_feed["images"].shape == (1, 3, 8, 8)
    assert backend.is_closed is True
