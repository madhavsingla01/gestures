"""Integration tests for Phase 5 community example packages."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

from gestures.core.backend import BackendRegistry
from gestures.packs.manifest import PackRegistry
from gestures.plugins import (
    PluginRegistry,
    assert_backend_plugin,
    assert_gesture_pack_plugin,
    assert_plugin_conforms,
    register_into,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MINIMAL_DIR = str(_REPO_ROOT / "examples" / "minimal_plugin")
_ONNX_DIR = str(_REPO_ROOT / "examples" / "gestures_onnx")


class _FakeONNXInput:
    name = "input"


class _FakeONNXSession:
    def __init__(self) -> None:
        self.feeds: list[dict[str, Any]] = []

    def get_inputs(self) -> list[_FakeONNXInput]:
        return [_FakeONNXInput()]

    def run(self, _output_names: Any, feed: dict[str, Any]) -> list[np.ndarray]:
        self.feeds.append(feed)
        return [np.array([[0.9]], dtype=np.float32)]


def test_minimal_plugin_example_end_to_end() -> None:
    inserted = False
    if _MINIMAL_DIR not in sys.path:
        sys.path.insert(0, _MINIMAL_DIR)
        inserted = True
    try:
        from minimal_plugin import create_plugin  # type: ignore[import-not-found]

        manifest, factory = create_plugin()
        reg = PluginRegistry()
        reg.register(manifest, factory)

        pack_reg = PackRegistry()
        register_into(reg, manifest.name, pack_registry=pack_reg)
        assert manifest.name in pack_reg.available()

        pack = reg.activate(manifest.name)
        assert_plugin_conforms(manifest, pack)
        assert_gesture_pack_plugin(pack)
        assert pack.gesture_names == ["INDEX_ONLY_UP"]
        reg.close_all()
    finally:
        if inserted and _MINIMAL_DIR in sys.path:
            sys.path.remove(_MINIMAL_DIR)


def test_gestures_onnx_reference_example_offline() -> None:
    inserted = False
    if _ONNX_DIR not in sys.path:
        sys.path.insert(0, _ONNX_DIR)
        inserted = True
    try:
        from gestures_onnx import ONNXReferenceBackend, create_plugin  # type: ignore[import-not-found]

        manifest, factory = create_plugin()
        reg = PluginRegistry()
        reg.register(manifest, factory)

        b_reg = BackendRegistry()
        register_into(reg, manifest.name, backend_registry=b_reg)
        assert b_reg.has(manifest.name)

        session = _FakeONNXSession()
        backend = ONNXReferenceBackend(
            model_path="model.onnx",
            session_factory=lambda _path, _providers, _opts: session,
        )
        assert_plugin_conforms(manifest, backend)
        result = assert_backend_plugin(backend, sample_image=np.full((8, 8, 3), 127, dtype=np.uint8))
        assert result.detected is True
        assert result.confidence is not None and abs(result.confidence[0] - 0.9) < 1e-6
        assert session.feeds and session.feeds[0]["input"].shape == (1, 3, 8, 8)
        assert backend.is_closed is True
        reg.close_all()
    finally:
        if inserted and _ONNX_DIR in sys.path:
            sys.path.remove(_ONNX_DIR)
