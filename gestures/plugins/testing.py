"""Reusable contract test helpers for third-party gesture plugin authors."""

from __future__ import annotations

from typing import Any

import numpy as np

from gestures.core.result import VisionResult
from gestures.plugins.registry import PluginManifest, run_plugin_conformance


def assert_plugin_conforms(manifest: PluginManifest, instance: Any) -> None:
    """Assert that ``instance`` passes :func:`run_plugin_conformance` for ``manifest``."""
    result = run_plugin_conformance(manifest, instance)
    if not result.passed:
        joined = "; ".join(result.errors)
        raise AssertionError(f"Plugin {manifest.name!r} ({manifest.extension_point}) failed conformance: {joined}")


def assert_backend_plugin(backend: Any, *, sample_image: np.ndarray | None = None) -> VisionResult:
    """Run a minimal load -> detect -> close lifecycle check on a backend plugin."""
    img = np.zeros((16, 16, 3), dtype=np.uint8) if sample_image is None else sample_image
    backend.load()
    try:
        result = backend.detect(img)
        assert isinstance(result, VisionResult), f"backend.detect() must return VisionResult, got {type(result)!r}."
        return result
    finally:
        backend.close()


def assert_input_source_plugin(source: Any) -> Any:
    """Run a minimal start -> read_frame -> stop -> close check on an input source plugin."""
    source.start()
    try:
        return source.read_frame()
    finally:
        source.stop()
        source.close()


def assert_tracker_plugin(tracker: Any) -> list[int]:
    """Run update -> reset behavioral checks on a tracker plugin."""
    ids = tracker.update([(0.1, 0.1, 0.0), (0.8, 0.8, 0.0)])
    assert isinstance(ids, list) and len(ids) == 2, "tracker.update() must return one ID per detection."
    tracker.reset()
    assert tracker.objects == {}, "tracker.reset() must clear tracker.objects."
    return ids


def assert_classifier_plugin(classifier: Any, sample_features: Any) -> Any:
    """Verify a single-frame classifier returns a non-None prediction."""
    prediction = classifier.classify(sample_features)
    assert prediction is not None, "classifier.classify() must not return None."
    return prediction


def assert_gesture_pack_plugin(pack: Any) -> None:
    """Verify a gesture pack exposes names, length, iteration, and lookup."""
    assert isinstance(pack.name, str) and pack.name.strip(), "pack.name must be non-empty."
    names = list(pack.gesture_names)
    assert len(pack) == len(names), "len(pack) must equal len(pack.gesture_names)."
    assert len(list(iter(pack))) == len(names), "iter(pack) must yield all gesture definitions."
    if names:
        assert pack.get(names[0]) is not None, "pack.get(name) must return the first gesture definition."


__all__ = [
    "assert_backend_plugin",
    "assert_classifier_plugin",
    "assert_gesture_pack_plugin",
    "assert_input_source_plugin",
    "assert_plugin_conforms",
    "assert_tracker_plugin",
]
