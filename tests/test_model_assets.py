"""Tests for Phase 14 — Model Manifests, Integrity Verification, Cache Cleanup, Pinning & Rollback."""

from __future__ import annotations

import hashlib
import pytest

from gestures.core.exceptions import ModelLoadError
from gestures.models.assets import ModelAssetManager, ModelManifest


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_model_asset_manifest_checksum_pinning_rollback_and_cleanup(tmp_path):
    cache_dir = tmp_path / "model_cache"
    cache_dir.mkdir()
    v1_bytes = b"model-binary-v1"
    v2_bytes = b"model-binary-v2"
    v1_file = cache_dir / "hand_v1.task"
    v2_file = cache_dir / "hand_v2.task"
    v1_file.write_bytes(v1_bytes)
    v2_file.write_bytes(v2_bytes)

    mgr = ModelAssetManager(cache_dir, offline=True)
    m1 = ModelManifest(
        model_id="hand_detector",
        version="1.0.0",
        task="hand",
        format="task",
        backend="mediapipe",
        sha256=_digest(v1_bytes),
        license="Apache-2.0",
        filename="hand_v1.task",
    )
    m2 = ModelManifest(
        model_id="hand_detector",
        version="2.0.0",
        task="hand",
        format="task",
        backend="mediapipe",
        sha256=_digest(v2_bytes),
        license="Apache-2.0",
        filename="hand_v2.task",
    )
    mgr.register(m1, local_path=v1_file, pin=True)
    mgr.register(m2, local_path=v2_file, pin=True)

    assert mgr.inspect_model("hand_detector")["pinned_version"] == "2.0.0"
    assert mgr.resolve_verified("hand_detector", task="hand", backend="mediapipe") == v2_file.resolve()

    # Rollback to 1.0.0
    assert mgr.rollback("hand_detector") == "1.0.0"
    assert mgr.resolve_verified("hand_detector") == v1_file.resolve()

    # Save index & cleanup unpinned files strictly within cache_dir
    mgr.save_index()
    removed = mgr.cleanup_cache(keep_pinned=True)
    assert v2_file.resolve() in removed
    assert v1_file.exists()

    # Compatibility mismatch rejection
    with pytest.raises(ModelLoadError):
        mgr.resolve_verified("hand_detector", backend="onnx")

    # Checksum tampering rejection
    v1_file.write_bytes(b"corrupted")
    with pytest.raises(ModelLoadError):
        mgr.resolve_verified("hand_detector")


def test_model_manifest_rejects_path_traversal_and_offline_blocks_network(tmp_path):
    with pytest.raises(ValueError):
        ModelManifest(
            model_id="bad",
            version="1.0",
            task="hand",
            format="onnx",
            backend="onnx",
            sha256="a" * 64,
            filename="../escape.onnx",
        )

    mgr = ModelAssetManager(tmp_path / "cache", offline=True)
    mgr.register(
        ModelManifest(
            model_id="remote_only",
            version="1.0",
            task="hand",
            format="task",
            backend="mediapipe",
            sha256="b" * 64,
            filename="remote.task",
        ),
        url="https://example.com/remote.task",
    )
    with pytest.raises(ModelLoadError):
        mgr.resolve_verified("remote_only", allow_download=True)
