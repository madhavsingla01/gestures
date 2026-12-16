"""Tests for Phase 22 — Structured Logging, Redaction, Bounds, Path Guards, Retention & Privacy."""

from __future__ import annotations

import json
import logging
import os
import numpy as np
import pytest

from gestures.core.observability import (
    DataRetentionPolicy,
    PermissionGuard,
    PipelineMetrics,
    StructuredJSONFormatter,
    ensure_within_directory,
    export_diagnostics_bundle,
    redact_sensitive_fields,
    strip_raw_frame_data,
    validate_frame_bounds,
)
from gestures.core.result import VisionResult


def test_log_redaction_and_structured_json_formatter():
    raw = {
        "api_key": "super-secret",
        "stream_url": "rtsp://admin:pass123@192.168.1.5:554/stream",
        "frame": np.zeros((10, 10, 3), dtype=np.uint8),
        "safe": "ok",
    }
    redacted = redact_sensitive_fields(raw)
    assert redacted["api_key"] == "***REDACTED***"
    assert "pass123" not in redacted["stream_url"]
    assert "<redacted ndarray" in redacted["frame"]
    assert redacted["safe"] == "ok"

    formatter = StructuredJSONFormatter()
    rec = logging.LogRecord("gestures.test", logging.INFO, __file__, 1, "url rtsp://user:pw@host/live", (), None)
    rec.structured_fields = {"token": "abc"}
    parsed = json.loads(formatter.format(rec))
    assert "pw@" not in parsed["message"]
    assert parsed["fields"]["token"] == "***REDACTED***"


def test_path_traversal_frame_bounds_and_retention(tmp_path):
    base = tmp_path / "root"
    base.mkdir()
    ok = ensure_within_directory(base, "sub/file.json")
    assert str(ok).startswith(str(base.resolve()))
    with pytest.raises(ValueError):
        ensure_within_directory(base, "../escape.json")

    assert validate_frame_bounds((480, 640, 3)) == (640, 480)
    with pytest.raises(ValueError):
        validate_frame_bounds((10000, 10000, 3), max_width=1920, max_height=1080)

    old_file = base / "old.bin"
    new_file = base / "new.bin"
    old_file.write_bytes(b"12345")
    new_file.write_bytes(b"67890")
    os.utime(old_file, (1000.0, 1000.0))
    os.utime(new_file, (2000.0, 2000.0))

    deleted = DataRetentionPolicy(max_age_seconds=500.0).apply(base, now=2100.0, dry_run=False)
    assert deleted == [old_file.resolve()]
    assert not old_file.exists() and new_file.exists()


def test_permissions_data_minimization_metrics_and_diagnostics_bundle(tmp_path):
    guard = PermissionGuard(allow_camera=True, allow_remote_upload=False)
    guard.require("camera")
    with pytest.raises(PermissionError):
        guard.require("remote_upload")

    res = VisionResult(detected=True, image=np.ones((4, 4, 3), dtype=np.uint8))
    minimized = strip_raw_frame_data(res)
    assert minimized.image is None
    assert res.image is not None

    metrics = PipelineMetrics()
    metrics.record_frame(latency_ms=4.2, stage="total")
    metrics.record_dropped(2)
    metrics.record_error("decode")
    metrics.set_queue_depth(3)
    metrics.set_backend_state("mediapipe", "ready")

    bundle_path = export_diagnostics_bundle(
        tmp_path / "diag.json",
        metrics=metrics,
        extra_info={"password": "nope", "raw_frame": np.zeros((2, 2, 3))},
        allowed_root=tmp_path,
    )
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert bundle["metrics"]["frames_processed"] == 1
    assert bundle["metrics"]["frames_dropped"] == 2
    assert bundle["info"]["password"] == "***REDACTED***"
    assert "<redacted ndarray" in bundle["info"]["raw_frame"]
