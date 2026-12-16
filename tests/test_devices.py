"""Tests for Phase 17 — Device Discovery, Selection, Observable Fallback & Precision Parity."""

from __future__ import annotations

import numpy as np
import pytest

from gestures.core.devices import (
    COMPATIBILITY_MATRIX,
    discover_devices,
    evaluate_precision_parity,
    select_device,
)
from gestures.core.exceptions import UnsupportedBackendError


def test_device_discovery_and_explicit_fallback():
    devices = {d.device_id: d for d in discover_devices(runtime_probe={"cuda": False, "openvino": True})}
    assert devices["cpu"].available is True
    assert devices["cuda"].available is False
    assert devices["openvino"].available is True

    # Auto picks OpenVINO deterministically when CUDA is unavailable
    auto = select_device("auto", runtime_probe={"cuda": False, "openvino": True})
    assert auto.selected_device == "openvino"
    assert auto.fallback_occurred is False

    # Explicit unavailable CUDA falls back observably to CPU when allowed
    fb = select_device("cuda", precision="fp16", allow_cpu_fallback=True, runtime_probe={"cuda": False})
    assert fb.selected_device == "cpu"
    assert fb.fallback_occurred is True
    assert "unavailable" in (fb.fallback_reason or "")

    # Explicit unavailable CUDA fails loudly when fallback is disabled
    with pytest.raises(UnsupportedBackendError):
        select_device("cuda", allow_cpu_fallback=False, runtime_probe={"cuda": False})

    # Unknown device / precision rejected
    with pytest.raises(ValueError):
        select_device("quantum_tpu")
    with pytest.raises(ValueError):
        select_device("cpu", precision="int2")


def test_precision_parity_and_honest_matrix():
    ref = np.array([0.1, 0.5, 0.9], dtype=np.float32)
    fp16 = ref.astype(np.float16).astype(np.float32)
    report = evaluate_precision_parity(ref, fp16, atol=1e-2)
    assert report.passed is True
    assert report.max_abs_diff < 1e-2

    bad = ref + np.array([0.5, 0.0, 0.0])
    assert evaluate_precision_parity(ref, bad, atol=1e-2).passed is False

    by_provider = {row["provider"]: row["status"] for row in COMPATIBILITY_MATRIX}
    assert by_provider["cpu"] == "verified"
    assert by_provider["cuda"] == "untested_optional_runtime"
