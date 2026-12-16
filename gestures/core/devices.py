"""Hardware accelerator capability discovery, explicit device selection & precision parity."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import importlib.util
import platform
from typing import Any

import numpy as np

from gestures.core.exceptions import UnsupportedBackendError


@dataclass(frozen=True, slots=True)
class DeviceInfo:
    """Vendor-neutral descriptor for one compute device or runtime provider."""

    device_id: str
    device_type: str  # "cpu" | "gpu" | "npu" | "edge"
    vendor: str
    provider: str
    runtime: str
    available: bool
    notes: str = ""


@dataclass(frozen=True, slots=True)
class DeviceSelectionResult:
    """Observable outcome returned by :func:`select_device`."""

    requested: str
    selected_device: str
    provider: str
    precision_mode: str
    fallback_occurred: bool
    fallback_reason: str | None = None


@dataclass(frozen=True, slots=True)
class PrecisionParityReport:
    """Numerical difference report comparing FP32 baseline against lower-precision output."""

    passed: bool
    max_abs_diff: float
    mean_abs_diff: float
    atol: float
    rtol: float


_SUPPORTED_PRECISIONS = frozenset({"fp32", "fp16", "int8"})
_DEFAULT_AUTO_ORDER = ("cuda", "directml", "coreml", "openvino", "arm_edge", "cpu")

# Honest matrix: only combinations actually tested in this environment are marked "verified".
COMPATIBILITY_MATRIX: tuple[dict[str, str], ...] = (
    {
        "provider": "cpu",
        "runtime": "mediapipe/numpy",
        "os": "windows/linux",
        "precision": "fp32",
        "status": "verified",
        "notes": "Baseline CPU path tested via automated suite.",
    },
    {
        "provider": "cuda",
        "runtime": "onnxruntime-gpu / torch",
        "os": "windows/linux",
        "precision": "fp32/fp16",
        "status": "untested_optional_runtime",
        "notes": "Requires optional CUDA drivers and runtime extra.",
    },
    {
        "provider": "tensorrt",
        "runtime": "onnxruntime-gpu",
        "os": "linux/windows",
        "precision": "fp16/int8",
        "status": "untested_optional_runtime",
        "notes": "Requires TensorRT libraries and NVIDIA GPU validation.",
    },
    {
        "provider": "openvino",
        "runtime": "openvino",
        "os": "windows/linux",
        "precision": "fp32/fp16/int8",
        "status": "untested_optional_runtime",
        "notes": "Requires Intel OpenVINO runtime extra.",
    },
    {
        "provider": "directml",
        "runtime": "onnxruntime-directml",
        "os": "windows",
        "precision": "fp32/fp16",
        "status": "untested_optional_runtime",
        "notes": "Requires Windows DirectML runtime extra.",
    },
    {
        "provider": "coreml",
        "runtime": "onnxruntime / coremltools",
        "os": "macos",
        "precision": "fp16",
        "status": "untested_optional_runtime",
        "notes": "Requires macOS Apple Silicon/CoreML validation.",
    },
    {
        "provider": "arm_edge",
        "runtime": "ai-edge-litert / tflite",
        "os": "linux-arm",
        "precision": "fp32/int8",
        "status": "untested_optional_runtime",
        "notes": "Requires ARM edge hardware and LiteRT/TFLite runtime extra.",
    },
)


def _has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _default_runtime_probe() -> dict[str, bool]:
    has_ort = _has_package("onnxruntime")
    has_torch = _has_package("torch")
    has_ov = _has_package("openvino")
    has_tflite = _has_package("ai_edge_litert") or _has_package("tflite_runtime")
    arch = platform.machine().lower()
    sys_name = platform.system().lower()
    return {
        "cpu": True,
        "cuda": False,       # Never assume CUDA GPU driver exists from package presence alone
        "tensorrt": False,
        "openvino": has_ov,
        "directml": has_ort and sys_name == "windows" and False,
        "coreml": has_ort and sys_name == "darwin" and False,
        "arm_edge": has_tflite and ("arm" in arch or "aarch64" in arch),
        "onnxruntime": has_ort,
        "torch": has_torch,
    }


def discover_devices(
    *,
    runtime_probe: Mapping[str, bool] | None = None,
) -> tuple[DeviceInfo, ...]:
    """Report available CPU and optional accelerator providers without importing heavy SDKs."""
    probe = dict(_default_runtime_probe())
    if runtime_probe is not None:
        probe.update({k.lower(): bool(v) for k, v in runtime_probe.items()})

    return (
        DeviceInfo("cpu", "cpu", "generic", "CPUExecutionProvider", "core", True, "Always-available baseline."),
        DeviceInfo("cuda", "gpu", "nvidia", "CUDAExecutionProvider", "onnxruntime/torch", probe.get("cuda", False)),
        DeviceInfo("tensorrt", "gpu", "nvidia", "TensorrtExecutionProvider", "onnxruntime", probe.get("tensorrt", False)),
        DeviceInfo("openvino", "npu", "intel", "OpenVINOExecutionProvider", "openvino", probe.get("openvino", False)),
        DeviceInfo("directml", "gpu", "microsoft", "DmlExecutionProvider", "onnxruntime", probe.get("directml", False)),
        DeviceInfo("coreml", "npu", "apple", "CoreMLExecutionProvider", "onnxruntime/coreml", probe.get("coreml", False)),
        DeviceInfo("arm_edge", "edge", "arm", "TFLiteXNNPACK", "litert/tflite", probe.get("arm_edge", False)),
    )


def select_device(
    requested: str = "cpu",
    *,
    precision: str = "fp32",
    allow_cpu_fallback: bool = True,
    provider_order: Sequence[str] = _DEFAULT_AUTO_ORDER,
    runtime_probe: Mapping[str, bool] | None = None,
) -> DeviceSelectionResult:
    """Resolve an explicit or deterministic ``"auto"`` device selection with observable fallback."""
    req = requested.strip().lower()
    prec = precision.strip().lower()
    if prec not in _SUPPORTED_PRECISIONS:
        raise ValueError(
            f"Unsupported precision mode {precision!r}. Expected one of {sorted(_SUPPORTED_PRECISIONS)}."
        )

    devices = {d.device_id: d for d in discover_devices(runtime_probe=runtime_probe)}
    if req == "auto":
        for candidate in provider_order:
            key = candidate.strip().lower()
            info = devices.get(key)
            if info is not None and info.available:
                return DeviceSelectionResult(
                    requested="auto",
                    selected_device=info.device_id,
                    provider=info.provider,
                    precision_mode=prec,
                    fallback_occurred=False,
                )
        cpu = devices["cpu"]
        return DeviceSelectionResult(
            requested="auto",
            selected_device=cpu.device_id,
            provider=cpu.provider,
            precision_mode=prec,
            fallback_occurred=True,
            fallback_reason="No preferred hardware accelerator available; fell back to CPU.",
        )

    info = devices.get(req)
    if info is None:
        raise ValueError(f"Unknown device/provider {requested!r}. Known: {sorted(devices)}.")
    if info.available:
        return DeviceSelectionResult(
            requested=req,
            selected_device=info.device_id,
            provider=info.provider,
            precision_mode=prec,
            fallback_occurred=False,
        )

    if allow_cpu_fallback:
        cpu = devices["cpu"]
        return DeviceSelectionResult(
            requested=req,
            selected_device=cpu.device_id,
            provider=cpu.provider,
            precision_mode=prec,
            fallback_occurred=True,
            fallback_reason=f"Requested device {req!r} is unavailable; fell back to CPU.",
        )

    available = tuple(sorted(k for k, v in devices.items() if v.available))
    raise UnsupportedBackendError(
        req,
        reason=f"Requested hardware device/provider {req!r} is unavailable and CPU fallback is disabled.",
        available_backends=available,
    )


def evaluate_precision_parity(
    reference_outputs: Any,
    candidate_outputs: Any,
    *,
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> PrecisionParityReport:
    """Compare FP32 reference arrays against FP16/int8 outputs within tolerance."""
    ref = np.asarray(reference_outputs, dtype=np.float64)
    cand = np.asarray(candidate_outputs, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ValueError(f"Shape mismatch: reference {ref.shape} vs candidate {cand.shape}.")
    abs_diff = np.abs(ref - cand)
    max_diff = float(np.max(abs_diff)) if abs_diff.size else 0.0
    mean_diff = float(np.mean(abs_diff)) if abs_diff.size else 0.0
    passed = bool(np.allclose(ref, cand, atol=atol, rtol=rtol))
    return PrecisionParityReport(
        passed=passed,
        max_abs_diff=max_diff,
        mean_abs_diff=mean_diff,
        atol=float(atol),
        rtol=float(rtol),
    )


__all__ = [
    "COMPATIBILITY_MATRIX",
    "DeviceInfo",
    "DeviceSelectionResult",
    "PrecisionParityReport",
    "discover_devices",
    "evaluate_precision_parity",
    "select_device",
]
