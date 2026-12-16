"""Structured logging redaction, metrics, path/size guards, retention & diagnostics bundles."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any

import numpy as np

from gestures.core.geometry import is_finite_number

_SENSITIVE_KEY_RE = re.compile(
    r"(password|passwd|secret|token|api[_-]?key|authorization|cookie|credential|raw[_-]?frame|image)",
    re.IGNORECASE,
)
_URL_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)([^/@\s]+)@")


def redact_url_credentials(text: str) -> str:
    """Mask ``user:pass@`` segments inside URL strings."""
    return _URL_CRED_RE.sub(r"\1***@", text)


def redact_sensitive_value(value: Any, *, key: str | None = None) -> Any:
    """Recursively redact secrets, credentials, raw bytes, and image arrays."""
    if key is not None and _SENSITIVE_KEY_RE.search(key):
        if isinstance(value, np.ndarray):
            return f"<redacted ndarray shape={value.shape} dtype={value.dtype}>"
        if isinstance(value, (bytes, bytearray)):
            return f"<redacted bytes len={len(value)}>"
        return "***REDACTED***"

    if isinstance(value, np.ndarray):
        return f"<redacted ndarray shape={value.shape} dtype={value.dtype}>"
    if isinstance(value, (bytes, bytearray)):
        return f"<redacted bytes len={len(value)}>"
    if isinstance(value, str):
        return redact_url_credentials(value)
    if isinstance(value, Mapping):
        return {str(k): redact_sensitive_value(v, key=str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_sensitive_value(v) for v in value]
    return value


def redact_sensitive_fields(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``record`` with secrets and raw image payloads redacted."""
    return {str(k): redact_sensitive_value(v, key=str(k)) for k, v in record.items()}


class StructuredJSONFormatter(logging.Formatter):
    """JSON log formatter that automatically redacts secrets and raw frame arrays."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": record.created,
            "level": record.levelname,
            "logger": record.name,
            "message": redact_url_credentials(record.getMessage()),
        }
        extra_fields = getattr(record, "structured_fields", None)
        if isinstance(extra_fields, Mapping):
            payload["fields"] = redact_sensitive_fields(extra_fields)
        if record.exc_info:
            payload["exception"] = redact_url_credentials(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def ensure_within_directory(base_dir: str | Path, candidate: str | Path) -> Path:
    """Resolve ``candidate`` and guarantee it does not escape ``base_dir``."""
    base = Path(base_dir).expanduser().resolve()
    target = Path(candidate)
    resolved = (target if target.is_absolute() else (base / target)).expanduser().resolve()
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise ValueError(
            f"Path traversal blocked: {str(candidate)!r} escapes allowed root {str(base)!r}."
        ) from exc
    return resolved


def validate_frame_bounds(
    image_or_shape: Any,
    *,
    max_width: int = 7680,
    max_height: int = 4320,
    max_pixels: int = 33_177_600,
) -> tuple[int, int]:
    """Validate image dimensions against explicit memory/resource bounds."""
    shape = getattr(image_or_shape, "shape", image_or_shape)
    if not isinstance(shape, tuple) or len(shape) < 2:
        raise ValueError("Expected an image array or (height, width, ...) shape tuple.")
    h, w = int(shape[0]), int(shape[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"Frame dimensions must be positive, got ({w}x{h}).")
    if w > max_width or h > max_height or (w * h) > max_pixels:
        raise ValueError(
            f"Frame dimensions {w}x{h} exceed configured limits ({max_width}x{max_height}, max {max_pixels} px)."
        )
    return (w, h)


class PipelineMetrics:
    """Thread-safe observability counters and gauges for runtime pipelines."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frames_processed = 0
        self._frames_dropped = 0
        self._error_counts: dict[str, int] = {}
        self._queue_depth = 0
        self._backend_states: dict[str, str] = {}
        self._stage_latencies_ms: dict[str, float] = {}
        self._started_at = time.monotonic()

    def record_frame(self, *, latency_ms: float | None = None, stage: str = "total") -> None:
        with self._lock:
            self._frames_processed += 1
            if latency_ms is not None and is_finite_number(latency_ms) and latency_ms >= 0.0:
                self._stage_latencies_ms[stage] = float(latency_ms)

    def record_dropped(self, count: int = 1) -> None:
        with self._lock:
            self._frames_dropped += max(0, int(count))

    def record_error(self, category: str) -> None:
        with self._lock:
            self._error_counts[category] = self._error_counts.get(category, 0) + 1

    def set_queue_depth(self, depth: int) -> None:
        with self._lock:
            self._queue_depth = max(0, int(depth))

    def set_backend_state(self, name: str, state: str) -> None:
        with self._lock:
            self._backend_states[name] = str(state)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            elapsed = max(1e-6, time.monotonic() - self._started_at)
            return {
                "uptime_seconds": elapsed,
                "frames_processed": self._frames_processed,
                "frames_dropped": self._frames_dropped,
                "estimated_fps": self._frames_processed / elapsed,
                "queue_depth": self._queue_depth,
                "backend_states": dict(self._backend_states),
                "last_stage_latency_ms": dict(self._stage_latencies_ms),
                "error_counts": dict(self._error_counts),
            }


@dataclass(frozen=True, slots=True)
class DataRetentionPolicy:
    """Retention bounds for local recordings, datasets, caches, or logs."""

    max_age_seconds: float | None = None
    max_total_bytes: int | None = None

    def apply(self, directory: str | Path, *, now: float | None = None, dry_run: bool = False) -> list[Path]:
        """Identify or delete files strictly inside ``directory`` exceeding age or total-size bounds."""
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            return []
        current_ts = time.time() if now is None else float(now)
        files: list[tuple[Path, float, int]] = []
        for entry in root.rglob("*"):
            confined = ensure_within_directory(root, entry)
            if confined.is_file():
                st = confined.stat()
                files.append((confined, st.st_mtime, st.st_size))

        to_delete: set[Path] = set()
        if self.max_age_seconds is not None:
            for path, mtime, _ in files:
                if (current_ts - mtime) > self.max_age_seconds:
                    to_delete.add(path)

        if self.max_total_bytes is not None:
            survivors = sorted(
                [(p, mt, sz) for p, mt, sz in files if p not in to_delete],
                key=lambda item: item[1],
            )
            total = sum(sz for _, _, sz in survivors)
            for path, _, sz in survivors:
                if total <= self.max_total_bytes:
                    break
                to_delete.add(path)
                total -= sz

        ordered = sorted(to_delete)
        if not dry_run:
            for path in ordered:
                path.unlink(missing_ok=True)
        return ordered


class PermissionGuard:
    """Explicit opt-in permission registry for cameras, screen, network & uploads."""

    def __init__(
        self,
        *,
        allow_camera: bool = True,
        allow_screen: bool = False,
        allow_network_streams: bool = False,
        allow_remote_upload: bool = False,
        on_denied: Callable[[str], None] | None = None,
    ) -> None:
        self._perms: dict[str, bool] = {
            "camera": bool(allow_camera),
            "screen": bool(allow_screen),
            "network_stream": bool(allow_network_streams),
            "remote_upload": bool(allow_remote_upload),
        }
        self._on_denied = on_denied

    def is_allowed(self, capability: str) -> bool:
        return bool(self._perms.get(capability, False))

    def require(self, capability: str) -> None:
        if not self.is_allowed(capability):
            if self._on_denied is not None:
                self._on_denied(capability)
            raise PermissionError(
                f"Permission for {capability!r} is disabled. Enable it explicitly via PermissionGuard."
            )

    def grant(self, capability: str) -> None:
        self._perms[capability] = True

    def revoke(self, capability: str) -> None:
        self._perms[capability] = False


def strip_raw_frame_data(result: Any) -> Any:
    """Data-minimization helper clearing ``result.image`` while keeping landmarks/metadata."""
    if hasattr(result, "image"):
        import copy as _copy
        minimized = _copy.copy(result)
        minimized.image = None
        return minimized
    return result


def export_diagnostics_bundle(
    output_path: str | Path,
    *,
    metrics: PipelineMetrics | None = None,
    extra_info: Mapping[str, Any] | None = None,
    allowed_root: str | Path | None = None,
) -> Path:
    """Write a redacted diagnostics JSON support bundle excluding raw frames & secrets."""
    target = (
        ensure_within_directory(allowed_root, output_path)
        if allowed_root is not None
        else Path(output_path).expanduser().resolve()
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "bundle_version": "1.0.0",
        "generated_at": time.time(),
        "disclosure": "Excludes raw video frames, binary image buffers, credentials, and secrets by default.",
        "metrics": metrics.snapshot() if metrics is not None else {},
        "info": redact_sensitive_fields(extra_info or {}),
    }
    target.write_text(json.dumps(bundle, indent=2, default=str), encoding="utf-8")
    return target


__all__ = [
    "DataRetentionPolicy",
    "PermissionGuard",
    "PipelineMetrics",
    "StructuredJSONFormatter",
    "ensure_within_directory",
    "export_diagnostics_bundle",
    "redact_sensitive_fields",
    "redact_sensitive_value",
    "redact_url_credentials",
    "strip_raw_frame_data",
    "validate_frame_bounds",
]
