"""Multi-webcam management, runtime camera hot-swapping, and timestamp synchronization."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import numbers
import sys
import threading
from typing import Any

import cv2
import numpy as np

from gestures.core.frame import Frame
from gestures.core.logger import get_logger
from gestures.input.base import BaseInput
from gestures.input.camera import Camera
from gestures.input.policies import ReconnectPolicy, _validate_finite_float, _validate_int

logger = get_logger(__name__)

_VALID_SYNC_STRATEGIES = frozenset({"nearest", "latest", "drop_stale"})


def scan_cameras(max_index: int = 10, *, cv2_module: Any = None) -> list[int]:
    """Return camera indices that open and produce at least one frame."""
    backend = cv2 if cv2_module is None else cv2_module
    available: list[int] = []
    for index in range(max_index):
        capture = backend.VideoCapture(index)
        try:
            if capture.isOpened():
                success, _ = capture.read()
                if success:
                    available.append(index)
        finally:
            capture.release()
    return available


def _validate_non_subnormal_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number.")
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}.")
    if result != 0.0 and abs(result) < sys.float_info.min:
        raise ValueError(f"{name} must not be a subnormal float.")
    return result


def _validate_positive_fps(value: Any, name: str = "fps") -> float:
    result = _validate_finite_float(value, name, min_value=0.0, strict_positive=True)
    if result < sys.float_info.min or not math.isfinite(1.0 / result):
        raise ValueError(
            f"{name} must be a normal positive float with a finite reciprocal (1.0 / {name})."
        )
    return result


def _validate_max_frames(max_frames: Any) -> int | None:
    if max_frames is None:
        return None
    return _validate_int(max_frames, "max_frames", min_value=0)


def _is_valid_timestamp(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return False
    return math.isfinite(float(value))


def _normalize_bgr_for_composite(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 1:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


@dataclass(frozen=True, slots=True)
class SyncedFrameBundle:
    """A timestamp-aligned set of frames from multiple input sources."""

    frames: dict[str, Frame]
    timestamp: float
    skew_ms: float
    frame_id: int = 0
    dropped_sources: tuple[str, ...] = ()


class TimestampSynchronizer:
    """Aligns multi-stream :class:`Frame` streams within a configurable skew tolerance."""

    def __init__(
        self,
        tolerance_ms: float = 50.0,
        *,
        strategy: str = "nearest",
        max_buffer_per_source: int = 32,
        clock_offsets: Mapping[str, float] | None = None,
        reference_source: str | None = None,
    ) -> None:
        tol_ms = _validate_non_subnormal_float(tolerance_ms, "tolerance_ms", min_value=0.0)
        if not isinstance(strategy, str):
            raise ValueError(
                f"Invalid sync strategy {strategy!r}. Expected one of {sorted(_VALID_SYNC_STRATEGIES)}."
            )
        normalized_strategy = strategy.strip().lower()
        if normalized_strategy not in _VALID_SYNC_STRATEGIES:
            raise ValueError(
                f"Invalid sync strategy {strategy!r}. Expected one of {sorted(_VALID_SYNC_STRATEGIES)}."
            )
        max_buf = _validate_int(
            max_buffer_per_source, "max_buffer_per_source", min_value=1
        )

        validated_offsets: dict[str, float] = {}
        for k, v in (clock_offsets or {}).items():
            key = str(k)
            validated_offsets[key] = _validate_non_subnormal_float(
                v, f"clock_offsets[{key!r}]"
            )

        self.tolerance_ms = tol_ms
        self.tolerance_sec = tol_ms / 1000.0
        self.strategy = normalized_strategy
        self.max_buffer_per_source = max_buf
        self.clock_offsets: dict[str, float] = validated_offsets
        self.reference_source = reference_source
        self._buffers: dict[str, deque[tuple[float, Frame]]] = {}
        self._bundle_id = 0
        self._lock = threading.RLock()

    def adjusted_timestamp(self, source: str, frame: Frame) -> float:
        """Return ``frame.timestamp`` adjusted by any calibrated clock offset."""
        raw_ts = frame.timestamp
        if not _is_valid_timestamp(raw_ts):
            raise ValueError(f"Frame timestamp for source {source!r} must be a finite number.")
        with self._lock:
            offset = self.clock_offsets.get(source, 0.0)
        ts = float(raw_ts) + offset
        if not math.isfinite(ts):
            raise ValueError(f"Adjusted timestamp for source {source!r} is not finite.")
        return ts

    def push(self, source: str, frame: Frame) -> None:
        """Buffer a frame from ``source`` using its adjusted timestamp."""
        with self._lock:
            try:
                ts = self.adjusted_timestamp(source, frame)
            except ValueError as exc:
                logger.warning(f"Ignoring frame with invalid timestamp from {source!r}: {exc}")
                return
            buf = self._buffers.setdefault(source, deque(maxlen=self.max_buffer_per_source))
            buf.append((ts, frame))

    def push_many(self, frames: Mapping[str, Frame]) -> None:
        """Push a mapping of ``{source_name: Frame}`` into the synchronizer."""
        for source, frame in frames.items():
            self.push(source, frame)

    def sync(self, sources: Sequence[str] | None = None) -> SyncedFrameBundle | None:
        """Attempt to produce one synchronized :class:`SyncedFrameBundle`."""
        with self._lock:
            target_sources = (
                list(dict.fromkeys(sources))
                if sources is not None
                else sorted(self._buffers.keys())
            )
            if not target_sources:
                return None
            if any(not self._buffers.get(src) for src in target_sources):
                return None

            if self.strategy == "latest":
                candidates = {src: self._buffers[src][-1] for src in target_sources}
                timestamps = [ts for ts, _ in candidates.values()]
                if not all(math.isfinite(ts) for ts in timestamps):
                    return None
                skew_sec = max(timestamps) - min(timestamps)
                skew_ms = skew_sec * 1000.0
                bundle_ts = sum(timestamps) / len(timestamps)
                if (
                    not math.isfinite(skew_sec)
                    or not math.isfinite(skew_ms)
                    or not math.isfinite(bundle_ts)
                    or skew_sec > self.tolerance_sec
                ):
                    return None
                for src in target_sources:
                    self._buffers[src].clear()
                bundle = SyncedFrameBundle(
                    frames={src: frame for src, (_, frame) in candidates.items()},
                    timestamp=bundle_ts,
                    skew_ms=skew_ms,
                    frame_id=self._bundle_id,
                )
                self._bundle_id += 1
                return bundle

            dropped_sources_list: list[str] = []
            if self.strategy == "drop_stale":
                newest_per_source = {src: self._buffers[src][-1][0] for src in target_sources}
                if not all(math.isfinite(ts) for ts in newest_per_source.values()):
                    return None
                newest_ts = max(newest_per_source.values())
                cutoff = newest_ts - self.tolerance_sec
                for src in target_sources:
                    buf = self._buffers[src]
                    pruned = False
                    while buf and buf[0][0] < cutoff:
                        buf.popleft()
                        pruned = True
                    if pruned:
                        dropped_sources_list.append(src)
                if any(not self._buffers[src] for src in target_sources):
                    return None

            # "nearest" (and post-prune "drop_stale"): search candidate anchors newest-first.
            if self.reference_source and self.reference_source in target_sources:
                candidate_anchors = [
                    ts
                    for ts, _ in reversed(self._buffers[self.reference_source])
                    if math.isfinite(ts)
                ]
            else:
                candidate_anchors = sorted(
                    {
                        ts
                        for src in target_sources
                        for ts, _ in self._buffers[src]
                        if math.isfinite(ts)
                    },
                    reverse=True,
                )

            best_score: tuple[float, float] | None = None
            best_matched_idx: dict[str, int] | None = None
            best_matched_ts: list[float] | None = None
            best_skew_ms = 0.0
            best_bundle_ts = 0.0

            for anchor_ts in candidate_anchors:
                matched_idx: dict[str, int] = {}
                matched_ts: list[float] = []
                valid = True
                for src in target_sources:
                    buf = self._buffers[src]
                    best_i = -1
                    best_diff = float("inf")
                    for idx, (ts, _) in enumerate(buf):
                        if not math.isfinite(ts):
                            continue
                        diff = abs(ts - anchor_ts)
                        if diff <= best_diff:
                            best_diff = diff
                            best_i = idx
                    if (
                        best_i < 0
                        or not math.isfinite(best_diff)
                        or best_diff > self.tolerance_sec
                    ):
                        valid = False
                        break
                    matched_idx[src] = best_i
                    matched_ts.append(buf[best_i][0])

                if not valid or not matched_ts:
                    continue

                skew_sec = max(matched_ts) - min(matched_ts)
                skew_ms = skew_sec * 1000.0
                bundle_ts = sum(matched_ts) / len(matched_ts)
                if (
                    not math.isfinite(skew_sec)
                    or not math.isfinite(skew_ms)
                    or not math.isfinite(bundle_ts)
                    or skew_sec > self.tolerance_sec
                ):
                    continue

                score = (bundle_ts, -skew_sec)
                if best_score is None or score > best_score:
                    best_score = score
                    best_matched_idx = matched_idx
                    best_matched_ts = matched_ts
                    best_skew_ms = skew_ms
                    best_bundle_ts = bundle_ts

            if best_matched_idx is None or best_matched_ts is None:
                return None

            aligned_frames: dict[str, Frame] = {}
            for src in target_sources:
                buf = self._buffers[src]
                idx = best_matched_idx[src]
                chosen_frame = buf[idx][1]
                for _ in range(idx + 1):
                    buf.popleft()
                aligned_frames[src] = chosen_frame

            bundle = SyncedFrameBundle(
                frames=aligned_frames,
                timestamp=best_bundle_ts,
                skew_ms=best_skew_ms,
                frame_id=self._bundle_id,
                dropped_sources=tuple(dropped_sources_list),
            )
            self._bundle_id += 1
            return bundle

    def clear_source(self, source: str) -> None:
        """Discard buffered frames for a single source."""
        with self._lock:
            self._buffers.pop(source, None)

    def remove_source(self, source: str) -> None:
        """Remove buffered state for ``source``."""
        self.clear_source(source)

    def clear(self) -> None:
        with self._lock:
            self._buffers.clear()


def synchronize_frames(
    frames: Mapping[str, Frame],
    *,
    tolerance_ms: float = 50.0,
    clock_offsets: Mapping[str, float] | None = None,
) -> SyncedFrameBundle | None:
    """Statelessly check and align a mapping of frames within ``tolerance_ms``."""
    tol_ms = _validate_non_subnormal_float(tolerance_ms, "tolerance_ms", min_value=0.0)
    offsets: dict[str, float] = {}
    for k, v in (clock_offsets or {}).items():
        key = str(k)
        offsets[key] = _validate_non_subnormal_float(v, f"clock_offsets[{key!r}]")

    if not frames:
        return None

    adjusted: dict[str, float] = {}
    for name, frame in frames.items():
        if not _is_valid_timestamp(frame.timestamp):
            return None
        ts = float(frame.timestamp) + offsets.get(name, 0.0)
        if not math.isfinite(ts):
            return None
        adjusted[name] = ts

    ts_values = list(adjusted.values())
    skew_sec = max(ts_values) - min(ts_values)
    skew_ms = skew_sec * 1000.0
    bundle_ts = sum(ts_values) / len(ts_values)
    if (
        not math.isfinite(skew_sec)
        or not math.isfinite(skew_ms)
        or not math.isfinite(bundle_ts)
        or skew_ms > tol_ms
    ):
        return None
    return SyncedFrameBundle(
        frames=dict(frames),
        timestamp=bundle_ts,
        skew_ms=skew_ms,
    )


class MultiCamera(BaseInput):
    """Multi-webcam/source input with runtime hot-swapping and timestamp synchronization."""

    def __init__(
        self,
        cameras: Sequence[int | str | BaseInput] | Mapping[str, int | str | BaseInput] | None = None,
        *,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        enforce_resolution: bool = False,
        enforce_fps: bool = False,
        reconnect: ReconnectPolicy | bool | None = None,
        sync_tolerance_ms: float | None = 50.0,
        sync_strategy: str = "nearest",
        clock_offsets: Mapping[str, float] | None = None,
        auto_hot_swap: bool = False,
        fallback_ids: Sequence[int | str] = (),
        device_scanner: Callable[[], Sequence[int]] | None = None,
        camera_factory: Callable[..., BaseInput] | None = None,
        on_swap: Callable[[str, Any, Any], None] | None = None,
    ) -> None:
        super().__init__()
        self.width = _validate_int(width, "width", min_value=1)
        self.height = _validate_int(height, "height", min_value=1)
        self.fps = _validate_positive_fps(fps, "fps")
        self.enforce_resolution = bool(enforce_resolution)
        self.enforce_fps = bool(enforce_fps)
        self.reconnect = reconnect
        self.auto_hot_swap = bool(auto_hot_swap)
        self.fallback_ids = list(fallback_ids)
        self._device_scanner = device_scanner if device_scanner is not None else scan_cameras
        self._camera_factory = camera_factory
        self._on_swap = on_swap
        self._swap_lock = threading.RLock()
        self._lock = threading.RLock()
        self._started = False
        self._display_active = False
        self._lifecycle_gen = 0
        self._frame_count = 0
        self.swap_history: list[tuple[str, Any, Any]] = []

        self.synchronizer: TimestampSynchronizer | None = (
            TimestampSynchronizer(
                tolerance_ms=sync_tolerance_ms,
                strategy=sync_strategy,
                clock_offsets=clock_offsets,
            )
            if sync_tolerance_ms is not None
            else None
        )

        self.sources: dict[str, BaseInput] = {}
        if cameras is None:
            specs: dict[str, int | str | BaseInput] = {"cam_0": 0}
        elif isinstance(cameras, Mapping):
            specs = dict(cameras)
        else:
            specs = {f"cam_{idx}": cam for idx, cam in enumerate(cameras)}

        for name, spec in specs.items():
            self.sources[str(name)] = self._coerce_source(spec)

    def _coerce_source(self, spec: int | str | BaseInput) -> BaseInput:
        if isinstance(spec, BaseInput):
            return spec
        if self._camera_factory is not None:
            return self._camera_factory(
                camera_id=spec,
                width=self.width,
                height=self.height,
                fps=self.fps,
                enforce_resolution=self.enforce_resolution,
                enforce_fps=self.enforce_fps,
                reconnect=self.reconnect,
            )
        return Camera(
            camera_id=spec,
            width=self.width,
            height=self.height,
            fps=self.fps,
            enforce_resolution=self.enforce_resolution,
            enforce_fps=self.enforce_fps,
            reconnect=self.reconnect,
        )

    @property
    def active_camera_ids(self) -> set[Any]:
        """Return currently configured camera identifiers across managed sources."""
        with self._lock:
            return {
                getattr(src, "camera_id", None)
                for src in self.sources.values()
                if getattr(src, "camera_id", None) is not None
            }

    def start(self) -> MultiCamera:
        """Start all managed sources, rolling back already-started sources on failure."""
        with self._swap_lock:
            with self._lock:
                self._closed = False
                self._started = False
                self._frame_count = 0
                self._lifecycle_gen += 1
                if self.synchronizer is not None:
                    self.synchronizer.clear()
                items = list(self.sources.items())
                gen = self._lifecycle_gen

            started_sources: list[BaseInput] = []
            try:
                for _, source in items:
                    source.start()
                    started_sources.append(source)
            except Exception:
                for source in started_sources:
                    try:
                        source.close()
                    except Exception:
                        pass
                raise

            with self._lock:
                if self._closed or self._lifecycle_gen != gen:
                    for source in started_sources:
                        try:
                            source.close()
                        except Exception:
                            pass
                else:
                    self._started = True
            return self

    def stop(self) -> None:
        """Stop and release all managed sources."""
        with self._swap_lock:
            with self._lock:
                self._closed = True
                self._started = False
                self._lifecycle_gen += 1
                sources_to_close = list(self.sources.values())
                should_destroy = self._display_active
                self._display_active = False
                if self.synchronizer is not None:
                    self.synchronizer.clear()

        for source in sources_to_close:
            try:
                source.close()
            except Exception as exc:
                logger.warning(f"Error closing source during MultiCamera.stop: {exc}")

        if should_destroy:
            cv2.destroyAllWindows()

    def add_source(self, name: str, spec: int | str | BaseInput) -> BaseInput:
        """Add a new camera or input source dynamically."""
        with self._swap_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("MultiCamera is closed.")
                if name in self.sources:
                    raise ValueError(f"Source '{name}' already exists.")
                should_start = self._started and not self._closed
                gen = self._lifecycle_gen

            is_borrowed = isinstance(spec, BaseInput)
            source = self._coerce_source(spec)
            if should_start:
                try:
                    source.start()
                except Exception:
                    if not is_borrowed:
                        try:
                            source.close()
                        except Exception:
                            pass
                    raise

            with self._lock:
                if self._closed or self._lifecycle_gen != gen:
                    if not is_borrowed or should_start:
                        try:
                            source.close()
                        except Exception:
                            pass
                    raise RuntimeError("MultiCamera state changed during add_source.")
                if name in self.sources:
                    if not is_borrowed or should_start:
                        try:
                            source.close()
                        except Exception:
                            pass
                    raise ValueError(f"Source '{name}' already exists.")
                self.sources[name] = source
                return source

    def remove_source(self, name: str) -> None:
        """Remove and close a managed source."""
        with self._swap_lock:
            with self._lock:
                source = self.sources.pop(name, None)
                if self.synchronizer is not None:
                    self.synchronizer.remove_source(name)
        if source is not None:
            source.close()

    def _swap_camera_commit(
        self,
        name: str,
        new_spec: int | str | BaseInput,
    ) -> tuple[BaseInput, BaseInput, Any, Any]:
        with self._swap_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("MultiCamera is closed.")
                if name not in self.sources:
                    raise KeyError(f"Unknown camera slot '{name}'.")
                old_source = self.sources[name]
                old_id = getattr(old_source, "camera_id", old_source)
                should_start = self._started and not self._closed
                gen = self._lifecycle_gen

            is_borrowed = isinstance(new_spec, BaseInput)
            new_source = self._coerce_source(new_spec)
            if should_start:
                try:
                    new_source.start()
                except Exception:
                    if not is_borrowed:
                        try:
                            new_source.close()
                        except Exception:
                            pass
                    raise

            with self._lock:
                if (
                    self._closed
                    or self._lifecycle_gen != gen
                    or name not in self.sources
                    or self.sources[name] is not old_source
                ):
                    if not is_borrowed or should_start:
                        try:
                            new_source.close()
                        except Exception:
                            pass
                    if self._closed:
                        raise RuntimeError("MultiCamera was closed during swap.")
                    raise KeyError(f"Camera slot '{name}' changed during swap.")

                self.sources[name] = new_source
                new_id = getattr(new_source, "camera_id", new_source)
                self.swap_history.append((name, old_id, new_id))
                if self.synchronizer is not None:
                    self.synchronizer.remove_source(name)

            return new_source, old_source, old_id, new_id

    def _finalize_swap(
        self,
        name: str,
        old_source: BaseInput,
        old_id: Any,
        new_id: Any,
    ) -> None:
        try:
            old_source.close()
        except Exception as exc:
            logger.warning(f"Error closing swapped-out source '{name}': {exc}")

        if self._on_swap is not None:
            self._on_swap(name, old_id, new_id)
        logger.info(f"Hot-swapped slot '{name}': {old_id!r} -> {new_id!r}")

    def swap_camera(self, name: str, new_spec: int | str | BaseInput) -> BaseInput:
        """Hot-swap the source registered at ``name`` without stopping other cameras."""
        new_source, old_source, old_id, new_id = self._swap_camera_commit(name, new_spec)
        self._finalize_swap(name, old_source, old_id, new_id)
        return new_source

    def _try_auto_hot_swap(
        self,
        name: str,
        *,
        failed_source: BaseInput | None = None,
    ) -> BaseInput | None:
        swapped: tuple[BaseInput, BaseInput, Any, Any] | None = None
        with self._swap_lock:
            with self._lock:
                if self._closed or not self._started:
                    return None
                current = self.sources.get(name)
                if current is None:
                    return None
                if failed_source is not None and current is not failed_source:
                    return current
                active = self.active_camera_ids

            candidates: list[Any] = list(self.fallback_ids)
            try:
                scanned = list(self._device_scanner())
            except Exception as exc:
                logger.warning(f"Device scan failed during hot-swap for '{name}': {exc}")
                scanned = []
            for dev in scanned:
                if dev not in candidates:
                    candidates.append(dev)

            for candidate in candidates:
                if candidate in active:
                    continue
                try:
                    swapped = self._swap_camera_commit(name, candidate)
                    break
                except Exception as exc:
                    logger.warning(
                        f"Hot-swap candidate {candidate!r} failed for '{name}': {exc}"
                    )

        if swapped is None:
            return None
        new_source, old_source, old_id, new_id = swapped
        self._finalize_swap(name, old_source, old_id, new_id)
        return new_source

    def read_frames(self) -> dict[str, Frame]:
        """Read one frame from each active source, auto-hot-swapping on drop if enabled."""
        with self._lock:
            if self._closed or not self._started:
                return {}
            items = list(self.sources.items())
            gen = self._lifecycle_gen

        results: dict[str, Frame] = {}
        for name, source in items:
            with self._lock:
                if self._closed or not self._started or self._lifecycle_gen != gen:
                    return {}
                if self.sources.get(name) is not source:
                    continue

            active_source = source
            frame: Frame | None = None
            try:
                frame = source.read_frame()
            except Exception as exc:
                logger.warning(f"Source '{name}' raised during read_frame: {exc}")
                frame = None

            if frame is None and self.auto_hot_swap:
                with self._lock:
                    if self._closed or not self._started or self._lifecycle_gen != gen:
                        return {}
                    if self.sources.get(name) is not source:
                        continue
                replacement = self._try_auto_hot_swap(name, failed_source=source)
                if replacement is not None:
                    active_source = replacement
                    try:
                        frame = replacement.read_frame()
                    except Exception:
                        frame = None

            if frame is not None:
                with self._lock:
                    if self._closed or not self._started or self._lifecycle_gen != gen:
                        return {}
                    if self.sources.get(name) is not active_source:
                        continue
                    results[name] = frame
                    if self.synchronizer is not None:
                        self.synchronizer.push(name, frame)
        return results

    def _build_unsynchronized_bundle(
        self,
        frames: dict[str, Frame],
        source_names: list[str],
    ) -> SyncedFrameBundle | None:
        ts_vals: list[float] = []
        for frame in frames.values():
            if not _is_valid_timestamp(frame.timestamp):
                return None
            ts_vals.append(float(frame.timestamp))
        skew_sec = max(ts_vals) - min(ts_vals)
        skew_ms = skew_sec * 1000.0
        bundle_ts = sum(ts_vals) / len(ts_vals)
        if (
            not math.isfinite(skew_sec)
            or not math.isfinite(skew_ms)
            or not math.isfinite(bundle_ts)
        ):
            return None
        dropped = tuple(name for name in source_names if name not in frames)
        with self._lock:
            frame_id = self._frame_count
            self._frame_count += 1
        return SyncedFrameBundle(
            frames=frames,
            timestamp=bundle_ts,
            skew_ms=skew_ms,
            frame_id=frame_id,
            dropped_sources=dropped,
        )

    def read_synced(self) -> SyncedFrameBundle | None:
        """Read from all sources and return a timestamp-synchronized bundle if aligned."""
        frames = self.read_frames()
        if not frames:
            return None
        with self._lock:
            if self._closed or not self._started:
                return None
            source_names = list(self.sources.keys())
        if self.synchronizer is None:
            return self._build_unsynchronized_bundle(frames, source_names)
        bundle = self.synchronizer.sync(source_names)
        if bundle is not None:
            with self._lock:
                self._frame_count += 1
        return bundle

    def read_frame(self) -> Frame | None:
        """Read all sources and return a combined horizontal composite :class:`Frame`."""
        frames = self.read_frames()
        if not frames:
            return None
        ordered: list[np.ndarray] = []
        for k in sorted(frames.keys()):
            img = frames[k].image
            if (
                img is not None
                and isinstance(img, np.ndarray)
                and img.ndim >= 2
                and img.size > 0
                and img.shape[0] > 0
                and img.shape[1] > 0
            ):
                ordered.append(img)
        if not ordered:
            return None
        if len(ordered) == 1:
            composite = ordered[0]
        else:
            normalized = [_normalize_bgr_for_composite(img) for img in ordered]
            target_h = normalized[0].shape[0]
            resized = [
                img
                if img.shape[0] == target_h
                else cv2.resize(
                    img,
                    (max(1, int(round(img.shape[1] * (target_h / img.shape[0])))), target_h),
                )
                for img in normalized
            ]
            composite = np.hstack(resized)
        with self._lock:
            if self._closed or not self._started:
                return None
            frame_id = self._frame_count
            self._frame_count += 1
        return Frame(
            image=composite,
            frame_id=frame_id,
            fps=self.fps,
            source="multi_camera",
        )

    def run(
        self,
        process_fn: Callable[[Any], Any] | None = None,
        *,
        synced: bool = False,
        display: bool = False,
        max_frames: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Continuously read multi-camera frames and pass them to ``process_fn``."""
        _ = kwargs
        validated_max_frames = _validate_max_frames(max_frames)
        self.start()
        iterations = 0
        unsynced_streak = 0
        max_unsynced = (
            self.synchronizer.max_buffer_per_source
            if self.synchronizer is not None
            else 1
        )
        try:
            if display:
                cv2.namedWindow("MultiCamera Feed", cv2.WINDOW_NORMAL)
                with self._lock:
                    self._display_active = True
            while validated_max_frames is None or iterations < validated_max_frames:
                if synced:
                    frames = self.read_frames()
                    if not frames:
                        break
                    with self._lock:
                        source_names = list(self.sources.keys())
                    if self.synchronizer is not None:
                        payload: Any = self.synchronizer.sync(source_names)
                        if payload is not None:
                            with self._lock:
                                self._frame_count += 1
                    else:
                        payload = self._build_unsynchronized_bundle(frames, source_names)

                    if payload is None:
                        unsynced_streak += 1
                        if display and (cv2.waitKey(1) & 0xFF) == ord("q"):
                            break
                        if unsynced_streak >= max_unsynced:
                            break
                        continue
                    unsynced_streak = 0
                else:
                    payload = self.read_frames()
                    if not payload:
                        break
                    with self._lock:
                        self._frame_count += 1
                iterations += 1

                if process_fn is not None:
                    output = process_fn(payload)
                else:
                    output = payload

                if not display:
                    continue
                display_img = output.image if isinstance(output, Frame) else output
                if (
                    isinstance(display_img, np.ndarray)
                    and display_img.ndim >= 2
                    and display_img.size > 0
                ):
                    cv2.imshow("MultiCamera Feed", display_img)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
        finally:
            self.stop()


__all__ = [
    "SyncedFrameBundle",
    "TimestampSynchronizer",
    "synchronize_frames",
    "MultiCamera",
    "scan_cameras",
]
