"""Profiled, bounded, and opt-in parallel execution engine for vision pipelines."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import threading
import time
from types import MappingProxyType
from typing import Any

import numpy as np

from gestures.core.geometry import bbox_to_roi, is_finite_number
from gestures.core.result import VisionResult
from gestures.core.types import BBox
from gestures.pipeline.pipeline import VisionPipeline


@dataclass(frozen=True, slots=True)
class LatencySummary:
    """Throughput and p50/p95/p99 latency report for one profiled stage."""

    stage: str
    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    throughput_fps: float


class StageProfiler:
    """Thread-safe bounded per-stage timer and percentile reporter."""

    def __init__(self, *, window_size: int = 512) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        self.window_size = window_size
        self._samples: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self.skipped_frames = 0

    def record(self, stage: str, duration_seconds: float) -> None:
        if not is_finite_number(duration_seconds) or duration_seconds < 0.0:
            return
        with self._lock:
            buf = self._samples.setdefault(stage, deque(maxlen=self.window_size))
            buf.append(float(duration_seconds) * 1000.0)

    def stages(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._samples.keys()))

    def summary(self, stage: str = "total") -> LatencySummary:
        with self._lock:
            vals = list(self._samples.get(stage, ()))
        if not vals:
            return LatencySummary(stage, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
        arr = np.asarray(vals, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        p99 = float(np.percentile(arr, 99))
        fps = (1000.0 / mean_ms) if mean_ms > 1e-6 else 0.0
        return LatencySummary(stage, len(vals), mean_ms, p50, p95, p99, fps)


class FramePool:
    """Bounded reusable NumPy buffer pool to limit repeated frame allocations."""

    def __init__(self, *, max_buffers_per_shape: int = 8) -> None:
        self.max_buffers_per_shape = max(1, int(max_buffers_per_shape))
        self._pool: dict[tuple[tuple[int, ...], str], deque[np.ndarray]] = {}
        self._lock = threading.Lock()
        self.allocations = 0
        self.reuses = 0

    def acquire(self, shape: tuple[int, ...], dtype: Any = np.uint8) -> np.ndarray:
        key = (tuple(int(d) for d in shape), str(np.dtype(dtype)))
        with self._lock:
            q = self._pool.get(key)
            if q:
                self.reuses += 1
                arr = q.popleft()
                arr.setflags(write=True)
                return arr
            self.allocations += 1
        return np.empty(key[0], dtype=np.dtype(dtype))

    def release(self, buffer: np.ndarray) -> None:
        if not isinstance(buffer, np.ndarray):
            return
        key = (tuple(int(d) for d in buffer.shape), str(buffer.dtype))
        with self._lock:
            q = self._pool.setdefault(key, deque(maxlen=self.max_buffers_per_shape))
            if len(q) < self.max_buffers_per_shape:
                q.append(buffer)


def zero_copy_readonly_view(image: np.ndarray) -> np.ndarray:
    """Return a non-owning read-only view safe for concurrent read-only model execution."""
    view = image.view()
    view.setflags(write=False)
    return view


def crop_frame_roi(
    image: np.ndarray,
    bbox: BBox,
    *,
    padding: float = 0.15,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Slice a zero-copy ROI view from ``image`` clamped to normalized ``bbox``."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox_to_roi(bbox, w, h, padding=padding)
    return image[y1:y2, x1:x2], (x1, y1, x2, y2)


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    """Resource limits & scheduling policy for :class:`ExecutionEngine`."""

    parallel: bool = False
    max_workers: int = 2
    max_in_flight: int = 8
    target_frame_ms: float | None = None
    adaptive_skip: bool = False
    enable_profiling: bool = True

    def __post_init__(self) -> None:
        if self.max_workers < 1 or self.max_in_flight < 1:
            raise ValueError("max_workers and max_in_flight must be >= 1.")


@dataclass(frozen=True, slots=True)
class ExecutionOutput:
    """Result bundle produced by :meth:`ExecutionEngine.run_frame`."""

    results: Mapping[str, VisionResult]
    timings_ms: Mapping[str, float] = field(default_factory=dict)
    skipped: bool = False


class ExecutionEngine:
    """Profiled sequential/opt-in-parallel execution wrapper around :class:`VisionPipeline`."""

    def __init__(
        self,
        pipeline: VisionPipeline,
        *,
        config: ExecutionConfig | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.config = config or ExecutionConfig()
        self.profiler = StageProfiler()
        self.frame_pool = FramePool()
        self._semaphore = threading.BoundedSemaphore(self.config.max_in_flight)
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=self.config.max_workers, thread_name_prefix="gestures-exec")
            if self.config.parallel
            else None
        )
        self._closed = False
        self._last_total_ms = 0.0
        self._state_lock = threading.Lock()

    def _run_one_model(self, model: Any, image: np.ndarray) -> VisionResult:
        fn = getattr(model, "process", None) or getattr(model, "infer", None)
        if not callable(fn):
            raise TypeError(f"Model {model!r} must implement process() or infer().")
        return fn(image)

    def run_frame(self, image: np.ndarray) -> ExecutionOutput:
        """Execute preprocessing and pipeline models with stage profiling & safe ownership."""
        with self._state_lock:
            if self._closed:
                raise RuntimeError("ExecutionEngine is closed.")
            if (
                self.config.adaptive_skip
                and self.config.target_frame_ms is not None
                and self._last_total_ms > self.config.target_frame_ms
            ):
                self.profiler.skipped_frames += 1
                self._last_total_ms = 0.0
                return ExecutionOutput(results=MappingProxyType({}), timings_ms=MappingProxyType({}), skipped=True)

        if not self._semaphore.acquire(blocking=False):
            raise RuntimeError("ExecutionEngine max_in_flight limit exceeded.")

        t_all = time.perf_counter()
        timings: dict[str, float] = {}
        try:
            t_pre = time.perf_counter()
            prepared = self.pipeline._prepare_image(image)
            dt_pre = time.perf_counter() - t_pre
            timings["preprocess"] = dt_pre * 1000.0
            if self.config.enable_profiling:
                self.profiler.record("preprocess", dt_pre)

            shared_view = zero_copy_readonly_view(prepared)
            t_inf = time.perf_counter()
            results: dict[str, VisionResult] = {}

            if self.config.parallel and self._executor is not None and len(self.pipeline.models) > 1:
                def _run_timed(m: Any, view: np.ndarray) -> tuple[VisionResult, float]:
                    t0 = time.perf_counter()
                    res = self._run_one_model(m, view)
                    return res, time.perf_counter() - t0

                futures = {
                    name: self._executor.submit(_run_timed, model, shared_view)
                    for name, model in self.pipeline.models.items()
                }
                try:
                    for name, fut in futures.items():
                        res, dt_m = fut.result()
                        results[name] = res
                        timings[f"model.{name}"] = dt_m * 1000.0
                        if self.config.enable_profiling:
                            self.profiler.record(f"model.{name}", dt_m)
                except Exception:
                    for fut in futures.values():
                        fut.cancel()
                    for fut in futures.values():
                        if not fut.cancelled():
                            try:
                                fut.result()
                            except Exception:
                                pass
                    raise
            else:
                for name, model in self.pipeline.models.items():
                    t_m = time.perf_counter()
                    results[name] = self._run_one_model(model, shared_view)
                    dt_m = time.perf_counter() - t_m
                    timings[f"model.{name}"] = dt_m * 1000.0
                    if self.config.enable_profiling:
                        self.profiler.record(f"model.{name}", dt_m)

            dt_inf = time.perf_counter() - t_inf
            timings["inference"] = dt_inf * 1000.0
            if self.config.enable_profiling:
                self.profiler.record("inference", dt_inf)

            dt_all = time.perf_counter() - t_all
            timings["total"] = dt_all * 1000.0
            with self._state_lock:
                self._last_total_ms = timings["total"]
            if self.config.enable_profiling:
                self.profiler.record("total", dt_all)

            return ExecutionOutput(
                results=MappingProxyType(results),
                timings_ms=MappingProxyType(timings),
                skipped=False,
            )
        finally:
            self._semaphore.release()

    def run_batch(self, images: Sequence[np.ndarray]) -> list[ExecutionOutput]:
        """Process a batch of images while preserving exact input ordering."""
        return [self.run_frame(img) for img in images]

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=True)

    def __enter__(self) -> ExecutionEngine:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Cannot enter a closed ExecutionEngine.")
        return self

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None:
        self.close()


__all__ = [
    "ExecutionConfig",
    "ExecutionEngine",
    "ExecutionOutput",
    "FramePool",
    "LatencySummary",
    "StageProfiler",
    "crop_frame_roi",
    "zero_copy_readonly_view",
]
