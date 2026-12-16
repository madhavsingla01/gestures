"""Tests for Phase 16 — High-Performance Execution Engine, Profiling, Buffer Pool & Parallel Mode."""

from __future__ import annotations

import numpy as np
import pytest

from gestures.core.result import VisionResult
from gestures.core.types import BBox
from gestures.pipeline import (
    ExecutionConfig,
    ExecutionEngine,
    FramePool,
    VisionPipeline,
    crop_frame_roi,
    zero_copy_readonly_view,
)


class _DummyModel:
    def __init__(self, tag: float) -> None:
        self.tag = tag

    def process(self, image: np.ndarray) -> VisionResult:
        # Must work on read-only views safely without mutating shared array
        assert image.flags.writeable is False
        mean_val = float(np.mean(image)) + self.tag
        return VisionResult(detected=True, confidence=[mean_val])


def test_sequential_vs_parallel_parity_and_profiling():
    img = np.full((32, 32, 3), 10, dtype=np.uint8)
    pipe_seq = VisionPipeline(models={"a": _DummyModel(1.0), "b": _DummyModel(2.0)})
    pipe_par = VisionPipeline(models={"a": _DummyModel(1.0), "b": _DummyModel(2.0)})

    with (
        ExecutionEngine(pipe_seq, config=ExecutionConfig(parallel=False)) as eng_seq,
        ExecutionEngine(pipe_par, config=ExecutionConfig(parallel=True, max_workers=2)) as eng_par,
    ):
        batch_imgs = [img, img + 5, img + 10]
        seq_out = eng_seq.run_batch(batch_imgs)
        par_out = eng_par.run_batch(batch_imgs)

        for so, po in zip(seq_out, par_out):
            assert so.results["a"].confidence == po.results["a"].confidence
            assert so.results["b"].confidence == po.results["b"].confidence

        summary = eng_par.profiler.summary("total")
        assert summary.count == 3
        assert summary.p50_ms >= 0.0 and summary.p95_ms >= summary.p50_ms and summary.p99_ms >= summary.p95_ms
        assert summary.throughput_fps >= 0.0


def test_frame_pool_zero_copy_roi_and_adaptive_skip():
    pool = FramePool(max_buffers_per_shape=2)
    b1 = pool.acquire((20, 20, 3), np.uint8)
    pool.release(b1)
    b2 = pool.acquire((20, 20, 3), np.uint8)
    assert b1 is b2 and pool.reuses == 1

    img = np.arange(100 * 100 * 3, dtype=np.uint8).reshape((100, 100, 3))
    ro = zero_copy_readonly_view(img)
    with pytest.raises(ValueError):
        ro[0, 0, 0] = 1

    roi, coords = crop_frame_roi(img, BBox(0.2, 0.3, 0.5, 0.6), padding=0.0)
    assert coords == (20, 30, 50, 60)
    assert roi.shape == (30, 30, 3)

    # Adaptive skip triggers when target_frame_ms is exceeded by previous frame
    pipe = VisionPipeline(models={"a": _DummyModel(0.0)})
    with ExecutionEngine(pipe, config=ExecutionConfig(adaptive_skip=True, target_frame_ms=0.0001)) as eng:
        out1 = eng.run_frame(img)
        out2 = eng.run_frame(img)
        assert out1.skipped is False
        assert out2.skipped is True
        assert eng.profiler.skipped_frames == 1
