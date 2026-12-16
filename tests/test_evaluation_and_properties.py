"""Tests for Phase 21 — Property Invariants, Evaluation Suites, Robustness & Long-Run Soak."""

from __future__ import annotations

import itertools
import random

import numpy as np
import pytest

from gestures.core.advanced_tracker import AdvancedTracker, linear_sum_assignment_min_cost
from gestures.core.geometry import (
    bbox_iou,
    normalized_to_pixel,
    pixel_to_normalized,
    quaternion_from_axis_angle,
    rotate_vector_quaternion,
    vector_magnitude,
)
from gestures.core.orchestrator import GestureOrchestrator, GesturePolicy
from gestures.core.result import VisionResult
from gestures.core.types import BBox, Landmark
from gestures.evaluation import (
    apply_synthetic_perturbation,
    evaluate_recognition_report,
    evaluate_temporal_boundaries,
    evaluate_tracking_continuity_report,
)
from gestures.pipeline import ExecutionEngine, VisionPipeline


def test_geometry_and_hungarian_property_invariants():
    rng = random.Random(1234)
    for _ in range(150):
        lm = Landmark(rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), rng.uniform(-1.0, 1.0))
        px = normalized_to_pixel(lm, 640, 480)
        back = pixel_to_normalized(px, 640, 480)
        assert back.x == pytest.approx(lm.x, abs=1e-9)
        assert back.y == pytest.approx(lm.y, abs=1e-9)
        assert back.z == pytest.approx(lm.z, abs=1e-9)

        x1, x2 = sorted([rng.random(), rng.random()])
        y1, y2 = sorted([rng.random(), rng.random()])
        x3, x4 = sorted([rng.random(), rng.random()])
        y3, y4 = sorted([rng.random(), rng.random()])
        b1 = BBox(x1, y1, x2, y2)
        b2 = BBox(x3, y3, x4, y4)
        iou_ab = bbox_iou(b1, b2)
        assert 0.0 <= iou_ab <= 1.0
        assert iou_ab == pytest.approx(bbox_iou(b2, b1))

        axis = (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0))
        q = quaternion_from_axis_angle(axis, rng.uniform(-360.0, 360.0))
        v = (rng.uniform(-5.0, 5.0), rng.uniform(-5.0, 5.0), rng.uniform(-5.0, 5.0))
        rv = rotate_vector_quaternion(v, q)
        assert vector_magnitude(rv) == pytest.approx(vector_magnitude(v), abs=1e-7)

    # Hungarian matches brute-force global optimum on random 4x4 matrices
    for _ in range(30):
        mat = [[rng.uniform(0.0, 10.0) for _ in range(4)] for _ in range(4)]
        hung = linear_sum_assignment_min_cost(mat)
        hung_cost = sum(mat[r][c] for r, c in hung)
        best_bf = min(
            sum(mat[r][perm[r]] for r in range(4))
            for perm in itertools.permutations(range(4))
        )
        assert hung_cost == pytest.approx(best_bf, abs=1e-9)

    # VisionResult JSON round-trip property
    vr = VisionResult(detected=True, landmarks=[[Landmark(0.1, 0.2, 0.3)]], confidence=[0.8], task="hand")
    rt = VisionResult.from_json(vr.to_json())
    assert rt.detected == vr.detected and rt.confidence == vr.confidence


def test_recognition_tracking_temporal_and_robustness_reports():
    rec = evaluate_recognition_report(
        ["A", "A", "B", "B"],
        ["A", "A", "B", "A"],
        dataset_name="synth_v1",
        split_strategy="subject_independent",
    )
    assert rec.metrics.accuracy == pytest.approx(0.75)
    assert rec.class_distribution == {"A": 2, "B": 2}

    trk = evaluate_tracking_continuity_report([1, 1, 1, 1], [5, None, 5, 5])
    assert trk["id_switches"] == 0
    assert trk["fragmentations"] == 1
    assert trk["continuity_ratio"] == pytest.approx(0.75)

    tmp = evaluate_temporal_boundaries(
        [("SWIPE", 1.0), ("WAVE", 2.0)],
        [("SWIPE", 1.05), ("PINCH", 3.0)],
        tolerance_seconds=0.2,
    )
    assert tmp.matched == 1 and tmp.missed == 1 and tmp.false_activations == 1
    assert tmp.mean_boundary_error_ms == pytest.approx(50.0)

    base = np.full((40, 40, 3), 120, dtype=np.uint8)
    pert = apply_synthetic_perturbation(
        base, brightness_delta=30, gaussian_noise_std=5.0, occlude_box=BBox(0.0, 0.0, 0.5, 0.5), seed=1
    )
    assert pert.shape == base.shape
    assert pert[0, 0, 0] == 0
    assert pert[35, 35].mean() > 120


def test_long_run_bounded_lifecycle_soak():
    class _FastModel:
        def process(self, image):
            return VisionResult(detected=True, confidence=[0.9])

    pipe = VisionPipeline(models={"m": _FastModel()}, buffer_size=10)
    tracker = AdvancedTracker(max_lost_seconds=0.2, min_hits=1)
    orch = GestureOrchestrator(default_policy=GesturePolicy(debounce_seconds=0.0, cooldown_seconds=0.0))
    frame = np.zeros((16, 16, 3), dtype=np.uint8)

    with ExecutionEngine(pipe) as eng:
        for i in range(400):
            ts = i * 0.03
            eng.run_frame(frame)
            tracker.update_tracks([(0.5, 0.5, 0.0)], timestamp=ts)
            orch.step(track_id=1, scores={"OK": 0.9 if (i % 10 < 5) else 0.1}, timestamp=ts)

        assert eng.profiler.summary("total").count == 400
        assert len(pipe.buffer) <= 10
        assert tracker.diagnostics.active_count == 1
