"""Tests for Phase 08 — Temporal Windows, Trajectory Stats, DTW, Segmentation & Repetitions."""

from __future__ import annotations

import pytest

from gestures.gesture.classifier import ClassificationResult
from gestures.gesture.feature_extractor import Features
from gestures.temporal import (
    DTWTemplate,
    DTWTemporalClassifier,
    FeatureFrame,
    GestureSegmenter,
    RepetitionCounter,
    SegmentState,
    TemporalBuffer,
    TemporalGestureEngine,
    dtw_distance,
    extract_trajectory_stats,
    resample_trajectory,
    resolve_overlapping_candidates,
)


def _seq_from_points(points, *, dt: float = 0.05):
    return [
        FeatureFrame(Features(positions={"wrist": pt}), timestamp=i * dt)
        for i, pt in enumerate(points)
    ]


def test_sliding_time_window_buffer():
    buf = TemporalBuffer(max_size=20, window_seconds=0.5)
    for t in [0.0, 0.2, 0.4, 0.7]:
        buf.push(Features(positions={"wrist": (t, 0.5, 0.0)}), timestamp=t)
    # Cutoff = 0.7 - 0.5 = 0.2 -> 0.0 pruned
    assert [f.timestamp for f in buf.last()] == pytest.approx([0.2, 0.4, 0.7])
    assert [f.timestamp for f in buf.window(0.35)] == pytest.approx([0.4, 0.7])


def test_trajectory_stats_and_resampling():
    pts = [(0.1 * i, 0.5, 0.0) for i in range(6)]
    seq = _seq_from_points(pts, dt=0.1)
    stats = extract_trajectory_stats(seq)
    assert stats.point_count == 6
    assert stats.duration == pytest.approx(0.5)
    assert stats.path_length == pytest.approx(0.5)
    assert stats.directness == pytest.approx(1.0)
    assert stats.mean_speed == pytest.approx(1.0)

    resampled = resample_trajectory(pts, num_samples=11)
    assert len(resampled) == 11
    assert resampled[0] == pytest.approx((0.0, 0.5, 0.0))
    assert resampled[-1] == pytest.approx((0.5, 0.5, 0.0))


def test_dtw_variable_speed_matching_and_unknown_rejection():
    swipe_r_tpl = DTWTemplate(
        label="SWIPE_RIGHT",
        points=tuple((0.1 + 0.08 * i, 0.5, 0.0) for i in range(8)),
        max_distance=0.15,
    )
    swipe_u_tpl = DTWTemplate(
        label="SWIPE_UP",
        points=tuple((0.5, 0.8 - 0.08 * i, 0.0) for i in range(8)),
        max_distance=0.15,
    )
    clf = DTWTemporalClassifier([swipe_r_tpl, swipe_u_tpl], min_frames=4, resample_count=12)

    # Slower rightward motion with variable spacing still matches SWIPE_RIGHT
    slow_right = _seq_from_points([(0.2 + 0.03 * i, 0.5, 0.0) for i in range(20)], dt=0.05)
    res = clf.classify_sequence(slow_right)
    assert res.label == "SWIPE_RIGHT"
    assert res.confidence > 0.5
    assert "observation_interval" in res.metadata

    # Unrelated jittery back-and-forth motion is rejected as UNKNOWN
    noise = _seq_from_points([(0.5, 0.5, 0.0), (0.0, 0.0, 0.0), (0.5, 0.9, 0.0), (0.1, 0.2, 0.0)], dt=0.05)
    assert clf.classify_sequence(noise).label == "UNKNOWN"
    assert dtw_distance([], [(0.0, 0.0)]) == float("inf")

    engine = TemporalGestureEngine(clf, buffer_size=25)
    for f in slow_right[:4]:
        out = engine.update(1, f.features, timestamp=f.timestamp)
    assert out.label == "SWIPE_RIGHT"


def test_segmentation_repetition_counting_and_overlap_policies():
    seg = GestureSegmenter(start_speed=0.2, stop_speed=0.05, min_duration=0.15, cancel_timeout=2.0)
    assert seg.update((0.0, 0.0, 0.0), 0.0).state == SegmentState.IDLE
    assert seg.update((0.05, 0.0, 0.0), 0.1).state == SegmentState.ACTIVE
    assert seg.update((0.10, 0.0, 0.0), 0.2).state == SegmentState.ACTIVE
    done = seg.update((0.101, 0.0, 0.0), 0.35)
    assert done.state == SegmentState.COMPLETED
    assert done.path_distance > 0.1

    counter = RepetitionCounter(high_threshold=0.7, low_threshold=0.3, min_interval_seconds=0.1)
    for t, val in [(0.0, 0.2), (0.1, 0.8), (0.2, 0.2), (0.25, 0.9), (0.26, 0.1), (0.5, 0.85), (0.7, 0.15)]:
        counter.update(val, t)
    # Cycle 1 at t=0.2 counted, cycle 2 at t=0.26 debounced (<0.1s), cycle 3 at t=0.7 counted -> total 2
    assert counter.count == 2

    cands = [
        ClassificationResult("WAVE", 0.65),
        ClassificationResult("SWIPE_RIGHT", 0.90),
    ]
    assert resolve_overlapping_candidates(cands, policy="highest_confidence")[0].label == "SWIPE_RIGHT"
    assert resolve_overlapping_candidates(cands, policy="priority", priority={"WAVE": 1, "SWIPE_RIGHT": 5})[0].label == "WAVE"
    assert len(resolve_overlapping_candidates(cands, policy="allow_all")) == 2
