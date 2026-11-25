"""Regression tests for per-track temporal gesture recognition."""

import pytest

from gestures.gesture.feature_extractor import FeatureExtractor, Features
from gestures.hand.hand_landmarks import HandLandmarks
from gestures.core.types import Landmark
from gestures.temporal import (
    RuleBasedTemporalClassifier,
    TemporalBuffer,
    TemporalGestureEngine,
    swipe_left,
    swipe_right,
    wave,
)


def _features(x: float) -> Features:
    return Features(positions={"wrist": (x, 0.5, 0.0)})


def _frame(x: float):
    return type("Frame", (), {"features": _features(x)})()


def test_swipe_rules_recognize_direction():
    right = tuple(_frame(x) for x in (0.1, 0.2, 0.3))
    left = tuple(_frame(x) for x in (0.8, 0.6, 0.4))

    assert swipe_right(right)
    assert not swipe_left(right)
    assert swipe_left(left)
    assert not swipe_right(left)


def test_wave_rule_requires_reversals():
    moving_side_to_side = tuple(_frame(x) for x in (0.30, 0.40, 0.50, 0.40, 0.30, 0.40, 0.50))
    assert wave(moving_side_to_side)
    assert not wave(())
    assert not wave(tuple(_frame(x) for x in (0.3, 0.4, 0.3)))


def test_swipe_threshold_is_inclusive_and_empty_sequences_do_not_match():
    assert swipe_left(tuple(_frame(x) for x in (0.5, 0.35)), min_distance=0.15)
    assert swipe_right(tuple(_frame(x) for x in (0.5, 0.65)), min_distance=0.15)
    assert not swipe_left(())
    assert not swipe_right(())


def test_temporal_buffer_count_boundaries():
    buffer = TemporalBuffer(max_size=3)
    buffer.push(_features(0.1), timestamp=1.0)
    buffer.push(_features(0.2), timestamp=2.0)

    assert buffer.last(0) == ()
    assert len(buffer.last(1)) == 1
    assert len(buffer.last(3)) == 2
    with pytest.raises(ValueError, match="non-negative"):
        buffer.last(-1)


def test_feature_velocity_uses_capture_timestamp_interval():
    extractor = FeatureExtractor()
    first = HandLandmarks(Landmark(0.2, 0.5) for _ in range(21))
    second = HandLandmarks(Landmark(0.4, 0.5) for _ in range(21))

    extractor.extract(first, timestamp=1.0)
    features = extractor.extract(second, timestamp=1.5)

    assert features.velocities["wrist_velocity_x"] == pytest.approx(0.4)


def test_temporal_engine_keeps_histories_separate_by_track():
    classifier = RuleBasedTemporalClassifier({"SWIPE_RIGHT": swipe_right}, min_frames=3)
    engine = TemporalGestureEngine(classifier, buffer_size=5)

    for x in (0.1, 0.2, 0.3):
        result = engine.update(1, _features(x))
    for x in (0.8, 0.7, 0.6):
        engine.update(2, _features(x))

    assert result.label == "SWIPE_RIGHT"
    assert len(engine.sequence(1)) == 3
    assert len(engine.sequence(2)) == 3

    engine.cleanup({2})
    assert engine.sequence(1) == ()
    assert len(engine.sequence(2)) == 3
