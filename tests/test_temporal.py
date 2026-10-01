"""Regression tests for per-track temporal gesture recognition."""

from gestures.gesture.feature_extractor import Features
from gestures.temporal import RuleBasedTemporalClassifier, TemporalGestureEngine, swipe_left, swipe_right, wave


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
