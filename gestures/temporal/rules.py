"""Small, explainable temporal rules for common dynamic hand gestures."""

from __future__ import annotations

from collections.abc import Sequence

from gestures.temporal.buffer import FeatureFrame
from gestures.temporal.trajectory import sequence_positions


def _wrist_positions(sequence: Sequence[FeatureFrame]) -> list[tuple[float, float, float]]:
    return [pos for _, pos in sequence_positions(sequence, position_key="wrist", require_timestamp=False)]


def swipe_left(sequence: Sequence[FeatureFrame], *, min_distance: float = 0.15) -> bool:
    """Detect a leftward wrist displacement across the supplied sequence."""
    positions = _wrist_positions(sequence)
    return len(positions) >= 2 and positions[-1][0] - positions[0][0] <= -min_distance


def swipe_right(sequence: Sequence[FeatureFrame], *, min_distance: float = 0.15) -> bool:
    """Detect a rightward wrist displacement across the supplied sequence."""
    positions = _wrist_positions(sequence)
    return len(positions) >= 2 and positions[-1][0] - positions[0][0] >= min_distance


def wave(
    sequence: Sequence[FeatureFrame],
    *,
    min_span: float = 0.12,
    min_reversals: int = 2,
    movement_epsilon: float = 0.01,
) -> bool:
    """Detect side-to-side wrist motion with at least two direction reversals."""
    positions = _wrist_positions(sequence)
    if len(positions) < 4:
        return False
    xs = [position[0] for position in positions]
    if max(xs) - min(xs) < min_span:
        return False

    direction = 0
    reversals = 0
    for previous, current in zip(xs, xs[1:]):
        delta = current - previous
        next_direction = 1 if delta > movement_epsilon else -1 if delta < -movement_epsilon else 0
        if next_direction and direction and next_direction != direction:
            reversals += 1
        if next_direction:
            direction = next_direction
    return reversals >= min_reversals


__all__ = ["swipe_left", "swipe_right", "wave"]
