"""Gesture segmentation, repetition counting, and overlapping candidate resolution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import math

from gestures.core.geometry import Vec3, is_finite_number
from gestures.gesture.classifier import ClassificationResult


class SegmentState(Enum):
    """Lifecycle boundaries detected for a dynamic gesture segment."""

    IDLE = "idle"
    ACTIVE = "active"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class GestureSegment:
    """Segmentation update returned by :class:`GestureSegmenter`."""

    state: SegmentState
    start_timestamp: float | None = None
    end_timestamp: float | None = None
    peak_speed: float = 0.0
    path_distance: float = 0.0


class GestureSegmenter:
    """Segment continuous motion streams into start/active/complete/cancel boundaries."""

    def __init__(
        self,
        *,
        start_speed: float = 0.25,
        stop_speed: float = 0.08,
        min_duration: float = 0.1,
        cancel_timeout: float = 3.0,
    ) -> None:
        if not (
            is_finite_number(start_speed)
            and is_finite_number(stop_speed)
            and is_finite_number(min_duration)
            and is_finite_number(cancel_timeout)
        ):
            raise ValueError("GestureSegmenter numeric parameters must be finite.")
        if float(start_speed) < 0.0 or float(stop_speed) < 0.0 or float(stop_speed) > float(start_speed):
            raise ValueError("Expected 0 <= stop_speed <= start_speed.")
        if float(min_duration) < 0.0 or float(cancel_timeout) < 0.0:
            raise ValueError("min_duration and cancel_timeout must be non-negative.")
        self.start_speed = float(start_speed)
        self.stop_speed = float(stop_speed)
        self.min_duration = float(min_duration)
        self.cancel_timeout = float(cancel_timeout)

        self._state = SegmentState.IDLE
        self._start_ts: float | None = None
        self._prev_ts: float | None = None
        self._prev_pos: Vec3 | None = None
        self._peak_speed = 0.0
        self._distance = 0.0

    def update(self, position: Vec3, timestamp: float) -> GestureSegment:
        """Advance segment state using a timestamped 3D anchor coordinate."""
        if not is_finite_number(timestamp):
            raise ValueError("timestamp must be finite.")
        ts = float(timestamp)

        if self._prev_pos is None or self._prev_ts is None:
            self._prev_pos = position
            self._prev_ts = ts
            self._state = SegmentState.IDLE
            return GestureSegment(SegmentState.IDLE)

        if ts <= self._prev_ts:
            was_active = self._state == SegmentState.ACTIVE
            start_ts = self._start_ts
            peak = self._peak_speed
            dist_acc = self._distance
            self._prev_pos = position
            self._prev_ts = ts
            self._state = SegmentState.CANCELLED if was_active else SegmentState.IDLE
            self._start_ts = None
            if was_active:
                return GestureSegment(
                    SegmentState.CANCELLED,
                    start_timestamp=start_ts,
                    end_timestamp=ts,
                    peak_speed=peak,
                    path_distance=dist_acc,
                )
            return GestureSegment(SegmentState.IDLE)

        dt = ts - self._prev_ts
        step_dist = math.hypot(
            position[0] - self._prev_pos[0],
            position[1] - self._prev_pos[1],
            position[2] - self._prev_pos[2],
        )
        speed = step_dist / dt
        prev_step_ts = self._prev_ts
        self._prev_pos = position
        self._prev_ts = ts

        if self._state in {SegmentState.IDLE, SegmentState.COMPLETED, SegmentState.CANCELLED}:
            if speed >= self.start_speed:
                self._state = SegmentState.ACTIVE
                self._start_ts = prev_step_ts
                self._peak_speed = speed
                self._distance = step_dist
                return GestureSegment(
                    SegmentState.ACTIVE,
                    start_timestamp=prev_step_ts,
                    peak_speed=speed,
                    path_distance=step_dist,
                )
            self._state = SegmentState.IDLE
            return GestureSegment(SegmentState.IDLE)

        # Currently ACTIVE
        assert self._start_ts is not None
        elapsed = ts - self._start_ts
        self._peak_speed = max(self._peak_speed, speed)
        self._distance += step_dist

        if elapsed > self.cancel_timeout:
            seg = GestureSegment(
                SegmentState.CANCELLED,
                start_timestamp=self._start_ts,
                end_timestamp=ts,
                peak_speed=self._peak_speed,
                path_distance=self._distance,
            )
            self._state = SegmentState.CANCELLED
            return seg

        if speed <= self.stop_speed:
            state = SegmentState.COMPLETED if elapsed >= self.min_duration else SegmentState.CANCELLED
            seg = GestureSegment(
                state,
                start_timestamp=self._start_ts,
                end_timestamp=ts,
                peak_speed=self._peak_speed,
                path_distance=self._distance,
            )
            self._state = state
            return seg

        return GestureSegment(
            SegmentState.ACTIVE,
            start_timestamp=self._start_ts,
            peak_speed=self._peak_speed,
            path_distance=self._distance,
        )

    def reset(self) -> None:
        self._state = SegmentState.IDLE
        self._start_ts = None
        self._prev_ts = None
        self._prev_pos = None
        self._peak_speed = 0.0
        self._distance = 0.0


class RepetitionCounter:
    """Count periodic gesture cycles (e.g., waves, squats) with hysteresis & debounce."""

    def __init__(
        self,
        *,
        high_threshold: float,
        low_threshold: float,
        min_interval_seconds: float = 0.15,
    ) -> None:
        if not (is_finite_number(high_threshold) and is_finite_number(low_threshold) and is_finite_number(min_interval_seconds)):
            raise ValueError("RepetitionCounter numeric parameters must be finite.")
        if float(min_interval_seconds) < 0.0:
            raise ValueError("min_interval_seconds must be non-negative.")
        if high_threshold <= low_threshold:
            raise ValueError("high_threshold must be greater than low_threshold.")
        self.high_threshold = float(high_threshold)
        self.low_threshold = float(low_threshold)
        self.min_interval_seconds = float(min_interval_seconds)
        self.count = 0
        self._phase = "low"
        self._last_count_ts: float | None = None

    def update(self, value: float, timestamp: float) -> int:
        """Process scalar signal ``value`` at ``timestamp`` and return total repetition count."""
        if not (is_finite_number(value) and is_finite_number(timestamp)):
            raise ValueError("value and timestamp must be finite.")
        v = float(value)
        ts = float(timestamp)
        if self._phase == "low" and v >= self.high_threshold:
            self._phase = "high"
        elif self._phase == "high" and v <= self.low_threshold:
            self._phase = "low"
            if self._last_count_ts is None or (ts - self._last_count_ts) >= self.min_interval_seconds:
                self.count += 1
                self._last_count_ts = ts
        return self.count

    def reset(self) -> None:
        self.count = 0
        self._phase = "low"
        self._last_count_ts = None


def resolve_overlapping_candidates(
    candidates: Sequence[ClassificationResult],
    *,
    policy: str = "highest_confidence",
    priority: Mapping[str, int] | None = None,
) -> list[ClassificationResult]:
    """Resolve simultaneous temporal candidates according to a documented policy.

    Supported policies:
    * ``"highest_confidence"`` — return the single non-``UNKNOWN`` winner with highest score.
    * ``"priority"`` — choose lowest priority rank in ``priority`` (lower integer wins), breaking ties by confidence.
    * ``"allow_all"`` — preserve all non-``UNKNOWN`` candidates sorted by descending confidence.
    """
    valid = [c for c in candidates if c.label != "UNKNOWN" and c.confidence > 0.0]
    if not valid:
        return [ClassificationResult(label="UNKNOWN", confidence=0.0)]

    mode = policy.strip().lower()
    if mode == "allow_all":
        return sorted(valid, key=lambda c: c.confidence, reverse=True)
    if mode == "highest_confidence":
        return [max(valid, key=lambda c: c.confidence)]
    if mode == "priority":
        prio = dict(priority or {})
        return [max(valid, key=lambda c: (-prio.get(c.label, 1_000_000), c.confidence))]
    raise ValueError(
        f"Unsupported overlap resolution policy {policy!r}. "
        "Expected 'highest_confidence', 'priority', or 'allow_all'."
    )


__all__ = [
    "GestureSegment",
    "GestureSegmenter",
    "RepetitionCounter",
    "SegmentState",
    "resolve_overlapping_candidates",
]
