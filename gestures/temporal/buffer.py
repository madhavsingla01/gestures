"""Per-object rolling feature buffers for dynamic gesture recognition."""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field

from gestures.core.clock import Clock, MonotonicClock, default_clock
from gestures.gesture.feature_extractor import Features


def _is_valid_finite(value: float) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


@dataclass(frozen=True, slots=True)
class FeatureFrame:
    """One timestamped feature snapshot belonging to a tracked object."""

    features: Features
    timestamp: float = field(default_factory=default_clock.now)


class TemporalBuffer:
    """A fixed-size, oldest-to-newest history of :class:`FeatureFrame` values."""

    def __init__(
        self,
        max_size: int = 30,
        *,
        window_seconds: float | None = None,
        clock: Clock | None = None,
    ) -> None:
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 1:
            raise ValueError("max_size must be at least 1.")
        if window_seconds is not None and (not _is_valid_finite(window_seconds) or float(window_seconds) <= 0.0):
            raise ValueError("window_seconds must be finite and positive when provided.")
        self.max_size = max_size
        self.window_seconds = float(window_seconds) if window_seconds is not None else None
        self.clock: Clock = MonotonicClock() if clock is None else clock
        self._frames: deque[FeatureFrame] = deque(maxlen=max_size)
        self._lock = threading.RLock()

    def push(self, features: Features, *, timestamp: float | None = None) -> FeatureFrame:
        """Append a feature snapshot and return its timestamped wrapper."""
        if timestamp is not None and not _is_valid_finite(timestamp):
            raise ValueError("timestamp must be finite when provided.")
        ts = float(self.clock.now()) if timestamp is None else float(timestamp)
        frame = FeatureFrame(features=features, timestamp=ts)
        with self._lock:
            self._frames.append(frame)
            if self.window_seconds is not None:
                cutoff = ts - self.window_seconds
                while len(self._frames) > 1 and self._frames[0].timestamp < cutoff:
                    self._frames.popleft()
        return frame

    def window(self, duration_seconds: float | None = None) -> tuple[FeatureFrame, ...]:
        """Return frames within the trailing ``duration_seconds`` of the newest frame."""
        with self._lock:
            if not self._frames:
                return ()
            if duration_seconds is None:
                dur = self.window_seconds
            else:
                if not _is_valid_finite(duration_seconds):
                    raise ValueError("duration_seconds must be finite and non-negative.")
                dur = float(duration_seconds)
            if dur is None:
                return tuple(self._frames)
            if dur < 0.0:
                raise ValueError("duration_seconds must be non-negative.")
            cutoff = self._frames[-1].timestamp - dur
            return tuple(f for f in self._frames if f.timestamp >= cutoff)

    def last(self, count: int | None = None) -> tuple[FeatureFrame, ...]:
        """Return snapshots from oldest to newest."""
        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
            raise ValueError("count must be a non-negative integer.")
        with self._lock:
            frames = tuple(self._frames)
        if count == 0:
            return ()
        return frames if count is None or count >= len(frames) else frames[-count:]

    def clear(self) -> None:
        """Drop every stored snapshot."""
        with self._lock:
            self._frames.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)


__all__ = ["FeatureFrame", "TemporalBuffer"]
