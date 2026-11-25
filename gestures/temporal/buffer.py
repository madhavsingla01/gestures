"""Per-object rolling feature buffers for dynamic gesture recognition."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from gestures.gesture.feature_extractor import Features


@dataclass(frozen=True, slots=True)
class FeatureFrame:
    """One timestamped feature snapshot belonging to a tracked object."""

    features: Features
    timestamp: float = field(default_factory=time.monotonic)


class TemporalBuffer:
    """A fixed-size, oldest-to-newest history of :class:`FeatureFrame` values."""

    def __init__(self, max_size: int = 30) -> None:
        if max_size < 1:
            raise ValueError("max_size must be at least 1.")
        self.max_size = max_size
        self._frames: deque[FeatureFrame] = deque(maxlen=max_size)

    def push(self, features: Features, *, timestamp: float | None = None) -> FeatureFrame:
        """Append a feature snapshot and return its timestamped wrapper."""
        frame = FeatureFrame(features=features, timestamp=time.monotonic() if timestamp is None else timestamp)
        self._frames.append(frame)
        return frame

    def last(self, count: int | None = None) -> tuple[FeatureFrame, ...]:
        """Return snapshots from oldest to newest."""
        if count is not None and count < 0:
            raise ValueError("count must be non-negative.")
        frames = tuple(self._frames)
        if count == 0:
            return ()
        return frames if count is None or count >= len(frames) else frames[-count:]

    def clear(self) -> None:
        """Drop every stored snapshot."""
        self._frames.clear()

    def __len__(self) -> int:
        return len(self._frames)
