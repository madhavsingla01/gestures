"""Shared injectable clock protocol and standard implementations."""

from __future__ import annotations

import time
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    """Minimal clock contract returning floating-point seconds."""

    def now(self) -> float:
        """Return the current timestamp in seconds."""
        ...


class MonotonicClock:
    """Clock backed by :func:`time.monotonic` for elapsed-time intervals."""

    def now(self) -> float:
        return time.monotonic()


class WallClock:
    """Clock backed by :func:`time.time` for Unix epoch timestamps."""

    def now(self) -> float:
        return time.time()


default_clock: Clock = MonotonicClock()

__all__ = ["Clock", "MonotonicClock", "WallClock", "default_clock"]
