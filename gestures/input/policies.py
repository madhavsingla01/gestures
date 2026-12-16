"""Shared input policies, stream configuration, bounded queues, and capture helpers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
import numbers
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

from gestures.core.frame import Frame


def _validate_int(value: Any, name: str, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= {min_value}.")
    result = int(value)
    if result < min_value:
        raise ValueError(f"{name} must be >= {min_value}.")
    return result


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float,
    strict_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number.")
    if strict_positive:
        if result <= min_value:
            raise ValueError(f"{name} must be > {min_value}.")
    elif result < min_value:
        raise ValueError(f"{name} must be >= {min_value}.")
    return result


def _validate_timeout(value: float | None, name: str = "timeout") -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite number or None.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number or None.")
    return result


class DropPolicy(str, Enum):
    """Queue overflow policies for asynchronous and buffered frame capture."""

    DROP_OLDEST = "drop_oldest"
    DROP_NEWEST = "drop_newest"
    BLOCK = "block"


def normalize_drop_policy(policy: DropPolicy | str) -> DropPolicy:
    """Validate and coerce a frame drop policy enum or string."""
    if isinstance(policy, DropPolicy):
        return policy
    if isinstance(policy, str):
        key = policy.strip().lower()
        for member in DropPolicy:
            if member.value == key or member.name.lower() == key:
                return member
    raise ValueError(
        f"Invalid drop policy {policy!r}. Expected one of: "
        f"{', '.join(m.value for m in DropPolicy)}."
    )


@dataclass(frozen=True, slots=True)
class StreamConfig:
    """Configurable capture resolution, FPS, and buffering settings."""

    width: int | None = None
    height: int | None = None
    fps: float | None = None
    enforce_resolution: bool = False
    enforce_fps: bool = False
    drop_policy: DropPolicy | str = DropPolicy.DROP_OLDEST
    max_queue_size: int = 8
    flip: bool = False

    def __post_init__(self) -> None:
        if self.width is not None:
            object.__setattr__(
                self, "width", _validate_int(self.width, "width", min_value=1)
            )
        if self.height is not None:
            object.__setattr__(
                self, "height", _validate_int(self.height, "height", min_value=1)
            )
        if self.fps is not None:
            fps_val = _validate_finite_float(
                self.fps, "fps", min_value=0.0, strict_positive=True
            )
            if fps_val < sys.float_info.min or not math.isfinite(1.0 / fps_val):
                raise ValueError(
                    "fps must be a normal positive float with a finite reciprocal (1.0 / fps)."
                )
            object.__setattr__(self, "fps", fps_val)
        object.__setattr__(
            self,
            "max_queue_size",
            _validate_int(self.max_queue_size, "max_queue_size", min_value=1),
        )
        object.__setattr__(self, "enforce_resolution", bool(self.enforce_resolution))
        object.__setattr__(self, "enforce_fps", bool(self.enforce_fps))
        object.__setattr__(self, "flip", bool(self.flip))
        object.__setattr__(self, "drop_policy", normalize_drop_policy(self.drop_policy))


@dataclass(frozen=True, slots=True)
class ReconnectPolicy:
    """Exponential-backoff reconnection settings for cameras and streams."""

    enabled: bool = True
    max_attempts: int = 5
    initial_delay: float = 0.25
    backoff_factor: float = 2.0
    max_delay: float = 5.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(
            self,
            "max_attempts",
            _validate_int(self.max_attempts, "max_attempts", min_value=0),
        )
        object.__setattr__(
            self,
            "initial_delay",
            _validate_finite_float(self.initial_delay, "initial_delay", min_value=0.0),
        )
        object.__setattr__(
            self,
            "backoff_factor",
            _validate_finite_float(
                self.backoff_factor, "backoff_factor", min_value=1.0
            ),
        )
        object.__setattr__(
            self,
            "max_delay",
            _validate_finite_float(self.max_delay, "max_delay", min_value=0.0),
        )

    def delay_for_attempt(self, attempt: int) -> float:
        """Compute backoff sleep duration for 1-based reconnection attempt ``attempt``."""
        if (
            attempt <= 0
            or not self.enabled
            or self.initial_delay == 0.0
            or self.max_delay == 0.0
        ):
            return 0.0
        try:
            delay = self.initial_delay * (self.backoff_factor ** (attempt - 1))
        except OverflowError:
            return float(self.max_delay)
        if not math.isfinite(delay):
            return float(self.max_delay)
        return float(min(delay, self.max_delay))


def coerce_reconnect_policy(reconnect: ReconnectPolicy | bool | None) -> ReconnectPolicy:
    """Coerce bool/None/ReconnectPolicy into a concrete :class:`ReconnectPolicy`."""
    if isinstance(reconnect, ReconnectPolicy):
        return reconnect
    if reconnect is True:
        return ReconnectPolicy(enabled=True)
    return ReconnectPolicy(enabled=False, max_attempts=0)


class BoundedFrameQueue:
    """Thread-safe bounded frame queue supporting configurable drop policies."""

    def __init__(
        self,
        max_size: int = 8,
        drop_policy: DropPolicy | str = DropPolicy.DROP_OLDEST,
    ) -> None:
        self.max_size = _validate_int(max_size, "max_size", min_value=1)
        self.drop_policy = normalize_drop_policy(drop_policy)
        self._buffer: deque[Frame] = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._captured = 0
        self._delivered = 0
        self._dropped = 0

    def push(self, frame: Frame, *, timeout: float | None = None) -> bool:
        """Enqueue ``frame`` according to ``drop_policy``. Returns True if accepted."""
        validated_timeout = _validate_timeout(timeout, "timeout")
        with self._condition:
            if self._closed:
                return False
            self._captured += 1

            if len(self._buffer) >= self.max_size:
                if self.drop_policy is DropPolicy.DROP_OLDEST:
                    self._buffer.popleft()
                    self._dropped += 1
                elif self.drop_policy is DropPolicy.DROP_NEWEST:
                    self._dropped += 1
                    return False
                else:
                    deadline = (
                        None
                        if validated_timeout is None
                        else time.monotonic() + max(0.0, validated_timeout)
                    )
                    while len(self._buffer) >= self.max_size and not self._closed:
                        remaining = (
                            None if deadline is None else deadline - time.monotonic()
                        )
                        if remaining is not None and remaining <= 0:
                            self._dropped += 1
                            return False
                        self._condition.wait(timeout=remaining)
                    if self._closed:
                        self._dropped += 1
                        return False

            self._buffer.append(frame)
            self._condition.notify_all()
            return True

    def pop(self, *, timeout: float | None = None) -> Frame | None:
        """Remove and return the oldest queued frame, or ``None`` on timeout/close."""
        validated_timeout = _validate_timeout(timeout, "timeout")
        with self._condition:
            deadline = (
                None
                if validated_timeout is None
                else time.monotonic() + max(0.0, validated_timeout)
            )
            while not self._buffer:
                if self._closed:
                    return None
                if validated_timeout is not None and validated_timeout <= 0:
                    return None
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._condition.wait(timeout=remaining)
            frame = self._buffer.popleft()
            self._delivered += 1
            self._condition.notify_all()
            return frame

    def get_latest(self) -> Frame | None:
        """Return the newest queued frame, dropping any older queued frames."""
        with self._condition:
            if not self._buffer:
                return None
            dropped = len(self._buffer) - 1
            if dropped > 0:
                self._dropped += dropped
            latest = self._buffer[-1]
            self._buffer.clear()
            self._delivered += 1
            self._condition.notify_all()
            return latest

    def clear(self) -> int:
        """Clear queued frames and return the count discarded."""
        with self._condition:
            count = len(self._buffer)
            if count:
                self._buffer.clear()
                self._dropped += count
                self._condition.notify_all()
            return count

    def close(self) -> None:
        """Close the queue and wake any blocked producers or consumers."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def reopen(self) -> None:
        """Reopen a previously closed queue for reuse."""
        with self._condition:
            self._closed = False
            self._condition.notify_all()

    @property
    def is_closed(self) -> bool:
        with self._condition:
            return self._closed

    @property
    def stats(self) -> dict[str, int]:
        """Return queue counters: captured, delivered, dropped, queued."""
        with self._condition:
            return {
                "captured": self._captured,
                "delivered": self._delivered,
                "dropped": self._dropped,
                "queued": len(self._buffer),
            }

    def __len__(self) -> int:
        with self._condition:
            return len(self._buffer)


_MAX_NATIVE_SLEEP_SECONDS = 86_400.0 * 30.0


class FrameRateLimiter:
    """Enforces a maximum frame rate using monotonic clock pacing."""

    def __init__(
        self,
        target_fps: float | None,
        *,
        clock: Any = None,
        sleeper: Any = None,
    ) -> None:
        validated_fps = (
            _validate_finite_float(
                target_fps, "target_fps", min_value=0.0, strict_positive=True
            )
            if target_fps is not None
            else None
        )
        if validated_fps is not None and (
            validated_fps < sys.float_info.min or not math.isfinite(1.0 / validated_fps)
        ):
            raise ValueError(
                "target_fps must be a normal positive float with a finite reciprocal (1.0 / target_fps)."
            )
        self.target_fps = validated_fps
        self._interval = (1.0 / self.target_fps) if self.target_fps else 0.0
        self._clock = clock if clock is not None else time.monotonic
        self._sleep = sleeper if sleeper is not None else time.sleep
        self._last_tick: float | None = None
        self._lock = threading.RLock()

    def wait_if_needed(self) -> float:
        """Sleep if elapsed time since previous frame is below target interval."""
        with self._lock:
            if self._interval <= 0.0:
                return 0.0
            now = float(self._clock())
            slept = 0.0
            if self._last_tick is not None:
                elapsed = max(0.0, now - self._last_tick)
                remaining = self._interval - elapsed
                if remaining > 0:
                    sleep_for = (
                        min(remaining, _MAX_NATIVE_SLEEP_SECONDS)
                        if self._sleep is time.sleep
                        else remaining
                    )
                    self._sleep(sleep_for)
                    slept = sleep_for
                    now = float(self._clock())
            self._last_tick = now
            return slept

    def reset(self) -> None:
        with self._lock:
            self._last_tick = None


def apply_capture_properties(
    cap: Any,
    *,
    width: int | None = None,
    height: int | None = None,
    fps: float | None = None,
) -> None:
    """Apply configured width, height, and FPS to an OpenCV-style capture handle."""
    if cap is None:
        return
    if width is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps is not None:
        cap.set(cv2.CAP_PROP_FPS, fps)


def normalize_frame_image(
    image: np.ndarray,
    *,
    width: int | None = None,
    height: int | None = None,
    flip: bool = False,
) -> np.ndarray:
    """Optionally mirror and resize a captured image to configured dimensions."""
    if width is not None:
        width = _validate_int(width, "width", min_value=1)
    if height is not None:
        height = _validate_int(height, "height", min_value=1)
    if image is None:
        raise ValueError("image must not be None.")
    arr = image if isinstance(image, np.ndarray) else np.asarray(image)
    if arr.ndim < 2 or arr.size == 0 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(
            "image must be a non-empty array with at least 2 spatial dimensions."
        )
    output = arr
    if flip:
        output = cv2.flip(output, 1)
    if width is not None and height is not None:
        h, w = output.shape[:2]
        if w != width or h != height:
            output = cv2.resize(output, (width, height))
    elif width is not None:
        h, w = output.shape[:2]
        if w != width and w > 0:
            new_h = max(1, int(round(h * (width / w))))
            output = cv2.resize(output, (width, new_h))
    elif height is not None:
        h, w = output.shape[:2]
        if h != height and h > 0:
            new_w = max(1, int(round(w * (height / h))))
            output = cv2.resize(output, (new_w, height))
    return output


__all__ = [
    "DropPolicy",
    "normalize_drop_policy",
    "StreamConfig",
    "ReconnectPolicy",
    "coerce_reconnect_policy",
    "BoundedFrameQueue",
    "FrameRateLimiter",
    "apply_capture_properties",
    "normalize_frame_image",
]
