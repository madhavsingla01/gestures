"""Deterministic synthetic input generator for hardware-free testing and benchmarks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import numbers
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

from gestures.core.frame import Frame
from gestures.input.base import BaseInput
from gestures.input.policies import (
    FrameRateLimiter,
    _validate_finite_float,
    _validate_int,
    normalize_frame_image,
)

_VALID_PATTERNS = frozenset({"moving_box", "gradient", "checkerboard", "solid", "noise"})


class SyntheticInput(BaseInput):
    """Hardware-free synthetic frame generator producing deterministic :class:`Frame` streams."""

    def __init__(
        self,
        *,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        num_frames: int | None = 30,
        pattern: str = "moving_box",
        color: tuple[int, int, int] = (0, 255, 0),
        seed: int | None = 0,
        start_timestamp: float | None = None,
        timestamp_step: float | None = None,
        realtime: bool = False,
        source: str = "synthetic",
        frame_generator: Callable[[int, float], np.ndarray] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__()
        validated_width = _validate_int(width, "width", min_value=1)
        validated_height = _validate_int(height, "height", min_value=1)
        fps_val = _validate_finite_float(fps, "fps", min_value=0.0, strict_positive=True)
        if fps_val < sys.float_info.min or not math.isfinite(1.0 / fps_val):
            raise ValueError(
                "fps must be a normal positive float with a finite reciprocal (1.0 / fps)."
            )
        validated_num_frames = (
            _validate_int(num_frames, "num_frames", min_value=0)
            if num_frames is not None
            else None
        )
        if not isinstance(pattern, str):
            raise ValueError("pattern must be a string.")
        normalized_pattern = pattern.strip().lower()
        if normalized_pattern not in _VALID_PATTERNS:
            raise ValueError(
                f"Unknown synthetic pattern {pattern!r}. Expected one of {sorted(_VALID_PATTERNS)}."
            )
        if timestamp_step is not None:
            validated_step = _validate_finite_float(
                timestamp_step, "timestamp_step", min_value=0.0
            )
            if validated_step != 0.0 and validated_step < sys.float_info.min:
                raise ValueError(
                    "timestamp_step must be 0 or a normal positive float."
                )
        else:
            validated_step = 1.0 / fps_val

        if start_timestamp is not None:
            if isinstance(start_timestamp, bool) or not isinstance(start_timestamp, numbers.Real):
                raise ValueError("start_timestamp must be a finite real number or None.")
            validated_start_ts: float | None = float(start_timestamp)
            if not math.isfinite(validated_start_ts):
                raise ValueError("start_timestamp must be a finite number or None.")
        else:
            validated_start_ts = None

        if (
            isinstance(color, (str, bytes, bytearray))
            or not isinstance(color, Sequence)
            or len(color) != 3
        ):
            raise ValueError("color must be a 3-element sequence of integers in [0, 255].")
        validated_channels: list[int] = []
        for ch in color:
            if isinstance(ch, bool) or not isinstance(ch, numbers.Integral):
                raise ValueError("color channels must be integers in [0, 255].")
            ch_int = int(ch)
            if ch_int < 0 or ch_int > 255:
                raise ValueError("color channels must be in [0, 255].")
            validated_channels.append(ch_int)

        self.width = validated_width
        self.height = validated_height
        self.fps = fps_val
        self.num_frames = validated_num_frames
        self.pattern = normalized_pattern
        self.color = (validated_channels[0], validated_channels[1], validated_channels[2])
        self.seed = seed
        self.start_timestamp = validated_start_ts
        self.timestamp_step = validated_step
        self.realtime = bool(realtime)
        self.source = source
        self._frame_generator = frame_generator
        self._rate_limiter = FrameRateLimiter(
            self.fps if realtime else None,
            sleeper=sleeper,
        )
        self._rng = np.random.default_rng(seed)
        self._frame_count = 0
        self._started = False
        self._lock = threading.RLock()
        self._display_active = False

    def start(self) -> SyntheticInput:
        """Reset frame counter, PRNG state, and mark generator active."""
        with self._lock:
            self._closed = False
            self._started = True
            self._frame_count = 0
            self._rng = np.random.default_rng(self.seed)
            self._rate_limiter.reset()
        return self

    def stop(self) -> None:
        """Mark generator inactive and close any display windows."""
        with self._lock:
            self._closed = True
            self._started = False
            should_destroy = self._display_active
            self._display_active = False
        if should_destroy:
            cv2.destroyAllWindows()

    def _render_pattern(self, frame_id: int, ts: float) -> np.ndarray:
        if self._frame_generator is not None:
            img = self._frame_generator(frame_id, ts)
            if not isinstance(img, np.ndarray):
                raise ValueError("frame_generator must return a numpy.ndarray.")
            if (
                img.ndim not in (2, 3)
                or img.size == 0
                or img.shape[0] <= 0
                or img.shape[1] <= 0
            ):
                raise ValueError("frame_generator must return a non-empty 2D or 3D image array.")
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            elif img.shape[2] != 3:
                raise ValueError(
                    f"frame_generator must return 1, 3, or 4 channels, got {img.shape[2]}."
                )
            return normalize_frame_image(img, width=self.width, height=self.height)

        h, w = self.height, self.width
        if self.pattern == "solid":
            img = np.empty((h, w, 3), dtype=np.uint8)
            img[:, :] = self.color
            return img

        if self.pattern == "gradient":
            shift = (frame_id * 8) % 256
            x_grad = np.linspace(0, 255, w, dtype=np.uint8)
            row = ((x_grad.astype(np.int32) + shift) % 256).astype(np.uint8)
            img = np.zeros((h, w, 3), dtype=np.uint8)
            img[:, :, 0] = row
            img[:, :, 1] = row[::-1]
            img[:, :, 2] = (shift % 256)
            return img

        if self.pattern == "checkerboard":
            tile = max(8, min(w, h) // 8)
            ys = (np.arange(h) // tile)[:, None]
            xs = (np.arange(w) // tile)[None, :]
            phase = frame_id % 2
            mask = ((xs + ys + phase) % 2) == 0
            img = np.zeros((h, w, 3), dtype=np.uint8)
            img[mask] = self.color
            return img

        if self.pattern == "noise":
            return self._rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)

        # Default: moving_box
        img = np.zeros((h, w, 3), dtype=np.uint8)
        box_w = max(1, w // 8) if w < 8 else min(w, max(8, w // 8))
        box_h = max(1, h // 8) if h < 8 else min(h, max(8, h // 8))
        max_x = max(1, w - box_w)
        x = (frame_id * max(1, w // 30)) % max_x
        y = max(0, (h - box_h) // 2)
        cv2.rectangle(img, (x, y), (x + box_w, y + box_h), self.color, -1)
        return img

    def read_frame(self) -> Frame | None:
        """Generate the next synthetic :class:`Frame`, or ``None`` once ``num_frames`` is reached."""
        with self._lock:
            if not self._started or self._closed:
                return None
            if self.num_frames is not None and self._frame_count >= self.num_frames:
                return None
            realtime = self.realtime
            rate_limiter = self._rate_limiter

        if realtime:
            rate_limiter.wait_if_needed()

        with self._lock:
            if not self._started or self._closed:
                return None
            if self.num_frames is not None and self._frame_count >= self.num_frames:
                return None
            idx = self._frame_count
            if self.start_timestamp is not None:
                ts = self.start_timestamp + (idx * self.timestamp_step)
            else:
                ts = time.time()

            img = self._render_pattern(idx, ts)
            self._frame_count += 1
            return Frame(
                image=img,
                frame_id=idx,
                timestamp=ts,
                width=self.width,
                height=self.height,
                fps=self.fps,
                source=self.source,
            )

    def run(
        self,
        process_fn: Callable[[Any], Any] | None = None,
        *,
        display: bool = False,
        max_frames: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Stream generated synthetic frames into ``process_fn``."""
        _ = kwargs
        if max_frames is not None:
            max_frames = _validate_int(max_frames, "max_frames", min_value=0)
        self.start()
        count = 0
        try:
            if display:
                cv2.namedWindow("Synthetic Feed", cv2.WINDOW_NORMAL)
                with self._lock:
                    self._display_active = True
            while max_frames is None or count < max_frames:
                frame = self.read_frame()
                if frame is None:
                    break
                count += 1
                if process_fn is not None:
                    output = process_fn(frame)
                    img = output.image if isinstance(output, Frame) else output
                else:
                    img = frame.image

                if not display:
                    continue
                if (
                    img is not None
                    and getattr(img, "ndim", 0) >= 2
                    and getattr(img, "size", 0) > 0
                ):
                    cv2.imshow("Synthetic Feed", img)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
        finally:
            self.stop()


__all__ = ["SyntheticInput"]
