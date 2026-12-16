"""Pre-recorded video file input source."""

from __future__ import annotations

import math
import numbers
import os
import sys
import threading
from typing import Any, Callable

import cv2

from gestures.core.frame import Frame
from gestures.core.logger import get_logger
from gestures.input.base import BaseInput
from gestures.input.policies import FrameRateLimiter, normalize_frame_image

logger = get_logger(__name__)


class Video(BaseInput):
    """Input source for pre-recorded video files."""

    filepath: str
    loop: bool
    max_fps: float
    width: int | None
    height: int | None
    enforce_fps: bool
    cap: Any
    _delay: float
    _frame_count: int
    _saw_frame_in_pass: bool
    _display_active: bool
    _lock: threading.RLock
    _rate_limiter: FrameRateLimiter

    def __init__(
        self,
        filepath: str | os.PathLike[str],
        loop: bool = False,
        max_fps: int | float = 30,
        *,
        width: int | None = None,
        height: int | None = None,
        enforce_fps: bool = False,
    ) -> None:
        super().__init__()
        try:
            path_str = os.fspath(filepath)
        except TypeError as exc:
            raise TypeError("filepath must be a string or PathLike.") from exc
        if not isinstance(path_str, str):
            raise TypeError("filepath must be a string or PathLike[str].")
        if not path_str.strip():
            raise ValueError("filepath must be a non-empty path.")

        if width is not None and (
            isinstance(width, bool) or not isinstance(width, numbers.Integral) or width <= 0
        ):
            raise ValueError("width must be a positive integer.")
        if height is not None and (
            isinstance(height, bool) or not isinstance(height, numbers.Integral) or height <= 0
        ):
            raise ValueError("height must be a positive integer.")
        if (
            isinstance(max_fps, bool)
            or not isinstance(max_fps, numbers.Real)
            or not math.isfinite(float(max_fps))
            or max_fps < 0
        ):
            raise ValueError("max_fps must be a non-negative finite number.")

        self.filepath = path_str
        self.loop = bool(loop)
        self.max_fps = float(max_fps)
        if self.max_fps > 0 and self.max_fps < sys.float_info.min:
            raise ValueError(
                "max_fps must be 0 or a normal positive float with a finite reciprocal (1.0 / max_fps)."
            )
        delay = 1.0 / self.max_fps if self.max_fps > 0 else 0.0
        if not math.isfinite(delay):
            raise ValueError(
                "max_fps must be 0 or have a finite reciprocal (1.0 / max_fps)."
            )
        self.width = int(width) if width is not None else None
        self.height = int(height) if height is not None else None
        self.enforce_fps = bool(enforce_fps)
        self.cap: Any = None
        self._delay = delay
        self._frame_count = 0
        self._saw_frame_in_pass = False
        self._display_active = False
        self._lock = threading.RLock()
        self._rate_limiter = FrameRateLimiter(
            self.max_fps if self.enforce_fps and self.max_fps > 0 else None
        )

    def start(self) -> Video:
        with self._lock:
            if self.cap is not None:
                old_cap = self.cap
                self.cap = None
                try:
                    old_cap.release()
                finally:
                    pass
            self._closed = False
            self._frame_count = 0
            self._saw_frame_in_pass = False
            self._rate_limiter.reset()
            cap = cv2.VideoCapture(self.filepath)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    try:
                        cap.release()
                    finally:
                        pass
                raise FileNotFoundError(f"Failed to open video file: {self.filepath}")
            self.cap = cap
            return self

    def read_frame(self) -> Frame | None:
        """Read the next frame from the video file without requiring a GUI window."""
        with self._lock:
            if self.cap is None or self._closed:
                return None
            enforce_fps = self.enforce_fps
            rate_limiter = self._rate_limiter

        if enforce_fps:
            rate_limiter.wait_if_needed()

        with self._lock:
            if self.cap is None or self._closed:
                return None
            try:
                success, raw = self.cap.read()
            except Exception:
                success, raw = False, None

            if not success or raw is None:
                if self.loop and self._saw_frame_in_pass:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._saw_frame_in_pass = False
                    try:
                        success, raw = self.cap.read()
                    except Exception:
                        success, raw = False, None
                    if not success or raw is None:
                        return None
                else:
                    return None

            self._saw_frame_in_pass = True
            img = normalize_frame_image(raw, width=self.width, height=self.height)
            frame = Frame(
                image=img,
                frame_id=self._frame_count,
                fps=self.max_fps,
                source="video",
            )
            self._frame_count += 1
            return frame

    def stop(self) -> None:
        with self._lock:
            self._closed = True
            cap = self.cap
            self.cap = None
            should_destroy = self._display_active
            self._display_active = False
        try:
            if cap is not None:
                cap.release()
        finally:
            if should_destroy:
                cv2.destroyAllWindows()

    def run(
        self,
        process_fn: Callable[[Any], Any] | None = None,
        *,
        display: bool = True,
        max_frames: int | None = None,
        **kwargs: Any,
    ) -> None:
        _ = kwargs
        if max_frames is not None:
            if (
                isinstance(max_frames, bool)
                or not isinstance(max_frames, numbers.Integral)
                or max_frames < 0
            ):
                raise ValueError("max_frames must be a non-negative integer or None.")
            max_frames = int(max_frames)

        self.start()
        is_paused = False
        frame_count = 0
        saw_frame_in_pass = False
        frame: Any = None

        try:
            logger.info(f"Playing video: {self.filepath}")
            if display:
                cv2.namedWindow("Vision Framework Feed", cv2.WINDOW_NORMAL)
                with self._lock:
                    self._display_active = True
            while max_frames is None or frame_count < max_frames:
                with self._lock:
                    if self.cap is None or self._closed:
                        break
                    enforce_fps = self.enforce_fps
                    rate_limiter = self._rate_limiter

                if not is_paused:
                    if enforce_fps:
                        rate_limiter.wait_if_needed()
                    with self._lock:
                        if self.cap is None or self._closed:
                            break
                        try:
                            success, raw = self.cap.read()
                        except Exception:
                            success, raw = False, None

                        if not success or raw is None:
                            if self.loop and saw_frame_in_pass:
                                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                saw_frame_in_pass = False
                                continue
                            else:
                                logger.info("Video playback finished.")
                                break

                        target_w = self.width
                        target_h = self.height
                        fps_val = self.max_fps

                    saw_frame_in_pass = True
                    raw = normalize_frame_image(raw, width=target_w, height=target_h)
                    frame_obj = Frame(
                        image=raw,
                        frame_id=frame_count,
                        fps=fps_val,
                        source="video",
                    )
                    frame_count += 1

                    if process_fn:
                        processed = process_fn(frame_obj)
                        frame = processed.image if isinstance(processed, Frame) else processed
                    else:
                        frame = raw

                if not display:
                    continue

                if (
                    frame is not None
                    and getattr(frame, "ndim", 0) >= 2
                    and getattr(frame, "size", 0) > 0
                ):
                    cv2.imshow("Vision Framework Feed", frame)

                if not is_paused:
                    delay_ms = self._delay * 1000.0
                    wait_ms = (
                        min(2**31 - 1, max(1, int(delay_ms)))
                        if math.isfinite(delay_ms)
                        else 2**31 - 1
                    )
                else:
                    wait_ms = 100
                key = cv2.waitKey(wait_ms) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    is_paused = not is_paused
        finally:
            self.stop()


__all__ = ["Video"]
