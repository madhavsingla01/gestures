"""Screen and region capture input source."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import inspect
import math
import numbers
import sys
import threading
from typing import Any

import cv2
import numpy as np

from gestures.core.exceptions import GesturesError
from gestures.core.frame import Frame
from gestures.core.logger import get_logger
from gestures.input.base import BaseInput
from gestures.input.policies import (
    FrameRateLimiter,
    _validate_finite_float,
    _validate_int,
    normalize_frame_image,
)

logger = get_logger(__name__)


class ScreenCaptureError(GesturesError):
    """Raised when screen capture is unavailable or fails."""

    def __init__(self, detail: str = "Unable to capture screen") -> None:
        super().__init__(
            detail,
            "Ensure a graphical display session is available or inject a custom grabber.",
        )


def _normalize_image_dtype(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.bool_ or arr.dtype.kind in ("O", "U", "S", "V", "c"):
        raise ValueError(f"Unsupported captured image dtype: {arr.dtype}.")
    if arr.dtype in (np.uint8, np.uint16, np.float32):
        return arr
    if arr.dtype.kind in ("i", "u"):
        min_val = int(arr.min())
        max_val = int(arr.max())
        if min_val < 0 or max_val > 255:
            raise ValueError(
                f"Integer image values for dtype {arr.dtype} must be in [0, 255], got [{min_val}, {max_val}]."
            )
        return arr.astype(np.uint8)
    raise ValueError(f"Unsupported captured image dtype: {arr.dtype}.")


def _to_bgr_array(raw: Any) -> np.ndarray:
    if (
        not isinstance(raw, np.ndarray)
        and hasattr(raw, "mode")
        and hasattr(raw, "convert")
    ):
        mode = getattr(raw, "mode", None)
        if mode == "RGBA":
            arr = np.asarray(raw)
            if arr.ndim not in (2, 3) or arr.size == 0 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
                raise ValueError(
                    "Screen frame image must be a non-empty 2D or 3D image array."
                )
            arr = _normalize_image_dtype(arr)
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        if mode == "RGB":
            arr = np.asarray(raw)
            if arr.ndim not in (2, 3) or arr.size == 0 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
                raise ValueError(
                    "Screen frame image must be a non-empty 2D or 3D image array."
                )
            arr = _normalize_image_dtype(arr)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if mode == "L":
            arr = np.asarray(raw)
            if arr.ndim not in (2, 3) or arr.size == 0 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
                raise ValueError(
                    "Screen frame image must be a non-empty 2D or 3D image array."
                )
            arr = _normalize_image_dtype(arr)
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        arr = np.asarray(raw.convert("RGB"))
        if arr.ndim not in (2, 3) or arr.size == 0 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(
                "Screen frame image must be a non-empty 2D or 3D image array."
            )
        arr = _normalize_image_dtype(arr)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    is_ndarray = isinstance(raw, np.ndarray)
    arr = raw if is_ndarray else np.asarray(raw)
    if arr.ndim not in (2, 3) or arr.size == 0 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(
            "Screen frame image must be a non-empty 2D or 3D image array."
        )
    arr = _normalize_image_dtype(arr)
    if is_ndarray:
        if arr.ndim == 3 and arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return arr
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return arr


def _default_screen_grabber(region: tuple[int, int, int, int] | None) -> np.ndarray:
    try:
        from PIL import ImageGrab
    except ImportError as exc:
        raise ScreenCaptureError(
            "Pillow is required for default screen capture (pip install Pillow)."
        ) from exc

    bbox = None
    if region is not None:
        left, top, width, height = region
        bbox = (left, top, left + width, top + height)

    grab_fn = ImageGrab.grab
    supports_all_screens = False
    try:
        supports_all_screens = "all_screens" in inspect.signature(grab_fn).parameters
    except (TypeError, ValueError):
        supports_all_screens = False

    if supports_all_screens:
        try:
            captured = grab_fn(bbox=bbox, all_screens=True)
        except TypeError:
            captured = grab_fn(bbox=bbox)
    else:
        captured = grab_fn(bbox=bbox)

    return _to_bgr_array(captured)


class ScreenCapture(BaseInput):
    """Captures full screen or a rectangular region at a configurable FPS/resolution."""

    def __init__(
        self,
        region: tuple[int, int, int, int] | None = None,
        *,
        width: int | None = None,
        height: int | None = None,
        fps: float = 30.0,
        enforce_fps: bool = True,
        grabber: Callable[[tuple[int, int, int, int] | None], Any] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__()
        if region is not None:
            if isinstance(region, (str, bytes, bytearray)) or not isinstance(region, Sequence):
                raise ValueError("region must be a 4-tuple (left, top, width, height).")
            if len(region) != 4:
                raise ValueError("region must be a 4-tuple (left, top, width, height).")
            parsed_region: list[int] = []
            for v in region:
                if isinstance(v, bool) or not isinstance(v, numbers.Integral):
                    raise ValueError("region coordinates and dimensions must be integers.")
                parsed_region.append(int(v))
            left, top, reg_w, reg_h = parsed_region
            if reg_w <= 0 or reg_h <= 0:
                raise ValueError("region width and height must be positive.")
            self.region: tuple[int, int, int, int] | None = (left, top, reg_w, reg_h)
        else:
            self.region = None

        self.width = _validate_int(width, "width", min_value=1) if width is not None else None
        self.height = _validate_int(height, "height", min_value=1) if height is not None else None
        fps_val = _validate_finite_float(fps, "fps", min_value=0.0, strict_positive=True)
        if fps_val < sys.float_info.min or not math.isfinite(1.0 / fps_val):
            raise ValueError(
                "fps must be a normal positive float with a finite reciprocal (1.0 / fps)."
            )

        self.fps = fps_val
        self.enforce_fps = bool(enforce_fps)
        self._grabber = grabber if grabber is not None else _default_screen_grabber
        self._rate_limiter = FrameRateLimiter(
            self.fps if self.enforce_fps else None,
            sleeper=sleeper,
        )
        self._lock = threading.RLock()
        self._started = False
        self._frame_count = 0
        self._display_active = False

    def start(self) -> ScreenCapture:
        """Mark the screen capture source active and reset timing."""
        with self._lock:
            self._closed = False
            self._started = True
            self._frame_count = 0
            self._rate_limiter.reset()
            return self

    def stop(self) -> None:
        """Stop screen capture and close any display windows opened by run()."""
        with self._lock:
            self._closed = True
            self._started = False
            should_destroy = self._display_active
            self._display_active = False
        if should_destroy:
            cv2.destroyAllWindows()

    def _to_bgr_array(self, raw: Any) -> np.ndarray:
        return _to_bgr_array(raw)

    def read_frame(self) -> Frame | None:
        """Grab one screen frame as a standardized :class:`Frame`."""
        with self._lock:
            if not self._started or self._closed:
                return None
            enforce_fps = self.enforce_fps
            rate_limiter = self._rate_limiter
            grabber = self._grabber
            region = self.region
            target_w = self.width
            target_h = self.height
            fps_val = self.fps

        if enforce_fps:
            rate_limiter.wait_if_needed()

        with self._lock:
            if not self._started or self._closed:
                return None

        try:
            raw = grabber(region)
        except Exception as exc:
            if isinstance(exc, ScreenCaptureError):
                raise
            raise ScreenCaptureError(f"Screen grab failed: {exc}") from exc

        if raw is None:
            return None
        img = self._to_bgr_array(raw)
        img = normalize_frame_image(img, width=target_w, height=target_h)

        with self._lock:
            if not self._started or self._closed:
                return None
            frame = Frame(
                image=img,
                frame_id=self._frame_count,
                fps=fps_val,
                source="screen",
            )
            self._frame_count += 1
            return frame

    def run(
        self,
        process_fn: Callable[[Any], Any] | None = None,
        *,
        display: bool = True,
        max_frames: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Continuously capture screen frames and pass them to ``process_fn``."""
        _ = kwargs
        validated_max_frames = (
            _validate_int(max_frames, "max_frames", min_value=0)
            if max_frames is not None
            else None
        )
        self.start()
        count = 0
        try:
            if display:
                cv2.namedWindow("Screen Capture Feed", cv2.WINDOW_NORMAL)
                with self._lock:
                    self._display_active = True
            while validated_max_frames is None or count < validated_max_frames:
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
                    cv2.imshow("Screen Capture Feed", img)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
        finally:
            self.stop()


__all__ = ["ScreenCaptureError", "ScreenCapture"]
