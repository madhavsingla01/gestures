"""Static image input source."""

from __future__ import annotations

import os
import threading
from typing import Any, Callable

import cv2

from gestures.core.frame import Frame
from gestures.core.logger import get_logger
from gestures.input.base import BaseInput
from gestures.input.policies import _validate_int, normalize_frame_image

logger = get_logger(__name__)


class Image(BaseInput):
    """Input source for a single static image."""

    def __init__(
        self,
        filepath: str | os.PathLike[str],
        *,
        width: int | None = None,
        height: int | None = None,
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

        self.filepath = path_str
        self.width = _validate_int(width, "width", min_value=1) if width is not None else None
        self.height = _validate_int(height, "height", min_value=1) if height is not None else None
        self.frame: Any = None
        self._display_active = False
        self._lock = threading.RLock()

    def start(self) -> Image:
        with self._lock:
            self._closed = False
            raw = cv2.imread(self.filepath)
            if (
                raw is None
                or getattr(raw, "ndim", 0) < 2
                or getattr(raw, "size", 0) == 0
                or raw.shape[0] <= 0
                or raw.shape[1] <= 0
            ):
                raise FileNotFoundError(f"Failed to load image: {self.filepath}")
            self.frame = normalize_frame_image(raw, width=self.width, height=self.height)
            return self

    def stop(self) -> None:
        with self._lock:
            self._closed = True
            self.frame = None
            should_destroy = self._display_active
            self._display_active = False
        if should_destroy:
            cv2.destroyAllWindows()

    def run(
        self,
        process_fn: Callable[[Any], Any] | None = None,
        *,
        display: bool = True,
        max_frames: int | None = None,
        wait_ms: int = 0,
        **kwargs: Any,
    ) -> None:
        _ = kwargs
        validated_max_frames = (
            _validate_int(max_frames, "max_frames", min_value=0)
            if max_frames is not None
            else None
        )
        clamped_wait_ms = min(2**31 - 1, _validate_int(wait_ms, "wait_ms", min_value=0))

        self.start()
        try:
            if display:
                cv2.namedWindow("Vision Framework Feed", cv2.WINDOW_NORMAL)
                with self._lock:
                    self._display_active = True

            if validated_max_frames is not None and validated_max_frames == 0:
                return

            with self._lock:
                if self._closed or self.frame is None:
                    return
                frame_copy = self.frame.copy()

            logger.info(f"Displaying image: {self.filepath}")

            frame_obj = Frame(image=frame_copy, source="image")
            if process_fn is not None:
                processed = process_fn(frame_obj)
                display_frame = processed.image if isinstance(processed, Frame) else processed
            else:
                display_frame = frame_copy

            if display:
                if (
                    display_frame is not None
                    and getattr(display_frame, "ndim", 0) >= 2
                    and getattr(display_frame, "size", 0) > 0
                ):
                    cv2.imshow("Vision Framework Feed", display_frame)

                logger.info("Press any key to exit.")
                cv2.waitKey(clamped_wait_ms)
        finally:
            self.stop()


__all__ = ["Image"]
