"""Shared MediaPipe task landmarker detector adapter."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from gestures.core.exceptions import ModelLoadError


class MediaPipeLandmarkerDetector:
    """Shared lifecycle-aware adapter for MediaPipe Tasks vision landmarkers."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        landmarker_cls: Any,
        options_factory: Callable[[Any, Any], Any],
        missing_reason: str = "Task model file not found",
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise ModelLoadError(model_path=str(path), reason=missing_reason)

        self.model_path = path
        self._closed = False
        self._lock = threading.RLock()

        base_options = mp.tasks.BaseOptions(model_asset_path=str(path))
        running_mode = mp.tasks.vision.RunningMode.IMAGE
        options = options_factory(base_options, running_mode)

        try:
            self.detector: Any = landmarker_cls.create_from_options(options)
        except Exception as error:
            raise ModelLoadError(model_path=str(path), reason=str(error)) from error

    def detect(self, image: Any, mp_image: Any = None) -> Any:
        """Run detection on an OpenCV BGR image or pre-converted MediaPipe Image."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._lock = lock
        with lock:
            if self._closed or self.detector is None:
                raise RuntimeError("Cannot detect with a closed detector.")
            if mp_image is not None:
                return self.detector.detect(mp_image)
            if isinstance(image, mp.Image):
                return self.detector.detect(image)
            if not isinstance(image, np.ndarray) or image.ndim != 3 or image.size == 0 or image.shape[2] not in (3, 4):
                raise ValueError("Expected a non-empty 3-channel BGR or 4-channel BGRA numpy image array.")

            code = cv2.COLOR_BGRA2RGB if image.shape[2] == 4 else cv2.COLOR_BGR2RGB
            rgb = cv2.cvtColor(image, code)
            return self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    def close(self) -> None:
        """Release underlying MediaPipe landmarker resources."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._lock = lock
        with lock:
            if self._closed:
                return
            self._closed = True
            detector = getattr(self, "detector", None)
            self.detector = None
        if detector is not None:
            close_fn = getattr(detector, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> MediaPipeLandmarkerDetector:
        lock = getattr(self, "_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._lock = lock
        with lock:
            if self._closed:
                raise RuntimeError("Cannot enter a closed detector.")
            return self

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None:
        self.close()


__all__ = ["MediaPipeLandmarkerDetector"]
