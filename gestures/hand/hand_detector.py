"""MediaPipe HandLandmarker wrapper."""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp

from gestures.core.exceptions import ModelLoadError

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


class MediaPipeHandDetector:
    """A dedicated wrapper for initializing and running the MediaPipe HandLandmarker."""

    def __init__(
        self,
        model_path: str | Path,
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        model_path = Path(model_path)

        if not model_path.exists():
            raise ModelLoadError(
                f"Model file not found: {model_path}\n"
                f"Provide a valid path or let the library use the bundled model."
            )

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=VisionRunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        try:
            self.detector = HandLandmarker.create_from_options(options)
        except Exception as e:
            raise ModelLoadError(
                f"Failed to load HandLandmarker from '{model_path}': {e}"
            ) from e

    def detect(self, image, mp_image=None):
        """Run hand detection on a BGR image or pre-converted MediaPipe Image."""
        if mp_image is not None:
            return self.detector.detect(mp_image)
        if isinstance(image, mp.Image):
            return self.detector.detect(image)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

