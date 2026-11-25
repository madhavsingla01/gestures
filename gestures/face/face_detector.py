"""MediaPipe FaceLandmarker adapter kept behind the library's normalized API."""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp

from gestures.core.exceptions import ModelLoadError


class MediaPipeFaceDetector:
    """Load and run a MediaPipe FaceLandmarker from a local task asset."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise ModelLoadError(model_path=str(path), reason="Face task file not found")

        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=True,
        )
        try:
            self.detector = vision.FaceLandmarker.create_from_options(options)
        except Exception as error:
            raise ModelLoadError(model_path=str(path), reason=str(error)) from error

    def detect(self, image, mp_image=None):
        """Run detection on an OpenCV BGR image or pre-converted MediaPipe Image."""
        if mp_image is not None:
            return self.detector.detect(mp_image)
        if isinstance(image, mp.Image):
            return self.detector.detect(image)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

