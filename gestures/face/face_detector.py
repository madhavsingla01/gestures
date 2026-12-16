"""MediaPipe FaceLandmarker adapter kept behind the library's normalized API."""

from __future__ import annotations

from pathlib import Path

import mediapipe as mp

from gestures.models.mediapipe_detector import MediaPipeLandmarkerDetector


class MediaPipeFaceDetector(MediaPipeLandmarkerDetector):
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
        vision = mp.tasks.vision
        super().__init__(
            model_path,
            landmarker_cls=vision.FaceLandmarker,
            options_factory=lambda base_options, running_mode: vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=running_mode,
                num_faces=num_faces,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
                output_face_blendshapes=True,
            ),
            missing_reason="Face task file not found",
        )


__all__ = ["MediaPipeFaceDetector"]

