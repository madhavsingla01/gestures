"""MediaPipe HandLandmarker wrapper."""

from __future__ import annotations

from pathlib import Path

import mediapipe as mp

from gestures.models.mediapipe_detector import MediaPipeLandmarkerDetector

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


class MediaPipeHandDetector(MediaPipeLandmarkerDetector):
    """A dedicated wrapper for initializing and running the MediaPipe HandLandmarker."""

    def __init__(
        self,
        model_path: str | Path,
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        super().__init__(
            model_path,
            landmarker_cls=HandLandmarker,
            options_factory=lambda base_options, running_mode: HandLandmarkerOptions(
                base_options=base_options,
                running_mode=running_mode,
                num_hands=num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            ),
            missing_reason="Hand task file not found",
        )


__all__ = ["MediaPipeHandDetector"]

