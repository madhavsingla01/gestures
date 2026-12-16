"""MediaPipe PoseLandmarker adapter kept behind the library's normalized API."""

from __future__ import annotations

from pathlib import Path

import mediapipe as mp

from gestures.models.mediapipe_detector import MediaPipeLandmarkerDetector


class MediaPipePoseDetector(MediaPipeLandmarkerDetector):
    """Load and run a MediaPipe PoseLandmarker from a local task asset."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        num_poses: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        vision = mp.tasks.vision
        super().__init__(
            model_path,
            landmarker_cls=vision.PoseLandmarker,
            options_factory=lambda base_options, running_mode: vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=running_mode,
                num_poses=num_poses,
                min_pose_detection_confidence=min_detection_confidence,
                min_pose_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            ),
            missing_reason="Pose task file not found",
        )


__all__ = ["MediaPipePoseDetector"]

