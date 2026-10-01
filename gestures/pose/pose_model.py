"""Pose landmark model with normalized, backend-agnostic output."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gestures.core.base_model import BaseVisionModel
from gestures.core.result import VisionResult
from gestures.core.types import Landmark
from gestures.core.capabilities import LandmarkCapability, BBoxCapability, DrawingCapability
from gestures.core.enums import PoseAction
from gestures.core.tracker import Tracker
from gestures.drawing.pose_drawer import draw_pose_results
from gestures.pose.pose_detector import MediaPipePoseDetector
from gestures.pose.pose_utils import calculate_bbox

class ActionCapability:
    def get_action(self, result):
        raise NotImplementedError

class PoseModel(BaseVisionModel, LandmarkCapability, BBoxCapability, ActionCapability, DrawingCapability):
    """Detect body-pose landmarks from a supplied MediaPipe PoseLandmarker task file."""

    def __init__(
        self,
        config,
        model_path: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        if model_path is None:
            from gestures.models import get_model_loader
            model_path = get_model_loader().resolve("pose")
        super().__init__(model_path=model_path, config=config, **kwargs)
        self.tracker = Tracker() if self.config.tracking else None

    def load_model(self):
        self.detector = MediaPipePoseDetector(
            self.model_path,
            num_poses=self.kwargs.get("num_poses", self.config.max_objects),
            min_detection_confidence=self.kwargs.get("min_detection_confidence", self.config.confidence),
            min_presence_confidence=self.kwargs.get("min_presence_confidence", 0.5),
            min_tracking_confidence=self.kwargs.get("min_tracking_confidence", 0.5),
        )

    def detect(self, image):
        result = VisionResult()
        raw_result = self.detector.detect(image)
        if not raw_result.pose_landmarks:
            if self.tracker is not None:
                self.tracker.update([])
            return result

        result.detected = True
        result.landmarks = [
            [Landmark(point.x, point.y, point.z) for point in pose]
            for pose in raw_result.pose_landmarks
        ]
        if self.tracker is not None:
            centroids = [
                (
                    sum(point.x for point in pose) / len(pose),
                    sum(point.y for point in pose) / len(pose),
                    sum(point.z for point in pose) / len(pose),
                )
                for pose in result.landmarks
            ]
            result.track_ids = self.tracker.update(centroids)
        return result

    def get_landmarks(self, result):
        return result.landmarks

    def get_bbox(self, result):
        if not result.detected or not result.landmarks:
            return None
        return [calculate_bbox(pose) for pose in result.landmarks]

    def get_action(self, result):
        # Action classification is intentionally separate from landmark
        # detection until action rules or a trained classifier are configured.
        return [PoseAction.UNKNOWN for _ in result.landmarks or []]

    def draw(self, image, result):
        return draw_pose_results(image, result, self.config)
