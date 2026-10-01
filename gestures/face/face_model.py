"""Face landmark model with normalized, backend-agnostic output."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gestures.core.base_model import BaseVisionModel
from gestures.core.result import VisionResult
from gestures.core.types import Landmark
from gestures.core.capabilities import LandmarkCapability, BBoxCapability, DrawingCapability
from gestures.core.enums import FaceExpression
from gestures.core.tracker import Tracker
from gestures.drawing.face_drawer import draw_face_results
from gestures.face.face_detector import MediaPipeFaceDetector
from gestures.face.face_utils import calculate_bbox

class ExpressionCapability:
    def get_expression(self, result):
        raise NotImplementedError

class FaceModel(BaseVisionModel, LandmarkCapability, BBoxCapability, ExpressionCapability, DrawingCapability):
    """Detect face landmarks from a supplied MediaPipe FaceLandmarker task file."""

    def __init__(
        self,
        config,
        model_path: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        if model_path is None:
            from gestures.models import get_model_loader
            model_path = get_model_loader().resolve("face")
        super().__init__(model_path=model_path, config=config, **kwargs)
        self.tracker = Tracker() if self.config.tracking else None

    def load_model(self):
        self.detector = MediaPipeFaceDetector(
            self.model_path,
            num_faces=self.kwargs.get("num_faces", self.config.max_objects),
            min_detection_confidence=self.kwargs.get("min_detection_confidence", self.config.confidence),
            min_presence_confidence=self.kwargs.get("min_presence_confidence", 0.5),
            min_tracking_confidence=self.kwargs.get("min_tracking_confidence", 0.5),
        )

    def detect(self, image):
        result = VisionResult()
        raw_result = self.detector.detect(image)
        if not raw_result.face_landmarks:
            if self.tracker is not None:
                self.tracker.update([])
            return result

        result.detected = True
        result.landmarks = [
            [Landmark(point.x, point.y, point.z) for point in face]
            for face in raw_result.face_landmarks
        ]
        if self.tracker is not None:
            centroids = [
                (
                    sum(point.x for point in face) / len(face),
                    sum(point.y for point in face) / len(face),
                    sum(point.z for point in face) / len(face),
                )
                for face in result.landmarks
            ]
            result.track_ids = self.tracker.update(centroids)
        return result

    def get_landmarks(self, result):
        return result.landmarks

    def get_bbox(self, result):
        if not result.detected or not result.landmarks:
            return None
        return [calculate_bbox(face) for face in result.landmarks]

    def get_expression(self, result):
        # Expression classification is intentionally separate from landmark
        # detection until a calibrated blendshape-to-expression mapping exists.
        return [FaceExpression.UNKNOWN for _ in result.landmarks or []]

    def draw(self, image, result):
        return draw_face_results(image, result, self.config)
