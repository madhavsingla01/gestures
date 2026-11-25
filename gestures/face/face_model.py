"""Face landmark and expression recognition model."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Sequence, TYPE_CHECKING
import numpy as np

from gestures.core.base_model import BaseVisionModel
from gestures.core.capabilities import (
    BBoxCapability,
    DrawingCapability,
    GestureCapability,
    LandmarkCapability,
)
from gestures.core.enums import FaceExpression
from gestures.core.events import EventManager, GestureEvent, GestureState
from gestures.core.exceptions import ModelLoadError
from gestures.core.logger import get_logger
from gestures.core.result import VisionResult
from gestures.core.tracker import Tracker
from gestures.core.types import BBox, Landmark
from gestures.drawing.face_drawer import draw_face_results
from gestures.face.face_detector import MediaPipeFaceDetector
from gestures.face.face_gestures import classify_face_expression
from gestures.face.face_landmarks import FaceLandmarks, extract_landmarks
from gestures.face.face_utils import calculate_bbox

if TYPE_CHECKING:
    from gestures.core.config import VisionConfig

logger = get_logger(__name__)


class ExpressionCapability:
    """Capability mixin for facial expression recognition."""

    def get_expression(self, result: VisionResult) -> list[FaceExpression]:
        raise NotImplementedError


class FaceModel(
    BaseVisionModel,
    LandmarkCapability,
    BBoxCapability,
    GestureCapability,
    ExpressionCapability,
    DrawingCapability,
):
    """Face detection, 3D landmark extraction, and expression recognition model.

    Wraps the MediaPipe FaceLandmarker, normalizing all outputs into library-owned types
    (:class:`FaceLandmarks`, :class:`BBox`, :class:`FaceExpression`, ARKit blendshapes dicts).

    Features:
        - 468/478 3D landmark mesh with semantic property accessors (.nose_tip, .left_eye_top, etc.)
        - ARKit facial blendshape scores (smile, blink, jawOpen, frown, etc.)
        - Expression classification (SMILE, SURPRISE, SAD, BLINK, WINK_LEFT, WINK_RIGHT, NEUTRAL)
        - EventManager lifecycle transitions (STARTED, ACTIVE, CHANGED, ENDED)
        - Cross-frame tracking with persistent track IDs
    """

    task_name = "face"
    backend_name = "mediapipe"
    supports_landmarks = True
    supports_tracking = True
    supports_gestures = True
    supports_multi_object = True
    supports_annotation = True

    def __init__(
        self,
        config: VisionConfig,
        model_path: str | Path | None = None,
        enabled_expressions: Sequence[FaceExpression] | None = None,
        drawing_style: Any = None,
        **kwargs: Any,
    ) -> None:
        if model_path is None:
            try:
                from gestures.models import FACE_LANDMARKER
                model_path = FACE_LANDMARKER
            except Exception:
                from gestures.models import get_model_loader
                model_path = get_model_loader().resolve("face")

        super().__init__(model_path=model_path, config=config, **kwargs)
        self.enabled_expressions = list(enabled_expressions) if enabled_expressions is not None else None
        self.drawing_style = drawing_style

        self.events = EventManager()
        self._active_expressions: dict[int, str] = {}  # track_id -> expression_name

        self.tracker = (
            Tracker(max_distance=0.35, max_disappeared=15)
            if getattr(self.config, "tracking", False)
            else None
        )

    def load_model(self) -> None:
        """Initialize the underlying MediaPipeFaceDetector."""
        logger.info(f"Loading FaceModel from {self.model_path}")
        try:
            self.detector = MediaPipeFaceDetector(
                self.model_path,
                num_faces=self.kwargs.get("num_faces", getattr(self.config, "max_objects", 1)),
                min_detection_confidence=self.kwargs.get(
                    "min_detection_confidence",
                    getattr(self.config, "confidence", 0.5),
                ),
                min_presence_confidence=self.kwargs.get("min_presence_confidence", 0.5),
                min_tracking_confidence=self.kwargs.get("min_tracking_confidence", 0.5),
            )
            logger.debug("FaceModel loaded successfully.")
        except Exception as error:
            logger.error(f"Failed to load FaceModel: {error}")
            raise ModelLoadError(model_path=str(self.model_path), reason=str(error)) from error

    def detect(self, image: np.ndarray, mp_image: Any = None) -> VisionResult:
        """Run face detection and normalize all output into a VisionResult."""
        result = VisionResult()

        if self.detector is None:
            return result

        if mp_image is not None:
            try:
                raw_result = self.detector.detect(image, mp_image=mp_image)
            except TypeError:
                raw_result = self.detector.detect(image)
        else:
            raw_result = self.detector.detect(image)



        if not raw_result.face_landmarks:
            if self.tracker is not None:
                self.tracker.update([])
            self._cleanup_expressions(set())
            return result

        result.detected = True

        # Normalize landmarks: MediaPipe NormalizedLandmark -> gestures.FaceLandmarks
        result.landmarks = [
            FaceLandmarks(Landmark(x=point.x, y=point.y, z=point.z) for point in face)
            for face in raw_result.face_landmarks
        ]

        # Normalize blendshapes: MediaPipe categories -> dict[str, float]
        result.blendshapes = []
        if getattr(raw_result, "face_blendshapes", None):
            for blendshape_list in raw_result.face_blendshapes:
                face_dict = {cat.category_name: float(cat.score) for cat in blendshape_list}
                result.blendshapes.append(face_dict)
        else:
            result.blendshapes = [{} for _ in result.landmarks]

        # Consistent tracking across frames
        if self.tracker is not None:
            # Use nose tip (index 1) as stable anchor coordinate
            centroids = [
                (face.nose_tip.x, face.nose_tip.y, face.nose_tip.z)
                for face in result.landmarks
            ]
            result.track_ids = self.tracker.update(centroids)

        return result

    def get_landmarks(self, result: VisionResult) -> list[list[tuple[float, float, float]]] | None:
        """Return face landmarks as plain (x, y, z) tuples."""
        if not result.detected or not result.landmarks:
            return None
        return [extract_landmarks(face) for face in result.landmarks]

    def get_bbox(self, result: VisionResult) -> list[BBox] | None:
        """Calculate bounding boxes enclosing each detected face."""
        if not result.detected or not result.landmarks:
            return None
        return [calculate_bbox(face) for face in result.landmarks]

    def get_gesture(self, result: VisionResult) -> list[FaceExpression]:
        """Classify facial expressions and manage lifecycle transition events."""
        if not result.detected or not result.landmarks:
            self._cleanup_expressions(set())
            return []

        active_track_ids: set[int] = set()
        expressions: list[FaceExpression] = []

        for index, face_landmarks in enumerate(result.landmarks):
            track_id = (
                result.track_ids[index]
                if result.track_ids and index < len(result.track_ids)
                else index
            )
            active_track_ids.add(track_id)

            blendshapes = (
                result.blendshapes[index]
                if result.blendshapes and index < len(result.blendshapes)
                else None
            )

            expression = classify_face_expression(
                face_landmarks,
                blendshapes=blendshapes,
                enabled_expressions=self.enabled_expressions,
            )
            expressions.append(expression)

            # Fire events through EventManager
            expr_name = expression.name
            prev_expr = self._active_expressions.get(track_id)

            if prev_expr is None:
                # Face just appeared
                self._active_expressions[track_id] = expr_name
                self.events.emit(
                    GestureEvent(
                        gesture_name=expr_name,
                        state=GestureState.STARTED,
                        track_id=track_id,
                        timestamp=time.time(),
                        data={"expression": expression, "blendshapes": blendshapes},
                    )
                )
            elif prev_expr != expr_name:
                # Expression changed
                self.events.emit(
                    GestureEvent(
                        gesture_name=prev_expr,
                        state=GestureState.CHANGED,
                        track_id=track_id,
                        timestamp=time.time(),
                        data={"previous": prev_expr, "new": expr_name},
                    )
                )
                self._active_expressions[track_id] = expr_name
                self.events.emit(
                    GestureEvent(
                        gesture_name=expr_name,
                        state=GestureState.STARTED,
                        track_id=track_id,
                        timestamp=time.time(),
                        data={"expression": expression, "blendshapes": blendshapes},
                    )
                )
            else:
                # Continuing active expression
                self.events.emit(
                    GestureEvent(
                        gesture_name=expr_name,
                        state=GestureState.ACTIVE,
                        track_id=track_id,
                        timestamp=time.time(),
                        data={"expression": expression, "blendshapes": blendshapes},
                    )
                )

        # Cleanup lost faces
        self._cleanup_expressions(active_track_ids)
        return expressions

    def get_expression(self, result: VisionResult) -> list[FaceExpression]:
        """Ergonomic alias for :meth:`get_gesture`."""
        return self.get_gesture(result)

    def _cleanup_expressions(self, active_track_ids: set[int]) -> None:
        """Fire ENDED events for faces no longer detected in the frame."""
        for stale_id in list(self._active_expressions.keys()):
            if stale_id not in active_track_ids:
                ended_name = self._active_expressions.pop(stale_id)
                self.events.emit(
                    GestureEvent(
                        gesture_name=ended_name,
                        state=GestureState.ENDED,
                        track_id=stale_id,
                        timestamp=time.time(),
                    )
                )

    def draw(self, image: np.ndarray, result: VisionResult, copy: bool = True) -> np.ndarray:
        """Render face annotations, bounding boxes, and expressions onto the frame."""
        return draw_face_results(image, result, self.config, drawing_style=self.drawing_style, copy=copy)
