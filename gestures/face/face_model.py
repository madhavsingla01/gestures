"""Face landmark and expression recognition model."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TYPE_CHECKING
import numpy as np

from gestures.core.base_model import BaseVisionModel
from gestures.core.capabilities import (
    BBoxCapability,
    DrawingCapability,
    ExpressionCapability,
    GestureCapability,
    LandmarkCapability,
)
from gestures.core.enums import FaceExpression
from gestures.core.events import EventManager, GestureEventTracker
from gestures.core.exceptions import ModelLoadError
from gestures.core.logger import get_logger
from gestures.core.result import VisionResult
from gestures.core.tracker import Tracker
from gestures.core.types import BBox, Landmark
from gestures.drawing.common import invoke_renderer
from gestures.drawing.face_drawer import draw_face_results
from gestures.face.face_detector import MediaPipeFaceDetector
from gestures.face.face_gestures import classify_face_expression
from gestures.face.face_landmarks import FaceLandmarks, extract_landmarks
from gestures.face.face_utils import calculate_bbox

if TYPE_CHECKING:
    from gestures.core.config import VisionConfig
    from gestures.core.protocols import (
        DetectorProtocol,
        EventBusProtocol,
        RendererProtocol,
        TrackerProtocol,
    )

logger = get_logger(__name__)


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
    supports_temporal = False
    supports_multi_object = True
    supports_annotation = True

    def __init__(
        self,
        config: VisionConfig,
        model_path: str | Path | None = None,
        enabled_expressions: Sequence[FaceExpression] | None = None,
        drawing_style: Any = None,
        *,
        detector: DetectorProtocol | None = None,
        tracker: TrackerProtocol | None = None,
        events: EventBusProtocol | None = None,
        renderer: RendererProtocol | Callable[..., np.ndarray] | None = None,
        event_tracker: GestureEventTracker | None = None,
        **kwargs: Any,
    ) -> None:
        if model_path is None:
            try:
                from gestures.models import FACE_LANDMARKER
                model_path = FACE_LANDMARKER
            except Exception:
                from gestures.models import get_model_loader
                model_path = get_model_loader().resolve("face")

        self._injected_detector = detector
        super().__init__(model_path=model_path, config=config, **kwargs)
        self.enabled_expressions = list(enabled_expressions) if enabled_expressions is not None else None
        self.drawing_style = drawing_style
        self.renderer = renderer

        self.events = events if events is not None else EventManager()
        self._active_expressions: dict[int, str] = {}  # track_id -> expression_name
        self._custom_event_tracker = event_tracker is not None
        self._event_tracker = (
            event_tracker
            if event_tracker is not None
            else GestureEventTracker(
                self.events,
                active_states=self._active_expressions,
                ignore_unknown=False,
                emit_started_on_change=True,
            )
        )

        self.tracker = (
            tracker
            if tracker is not None
            else (
                Tracker(max_distance=0.35, max_disappeared=15)
                if getattr(self.config, "tracking", False)
                else None
            )
        )

    def load_model(self) -> None:
        """Initialize the underlying MediaPipeFaceDetector."""
        if getattr(self, "_injected_detector", None) is not None:
            self.detector = self._injected_detector
            return
        model_path = getattr(self, "model_path", None)
        if model_path is None:
            raise ModelLoadError(model_path="", reason="Face model_path is required when no detector is injected.")
        config = getattr(self, "config", None)
        kwargs = getattr(self, "kwargs", {})
        logger.info(f"Loading FaceModel from {model_path}")
        try:
            self.detector = MediaPipeFaceDetector(
                model_path,
                num_faces=kwargs.get("num_faces", getattr(config, "max_objects", 1)),
                min_detection_confidence=kwargs.get(
                    "min_detection_confidence",
                    getattr(config, "confidence", 0.5),
                ),
                min_presence_confidence=kwargs.get("min_presence_confidence", 0.5),
                min_tracking_confidence=kwargs.get("min_tracking_confidence", 0.5),
            )
            logger.debug("FaceModel loaded successfully.")
        except ModelLoadError:
            raise
        except Exception as error:
            logger.error(f"Failed to load FaceModel: {error}")
            raise ModelLoadError(model_path=str(model_path), reason=str(error)) from error

    def detect(self, image: np.ndarray, mp_image: Any = None) -> VisionResult:
        """Run face detection and normalize all output into a VisionResult."""
        result = VisionResult()

        detector = getattr(self, "detector", None)
        if detector is None:
            return result

        if mp_image is not None:
            try:
                raw_result = detector.detect(image, mp_image=mp_image)
            except TypeError:
                raw_result = detector.detect(image)
        else:
            raw_result = detector.detect(image)

        tracker = getattr(self, "tracker", None)

        if not raw_result.face_landmarks:
            if tracker is not None:
                tracker.update([])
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
        if tracker is not None:
            # Use nose tip (index 1) as stable anchor coordinate
            centroids = [
                (face.nose_tip.x, face.nose_tip.y, face.nose_tip.z)
                for face in result.landmarks
            ]
            result.track_ids = tracker.update(centroids)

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
        event_tracker = self._get_event_tracker()

        for index, face_landmarks in enumerate(result.landmarks):
            track_id = (
                result.track_ids[index]
                if result.track_ids and index < len(result.track_ids)
                else index
            )
            active_track_ids.add(track_id)

            raw_blendshapes = (
                result.blendshapes[index]
                if result.blendshapes and index < len(result.blendshapes)
                else None
            )
            blendshapes = raw_blendshapes or None

            expression = classify_face_expression(
                face_landmarks,
                blendshapes=blendshapes,
                enabled_expressions=getattr(self, "enabled_expressions", None),
            )
            expressions.append(expression)

            expr_name = expression.name
            prev_expr = event_tracker.active_states.get(track_id)
            change_data = (
                {"previous": prev_expr, "new": expr_name}
                if prev_expr is not None and prev_expr != expr_name
                else None
            )
            event_tracker.update(
                track_id,
                expr_name,
                data={"expression": expression, "blendshapes": blendshapes},
                change_data=change_data,
            )

        # Cleanup lost faces
        self._cleanup_expressions(active_track_ids)
        return expressions

    def get_expression(self, result: VisionResult) -> list[FaceExpression]:
        """Ergonomic alias for :meth:`get_gesture`."""
        return self.get_gesture(result)

    def _get_event_tracker(self) -> GestureEventTracker:
        events = getattr(self, "events", None)
        if events is None:
            events = EventManager()
            self.events = events
        active_expressions = getattr(self, "_active_expressions", None)
        if active_expressions is None:
            active_expressions = {}
            self._active_expressions = active_expressions
        tracker = getattr(self, "_event_tracker", None)
        if tracker is None:
            tracker = GestureEventTracker(
                events,
                active_states=active_expressions,
                ignore_unknown=False,
                emit_started_on_change=True,
            )
            self._event_tracker = tracker
        elif not getattr(self, "_custom_event_tracker", False):
            tracker.events = events
            tracker.active_states = active_expressions
        return tracker

    def _cleanup_expressions(self, active_track_ids: set[int]) -> None:
        """Fire ENDED events for faces no longer detected in the frame."""
        self._get_event_tracker().cleanup(active_track_ids)

    def _on_close(self) -> None:
        tracker = getattr(self, "_event_tracker", None)
        clear_fn = getattr(tracker, "clear", None)
        if callable(clear_fn):
            clear_fn()

    def draw(self, image: np.ndarray, result: VisionResult, copy: bool = True) -> np.ndarray:
        """Render face annotations, bounding boxes, and expressions onto the frame."""
        config = getattr(self, "config", None)
        if config is None:
            from gestures.core.config import VisionConfig
            config = VisionConfig()
        style = getattr(self, "drawing_style", None)
        renderer = getattr(self, "renderer", None)
        if renderer is not None:
            return invoke_renderer(renderer, image, result, config, style=style, copy=copy, prefer_drawing_style=True)
        return draw_face_results(image, result, config, drawing_style=style, copy=copy)


__all__ = ["FaceModel"]
