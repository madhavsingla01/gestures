"""Hand detection and gesture recognition model."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TYPE_CHECKING

from gestures.core.base_model import BaseVisionModel
from gestures.core.result import VisionResult
from gestures.core.types import Landmark, BBox
from gestures.core.capabilities import (
    LandmarkCapability,
    BBoxCapability,
    GestureCapability,
    DrawingCapability,
)
from gestures.core.enums import HandGesture
from gestures.core.events import EventManager, GestureEventTracker, GestureState
from gestures.core.exceptions import ModelLoadError

from gestures.hand.hand_detector import MediaPipeHandDetector
from gestures.hand.hand_landmarks import extract_landmarks
from gestures.hand.hand_utils import calculate_bbox
from gestures.hand.hand_gesture import classify_hand_gesture
from gestures.drawing.common import invoke_renderer
from gestures.drawing.hand_drawer import draw_hand_results

from gestures.core.logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    import numpy as np
    from gestures.core.config import VisionConfig
    from gestures.core.protocols import (
        DetectorProtocol,
        EventBusProtocol,
        RendererProtocol,
        TrackerProtocol,
    )


class HandModel(BaseVisionModel, LandmarkCapability, BBoxCapability, GestureCapability, DrawingCapability):
    """Hand detection and gesture recognition model.

    Uses MediaPipe HandLandmarker under the hood, but exposes only
    normalized, backend-agnostic data through ``VisionResult``.

    If no ``model_path`` is provided, the bundled ``hand_landmarker.task``
    shipped with the library is used automatically.

    Examples::

        # Uses bundled model — zero setup
        model = HandModel(config=VisionConfig(landmark=True))

        # Uses a custom model file
        model = HandModel(config=VisionConfig(), model_path="path/to/model.task")
    """

    task_name = "hand"
    backend_name = "mediapipe"
    supports_landmarks = True
    supports_tracking = True
    supports_gestures = True
    supports_temporal = True
    supports_multi_object = True
    supports_annotation = True

    def __init__(
        self,
        config: VisionConfig,
        model_path: str | Path | None = None,
        gesture_pack: Any = None,
        classifier: Any = None,
        temporal_classifier: Any = None,
        temporal_window: int = 30,
        drawing_style: Any = None,
        enabled_gestures: Sequence[HandGesture] | None = None,
        *,
        detector: DetectorProtocol | None = None,
        tracker: TrackerProtocol | None = None,
        events: EventBusProtocol | None = None,
        renderer: RendererProtocol | Callable[..., np.ndarray] | None = None,
        event_tracker: GestureEventTracker | None = None,
        feature_extractor_factory: Callable[[], Any] | None = None,
        temporal_engine: Any = None,
        **kwargs: Any,
    ) -> None:
        if model_path is None:
            from gestures.models import HAND_LANDMARKER
            model_path = HAND_LANDMARKER
        self._injected_detector = detector
        super().__init__(model_path=model_path, config=config, **kwargs)
        self.gesture_pack = gesture_pack
        self.classifier = classifier
        self.temporal_classifier = temporal_classifier
        self.drawing_style = drawing_style
        self.renderer = renderer
        self.feature_extractor_factory = feature_extractor_factory
        # Retain the original enum-based API alongside gesture packs.
        self.enabled_gestures = list(enabled_gestures) if enabled_gestures is not None else None

        self.events = events if events is not None else EventManager()
        self._active_gestures: dict[int, str] = {}  # track_id -> gesture_name
        self._custom_event_tracker = event_tracker is not None
        self._event_tracker = (
            event_tracker
            if event_tracker is not None
            else GestureEventTracker(
                self.events,
                active_states=self._active_gestures,
                ignore_unknown=True,
                emit_started_on_change=False,
            )
        )
        # Temporal state must follow a hand's persistent ID, not MediaPipe's
        # frame-local detection order.
        self.feature_extractors: dict[int, Any] = {}
        self._generated_gestures: dict[str, Any] = {}

        if temporal_engine is not None:
            self.temporal_engine = temporal_engine
        elif temporal_classifier is not None:
            from gestures.temporal.engine import TemporalGestureEngine
            self.temporal_engine = TemporalGestureEngine(temporal_classifier, buffer_size=temporal_window)
        else:
            self.temporal_engine = None

        if tracker is not None:
            self.tracker = tracker
        elif getattr(self.config, "tracking", False):
            from gestures.core.tracker import Tracker
            self.tracker = Tracker(max_distance=0.3, max_disappeared=15)
        else:
            self.tracker = None

    def load_model(self) -> None:
        if getattr(self, "_injected_detector", None) is not None:
            self.detector = self._injected_detector
            return
        model_path = getattr(self, "model_path", None)
        if model_path is None:
            raise ModelLoadError(model_path="", reason="Hand model_path is required when no detector is injected.")
        config = getattr(self, "config", None)
        kwargs = getattr(self, "kwargs", {})
        logger.info(f"Loading HandModel from {model_path}")
        try:
            self.detector = MediaPipeHandDetector(
                model_path=model_path,
                num_hands=kwargs.get('num_hands', getattr(config, 'max_objects', 1)),
                min_detection_confidence=kwargs.get('min_detection_confidence', getattr(config, 'confidence', 0.5)),
                min_presence_confidence=kwargs.get('min_presence_confidence', 0.5),
                min_tracking_confidence=kwargs.get('min_tracking_confidence', 0.5),
            )
            logger.debug("HandModel loaded successfully.")
        except ModelLoadError:
            raise
        except Exception as e:
            logger.error(f"Failed to load HandModel: {e}")
            raise ModelLoadError(model_path=str(model_path), reason=str(e)) from e

    def detect(self, image: np.ndarray, mp_image: Any = None) -> VisionResult:
        """Run detection and normalize all data into a self-contained VisionResult.

        The raw MediaPipe objects are converted into library-owned types
        (``Landmark``, ``str``, ``float``) so that nothing downstream
        ever touches framework internals.
        """
        result = VisionResult()

        detector = getattr(self, "detector", None)
        if detector is None:
            return result

        if mp_image is not None:
            try:
                mp_result = detector.detect(image, mp_image=mp_image)
            except TypeError:
                mp_result = detector.detect(image)
        else:
            mp_result = detector.detect(image)

        tracker = getattr(self, "tracker", None)

        if not mp_result.hand_landmarks:
            # Let the tracker age absent hands so stale IDs cannot be matched
            # indefinitely when a hand re-enters the frame.
            if tracker is not None:
                tracker.update([])
            return result

        result.detected = True

        from gestures.hand.hand_landmarks import HandLandmarks

        # Normalize landmarks: MediaPipe NormalizedLandmark → gestures.Landmark
        result.landmarks = [
            HandLandmarks(Landmark(x=point.x, y=point.y, z=point.z) for point in hand)
            for hand in mp_result.hand_landmarks
        ]

        # Normalize handedness
        result.handedness = []
        for hand_info in mp_result.handedness:
            if hand_info:
                result.handedness.append(hand_info[0].category_name)
            else:
                result.handedness.append("Unknown")

        # Track objects across frames
        centroids = []
        for hand in result.landmarks:
            # We use the wrist (index 0) as a stable point for centroid tracking
            centroids.append((hand.wrist.x, hand.wrist.y, hand.wrist.z))
        if tracker is not None:
            result.track_ids = tracker.update(centroids)

        return result

    def get_landmarks(self, result: VisionResult) -> list[list[tuple[float, float, float]]] | None:
        """Return landmarks as plain (x, y, z) tuples for downstream consumption."""
        if not result.detected or not result.landmarks:
            return None
        return [extract_landmarks(hand) for hand in result.landmarks]

    def get_bbox(self, result: VisionResult) -> list[BBox] | None:
        if not result.detected or not result.landmarks:
            return None
        return [calculate_bbox(hand) for hand in result.landmarks]

    def get_gesture(self, result: VisionResult) -> list[Any]:
        temporal_engine = getattr(self, "temporal_engine", None)
        if not result.detected or not result.landmarks:
            self._cleanup_gestures(set())
            self._cleanup_feature_extractors(set())
            if temporal_engine is not None:
                cleanup = getattr(temporal_engine, "cleanup", None)
                if callable(cleanup):
                    cleanup(set())
            return []

        from gestures.hand.hand_geometry import get_fingers_state

        gestures = []
        result.features = []
        current_ids = set()
        event_tracker = self._get_event_tracker()

        feature_extractors = getattr(self, "feature_extractors", None)
        if feature_extractors is None:
            feature_extractors = {}
            self.feature_extractors = feature_extractors

        classifier = getattr(self, "classifier", None)
        gesture_pack = getattr(self, "gesture_pack", None)
        enabled_gestures = getattr(self, "enabled_gestures", None)

        for i, hand in enumerate(result.landmarks):
            track_id = getattr(result, 'track_ids', None)
            track_id = track_id[i] if track_id and i < len(track_id) else i
            current_ids.add(track_id)

            # Extract features (spatial and temporal)
            if track_id not in feature_extractors:
                factory = getattr(self, "feature_extractor_factory", None)
                if factory is not None:
                    feature_extractors[track_id] = factory()
                else:
                    from gestures.gesture.feature_extractor import FeatureExtractor
                    feature_extractors[track_id] = FeatureExtractor()
            extractor = feature_extractors[track_id]
            timestamp = getattr(result, "timestamp", None)
            try:
                features = extractor.extract(hand, timestamp=timestamp)
            except TypeError:
                features = extractor.extract(hand)

            result.features.append(features)

            gesture = None
            gesture_name = "UNKNOWN"

            # Priority 1: Formal Classifier Abstraction
            if classifier:
                classification = classifier.classify(features)
                gesture_name = classification.label
                gesture = self._gesture_for_label(gesture_name)

            # Priority 2: Legacy Gesture Pack Detection
            elif gesture_pack:
                state = get_fingers_state(hand)
                gesture = gesture_pack.classify(hand, state)
                gesture_name = gesture.name

            # Priority 3: Backwards-compatible enum gesture selection.
            elif enabled_gestures is not None:
                gesture = classify_hand_gesture(hand, enabled_gestures)
                gesture_name = gesture.name

            # Dynamic gestures evaluate the sequence associated with this hand,
            # and take priority once a temporal rule/classifier recognizes one.
            if temporal_engine is not None:
                temporal_result = temporal_engine.update(track_id, features)
                if temporal_result.label != "UNKNOWN":
                    gesture_name = temporal_result.label
                    gesture = self._gesture_for_label(gesture_name)

            gestures.append(gesture)

            current_state = event_tracker.update(track_id, gesture_name)
            if current_state in (GestureState.STARTED, GestureState.CHANGED):
                on_detect = getattr(gesture, "on_detect", None)
                if on_detect is not None:
                    try:
                        logger.info(f"Triggering on_detect for {gesture_name}")
                        on_detect()
                    except Exception as e:
                        logger.error(f"Error in on_detect trigger for {gesture_name}: {e}")

        self._cleanup_gestures(current_ids)
        self._cleanup_feature_extractors(current_ids)
        if temporal_engine is not None:
            cleanup = getattr(temporal_engine, "cleanup", None)
            if callable(cleanup):
                cleanup(current_ids)
        return gestures

    def _gesture_for_label(self, label: str) -> Any:
        """Resolve a pack gesture or create a displayable classifier result."""
        if label == "UNKNOWN":
            from gestures.packs.base import UNKNOWN
            return UNKNOWN
        gesture_pack = getattr(self, "gesture_pack", None)
        if gesture_pack is not None:
            packed_gesture = gesture_pack.get(label)
            if packed_gesture is not None:
                return packed_gesture

        # Classifier labels should still be visible in VisionResult and usable
        # by the event system even when the user has not made a matching pack.
        generated_gestures = getattr(self, "_generated_gestures", None)
        if generated_gestures is None:
            generated_gestures = {}
            self._generated_gestures = generated_gestures
        if label not in generated_gestures:
            from gestures.packs.base import GestureDefinition
            generated_gestures[label] = GestureDefinition(
                name=label,
                detect=lambda _landmarks, _finger_state: False,
                category="classifier",
            )
        return generated_gestures[label]

    def _get_event_tracker(self) -> GestureEventTracker:
        events = getattr(self, "events", None)
        if events is None:
            events = EventManager()
            self.events = events
        active_gestures = getattr(self, "_active_gestures", None)
        if active_gestures is None:
            active_gestures = {}
            self._active_gestures = active_gestures
        tracker = getattr(self, "_event_tracker", None)
        if tracker is None:
            tracker = GestureEventTracker(
                events,
                active_states=active_gestures,
                ignore_unknown=True,
                emit_started_on_change=False,
            )
            self._event_tracker = tracker
        elif not getattr(self, "_custom_event_tracker", False):
            tracker.events = events
            tracker.active_states = active_gestures
        return tracker

    def _cleanup_gestures(self, current_ids: set[int]) -> None:
        """Emits ENDED events for gestures that disappeared from the frame."""
        self._get_event_tracker().cleanup(current_ids)

    def _cleanup_feature_extractors(self, current_ids: set[int]) -> None:
        """Discard temporal history for hands no longer visible."""
        feature_extractors = getattr(self, "feature_extractors", None)
        if not feature_extractors:
            return
        for tid in list(feature_extractors):
            if tid not in current_ids:
                del feature_extractors[tid]

    def _on_close(self) -> None:
        tracker = getattr(self, "_event_tracker", None)
        clear_fn = getattr(tracker, "clear", None)
        if callable(clear_fn):
            clear_fn()

    def draw(self, image: np.ndarray, result: VisionResult, copy: bool = True) -> np.ndarray:
        config = getattr(self, "config", None)
        if config is None:
            from gestures.core.config import VisionConfig
            config = VisionConfig()
        style = getattr(self, "drawing_style", None)
        renderer = getattr(self, "renderer", None)
        if renderer is not None:
            return invoke_renderer(renderer, image, result, config, style=style, copy=copy)
        return draw_hand_results(image, result, config, style=style, copy=copy)


__all__ = ["HandModel"]
