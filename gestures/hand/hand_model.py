"""Hand detection and gesture recognition model."""

from __future__ import annotations
from pathlib import Path
from typing import Any, TYPE_CHECKING, Sequence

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

from gestures.hand.hand_detector import MediaPipeHandDetector
from gestures.hand.hand_landmarks import extract_landmarks
from gestures.hand.hand_utils import calculate_bbox
from gestures.hand.hand_gesture import classify_hand_gesture
from gestures.drawing.hand_drawer import draw_hand_results

from gestures.core.logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    import numpy as np
    from gestures.core.config import VisionConfig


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
        **kwargs: Any,
    ) -> None:
        if model_path is None:
            from gestures.models import HAND_LANDMARKER
            model_path = HAND_LANDMARKER
        super().__init__(model_path=model_path, config=config, **kwargs)
        self.gesture_pack = gesture_pack
        self.classifier = classifier
        self.temporal_classifier = temporal_classifier
        self.drawing_style = drawing_style
        # Retain the original enum-based API alongside gesture packs.
        self.enabled_gestures = list(enabled_gestures) if enabled_gestures is not None else None
        
        from gestures.core.events import EventManager
        self.events = EventManager()
        self._active_gestures: dict[int, str] = {}  # track_id -> gesture_name
        from gestures.gesture.feature_extractor import FeatureExtractor
        # Temporal state must follow a hand's persistent ID, not MediaPipe's
        # frame-local detection order.
        self.feature_extractors: dict[int, FeatureExtractor] = {}
        self._generated_gestures: dict[str, Any] = {}

        from gestures.temporal.engine import TemporalGestureEngine
        self.temporal_engine = (
            TemporalGestureEngine(temporal_classifier, buffer_size=temporal_window)
            if temporal_classifier is not None
            else None
        )
        
        from gestures.core.tracker import Tracker
        self.tracker = (
            Tracker(max_distance=0.3, max_disappeared=15)
            if self.config.tracking
            else None
        )

    def load_model(self) -> None:
        logger.info(f"Loading HandModel from {self.model_path}")
        try:
            self.detector = MediaPipeHandDetector(
                model_path=self.model_path,
                num_hands=self.kwargs.get('num_hands', getattr(self.config, 'max_objects', 1)),
                min_detection_confidence=self.kwargs.get('min_detection_confidence', getattr(self.config, 'confidence', 0.5)),
                min_presence_confidence=self.kwargs.get('min_presence_confidence', 0.5),
                min_tracking_confidence=self.kwargs.get('min_tracking_confidence', 0.5),
            )
            logger.debug("HandModel loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load HandModel: {e}")
            from gestures.core.exceptions import ModelLoadError
            raise ModelLoadError(model_path=str(self.model_path), reason=str(e))

    def detect(self, image: np.ndarray, mp_image: Any = None) -> VisionResult:
        """Run detection and normalize all data into a self-contained VisionResult.

        The raw MediaPipe objects are converted into library-owned types
        (``Landmark``, ``str``, ``float``) so that nothing downstream
        ever touches framework internals.
        """
        result = VisionResult()

        if mp_image is not None:
            try:
                mp_result = self.detector.detect(image, mp_image=mp_image)
            except TypeError:
                mp_result = self.detector.detect(image)
        else:
            mp_result = self.detector.detect(image)



        if not mp_result.hand_landmarks:
            # Let the tracker age absent hands so stale IDs cannot be matched
            # indefinitely when a hand re-enters the frame.
            if self.tracker is not None:
                self.tracker.update([])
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
        if self.tracker is not None:
            result.track_ids = self.tracker.update(centroids)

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
        if not result.detected or not result.landmarks:
            self._cleanup_gestures(set())
            self._cleanup_feature_extractors(set())
            if self.temporal_engine is not None:
                self.temporal_engine.cleanup(set())
            return []

        from gestures.packs.hand._helpers import get_fingers_state
        from gestures.core.events import GestureState, GestureEvent

        gestures = []
        result.features = []
        current_ids = set()
        
        for i, hand in enumerate(result.landmarks):
            track_id = getattr(result, 'track_ids', None)
            track_id = track_id[i] if track_id and i < len(track_id) else i
            current_ids.add(track_id)
            
            # Extract features (spatial and temporal)
            from gestures.gesture.feature_extractor import FeatureExtractor
            extractor = self.feature_extractors.setdefault(track_id, FeatureExtractor())
            timestamp = getattr(result, "timestamp", None)
            try:
                features = extractor.extract(hand, timestamp=timestamp)
            except TypeError:
                features = extractor.extract(hand)
                
            result.features.append(features)
            
            gesture = None
            gesture_name = "UNKNOWN"
            
            # Priority 1: Formal Classifier Abstraction
            if self.classifier:
                classification = self.classifier.classify(features)
                gesture_name = classification.label
                gesture = self._gesture_for_label(gesture_name)
                    
            # Priority 2: Legacy Gesture Pack Detection
            elif self.gesture_pack:
                state = get_fingers_state(hand)
                gesture = self.gesture_pack.classify(hand, state)
                gesture_name = gesture.name

            # Priority 3: Backwards-compatible enum gesture selection.
            elif self.enabled_gestures is not None:
                gesture = classify_hand_gesture(hand, self.enabled_gestures)
                gesture_name = gesture.name

            # Dynamic gestures evaluate the sequence associated with this hand,
            # and take priority once a temporal rule/classifier recognizes one.
            if self.temporal_engine is not None:
                temporal_result = self.temporal_engine.update(track_id, features)
                if temporal_result.label != "UNKNOWN":
                    gesture_name = temporal_result.label
                    gesture = self._gesture_for_label(gesture_name)
                
            gestures.append(gesture)
            
            # State Machine & Event Triggers
            prev_gesture_name = self._active_gestures.get(track_id, "UNKNOWN")
            current_state = None
            
            if gesture_name != "UNKNOWN":
                if prev_gesture_name == "UNKNOWN":
                    current_state = GestureState.STARTED
                elif prev_gesture_name == gesture_name:
                    current_state = GestureState.ACTIVE
                else:
                    current_state = GestureState.CHANGED
            else:
                if prev_gesture_name != "UNKNOWN":
                    current_state = GestureState.ENDED
            
            if current_state:
                event_name = gesture_name if gesture_name != "UNKNOWN" else prev_gesture_name
                event = GestureEvent(track_id=track_id, gesture_name=event_name, state=current_state)
                self.events.emit(event)
                
                # Legacy on_detect backward compatibility
                if current_state in (GestureState.STARTED, GestureState.CHANGED):
                    on_detect = getattr(gesture, "on_detect", None)
                    if on_detect is not None:
                        try:
                            logger.info(f"Triggering on_detect for {gesture_name}")
                            on_detect()
                        except Exception as e:
                            logger.error(f"Error in on_detect trigger for {gesture_name}: {e}")
                            
            self._active_gestures[track_id] = gesture_name
            
        self._cleanup_gestures(current_ids)
        self._cleanup_feature_extractors(current_ids)
        if self.temporal_engine is not None:
            self.temporal_engine.cleanup(current_ids)
        return gestures

    def _gesture_for_label(self, label: str) -> Any:
        """Resolve a pack gesture or create a displayable classifier result."""
        if label == "UNKNOWN":
            from gestures.packs.base import UNKNOWN
            return UNKNOWN
        if self.gesture_pack is not None:
            packed_gesture = self.gesture_pack.get(label)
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

    def _cleanup_gestures(self, current_ids: set[int]) -> None:
        """Emits ENDED events for gestures that disappeared from the frame."""
        from gestures.core.events import GestureState, GestureEvent
        for tid in list(self._active_gestures.keys()):
            if tid not in current_ids:
                prev = self._active_gestures[tid]
                if prev != "UNKNOWN":
                    event = GestureEvent(track_id=tid, gesture_name=prev, state=GestureState.ENDED)
                    self.events.emit(event)
                del self._active_gestures[tid]

    def _cleanup_feature_extractors(self, current_ids: set[int]) -> None:
        """Discard temporal history for hands no longer visible."""
        for tid in list(self.feature_extractors):
            if tid not in current_ids:
                del self.feature_extractors[tid]

    def draw(self, image: np.ndarray, result: VisionResult, copy: bool = True) -> np.ndarray:
        return draw_hand_results(image, result, self.config, style=self.drawing_style, copy=copy)
