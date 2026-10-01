"""Regression tests for HandModel state management without a camera or MediaPipe model."""

from types import SimpleNamespace

from gestures.core.enums import HandGesture
from gestures.core.events import EventManager
from gestures.core.result import VisionResult
from gestures.core.tracker import Tracker
from gestures.core.types import Landmark
from gestures.gesture.classifier import ClassificationResult
from gestures.gesture.feature_extractor import Features
from gestures.hand.hand_landmarks import HandLandmarks
from gestures.hand.hand_model import HandModel
from gestures.packs.base import GestureDefinition, GesturePack
from gestures.temporal import RuleBasedTemporalClassifier, TemporalGestureEngine


def _hand(x: float = 0.5) -> HandLandmarks:
    """Return a minimal, valid 21-point hand with all fingers closed."""
    return HandLandmarks(Landmark(x, 0.5) for _ in range(21))


def _bare_model(**attributes):
    """Build a HandModel shell without loading the MediaPipe task file."""
    model = object.__new__(HandModel)
    model.events = EventManager()
    model._active_gestures = {}
    model.feature_extractors = {}
    model.classifier = None
    model.temporal_engine = None
    model.gesture_pack = None
    model.enabled_gestures = None
    for name, value in attributes.items():
        setattr(model, name, value)
    return model


def test_legacy_enabled_gestures_is_classified():
    model = _bare_model(enabled_gestures=[HandGesture.CLOSED_FIST])
    result = VisionResult(
        detected=True,
        landmarks=[_hand()],
        track_ids=[1],
    )

    gestures = model.get_gesture(result)

    assert gestures == [HandGesture.CLOSED_FIST]


def test_feature_extractors_follow_track_ids_when_detection_order_changes():
    calls = []

    class Extractor:
        def __init__(self, track_id):
            self.track_id = track_id

        def extract(self, landmarks):
            calls.append((self.track_id, landmarks.wrist.x))
            return Features()

    class Classifier:
        def classify(self, features):
            return ClassificationResult("KNOWN", 1.0)

    pack = GesturePack("test", [GestureDefinition("KNOWN", lambda _lm, _fs: True)])
    model = _bare_model(
        classifier=Classifier(),
        gesture_pack=pack,
        feature_extractors={11: Extractor(11), 22: Extractor(22)},
    )

    result = VisionResult(
        detected=True,
        landmarks=[_hand(0.8), _hand(0.2)],
        track_ids=[22, 11],
    )
    model.get_gesture(result)

    assert calls == [(22, 0.8), (11, 0.2)]


def test_absent_detection_advances_tracker_state():
    tracker = Tracker(max_disappeared=1)
    tracker.update([(0.5, 0.5, 0.0)])
    detector = SimpleNamespace(detect=lambda _image: SimpleNamespace(hand_landmarks=[]))
    model = _bare_model(detector=detector, tracker=tracker)

    result = model.detect(image=None)

    assert not result.detected
    assert tracker.objects == {}


def test_temporal_classification_flows_through_hand_model():
    dynamic_gesture = GestureDefinition("DYNAMIC", lambda _lm, _fs: False)
    temporal_classifier = RuleBasedTemporalClassifier(
        {"DYNAMIC": lambda sequence: len(sequence) >= 2},
        min_frames=2,
    )
    model = _bare_model(
        gesture_pack=GesturePack("dynamic", [dynamic_gesture]),
        temporal_engine=TemporalGestureEngine(temporal_classifier, buffer_size=4),
    )

    first = VisionResult(detected=True, landmarks=[_hand(0.2)], track_ids=[1])
    second = VisionResult(detected=True, landmarks=[_hand(0.3)], track_ids=[1])

    assert model.get_gesture(first)[0].name == "UNKNOWN"
    assert model.get_gesture(second) == [dynamic_gesture]
