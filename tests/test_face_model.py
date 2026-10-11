"""Unit and regression tests for FaceModel, FaceLandmarks, and expression recognition."""

import numpy as np

from gestures.core.config import VisionConfig
from gestures.core.enums import FaceExpression
from gestures.core.events import EventManager, GestureState
from gestures.core.result import VisionResult
from gestures.core.tracker import Tracker
from gestures.core.types import Landmark
from gestures.drawing.face_drawer import draw_face_results
from gestures.face.face_gestures import (
    classify_face_expression,
    is_blink,
    is_neutral,
    is_sad,
    is_smile,
    is_surprise,
    is_wink_left,
    is_wink_right,
)
from gestures.face.face_landmarks import FaceLandmarks, extract_landmarks
from gestures.face.face_model import FaceModel
from gestures.face.face_utils import calculate_bbox, calculate_face_center, estimate_head_pose
from gestures.registry import model_registry
from gestures.vision import Vision


def _create_synthetic_face(mar: float = 0.1, ear: float = 0.25, smile_bias: float = 0.0) -> FaceLandmarks:
    """Create a valid synthetic 468-point FaceLandmarks object with customizable geometry."""
    points = [Landmark(0.5, 0.5, 0.0) for _ in range(478)]

    # Nose
    points[1] = Landmark(0.5, 0.5, -0.05)   # nose_tip
    points[168] = Landmark(0.5, 0.4, -0.02) # nose_top
    points[2] = Landmark(0.5, 0.55, -0.02)  # nose_bottom

    # Forehead & chin
    points[10] = Landmark(0.5, 0.2, 0.0)    # forehead
    points[152] = Landmark(0.5, 0.8, 0.0)   # chin

    # Cheeks
    points[234] = Landmark(0.3, 0.5, 0.0)   # right_cheek
    points[454] = Landmark(0.7, 0.5, 0.0)   # left_cheek

    # Mouth corners & lips
    mouth_y = 0.65 - smile_bias
    points[61] = Landmark(0.4, mouth_y, 0.0)  # mouth_right
    points[291] = Landmark(0.6, mouth_y, 0.0) # mouth_left
    points[0] = Landmark(0.5, 0.63, 0.0)      # upper_lip
    points[17] = Landmark(0.5, 0.67, 0.0)     # lower_lip
    points[13] = Landmark(0.5, 0.65 - (mar * 0.1), 0.0) # upper_lip_inner
    points[14] = Landmark(0.5, 0.65 + (mar * 0.1), 0.0) # lower_lip_inner

    # Left eye
    points[263] = Landmark(0.65, 0.38, 0.0) # left_eye_outer
    points[362] = Landmark(0.55, 0.38, 0.0) # left_eye_inner
    points[386] = Landmark(0.60, 0.38 - (ear * 0.05), 0.0) # left_eye_top
    points[374] = Landmark(0.60, 0.38 + (ear * 0.05), 0.0) # left_eye_bottom

    # Right eye
    points[33] = Landmark(0.35, 0.38, 0.0)  # right_eye_outer
    points[133] = Landmark(0.45, 0.38, 0.0) # right_eye_inner
    points[159] = Landmark(0.40, 0.38 - (ear * 0.05), 0.0) # right_eye_top
    points[145] = Landmark(0.40, 0.38 + (ear * 0.05), 0.0) # right_eye_bottom

    return FaceLandmarks(points)


def _bare_face_model(**attributes) -> FaceModel:
    """Build a FaceModel shell without invoking live MediaPipe C++ loading."""
    model = object.__new__(FaceModel)
    model.config = VisionConfig()
    model.events = EventManager()
    model._active_expressions = {}
    model.tracker = None
    model.enabled_expressions = None
    model.drawing_style = None
    model.detector = None
    for name, value in attributes.items():
        setattr(model, name, value)
    return model


def test_face_landmarks_properties_and_ratios():
    face = _create_synthetic_face(mar=0.2, ear=0.3)

    assert face.nose_tip.x == 0.5
    assert face.chin.y == 0.8
    assert face.forehead.y == 0.2
    assert face.face_width() > 0.3
    assert face.face_height() > 0.5
    assert face.mouth_width() > 0.1
    assert face.eye_aspect_ratio() > 0.1

    extracted = extract_landmarks(face)
    assert len(extracted) == len(face)
    assert extracted[1] == (face.nose_tip.x, face.nose_tip.y, face.nose_tip.z)


def test_face_utils_geometry_and_bbox():
    face = _create_synthetic_face()
    bbox = calculate_bbox(face)

    assert bbox.x_min <= 0.3
    assert bbox.x_max >= 0.7
    assert bbox.y_min <= 0.2
    assert bbox.y_max >= 0.8

    center = calculate_face_center(face)
    assert 0.4 <= center[0] <= 0.6
    assert 0.4 <= center[1] <= 0.6

    angles = estimate_head_pose(face)
    assert "yaw" in angles and "pitch" in angles and "roll" in angles


def test_face_expression_classification_blendshapes():
    face = _create_synthetic_face()

    # Blendshape priority tests
    smile_shapes = {"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8}
    assert is_smile(face, smile_shapes)
    assert classify_face_expression(face, smile_shapes) == FaceExpression.SMILE

    surprise_shapes = {"jawOpen": 0.7}
    assert is_surprise(face, surprise_shapes)
    assert classify_face_expression(face, surprise_shapes) == FaceExpression.SURPRISE

    frown_shapes = {"mouthFrownLeft": 0.6, "mouthFrownRight": 0.6}
    assert is_sad(face, frown_shapes)
    assert classify_face_expression(face, frown_shapes) == FaceExpression.SAD

    blink_shapes = {"eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.9}
    assert is_blink(face, blink_shapes)
    assert classify_face_expression(face, blink_shapes) == FaceExpression.BLINK

    wink_l_shapes = {"eyeBlinkLeft": 0.85, "eyeBlinkRight": 0.05}
    assert is_wink_left(face, wink_l_shapes)
    assert classify_face_expression(face, wink_l_shapes) == FaceExpression.WINK_LEFT

    neutral_shapes = {}
    assert is_neutral(face, neutral_shapes)
    assert classify_face_expression(face, neutral_shapes) == FaceExpression.NEUTRAL


def test_face_expression_classification_geometric_fallback():
    # Wide mouth with lifted corners
    smiling_face = _create_synthetic_face(smile_bias=0.05)
    assert is_smile(smiling_face)

    # Wide open mouth (high MAR)
    open_mouth_face = _create_synthetic_face(mar=0.5)
    assert is_surprise(open_mouth_face)


def test_face_model_lifecycle_events_and_transitions():
    events_received: list[tuple[str, str, int]] = []

    def on_event(ev):
        events_received.append((ev.gesture_name, ev.state.name, ev.track_id))

    model = _bare_face_model()
    model.events.on_any(GestureState.STARTED, on_event)
    model.events.on_any(GestureState.ACTIVE, on_event)
    model.events.on_any(GestureState.CHANGED, on_event)
    model.events.on_any(GestureState.ENDED, on_event)

    face = _create_synthetic_face()

    # Frame 1: Face 1 appears smiling -> STARTED
    res1 = VisionResult(
        detected=True,
        landmarks=[face],
        blendshapes=[{"mouthSmileLeft": 0.7, "mouthSmileRight": 0.7}],
        track_ids=[1],
    )
    model.get_gesture(res1)
    assert events_received[-1] == ("SMILE", "STARTED", 1)

    # Frame 2: Continues smiling -> ACTIVE
    model.get_gesture(res1)
    assert events_received[-1] == ("SMILE", "ACTIVE", 1)

    # Frame 3: Surprise -> CHANGED then STARTED
    res3 = VisionResult(
        detected=True,
        landmarks=[face],
        blendshapes=[{"jawOpen": 0.8}],
        track_ids=[1],
    )
    model.get_gesture(res3)
    assert ("SMILE", "CHANGED", 1) in events_received
    assert events_received[-1] == ("SURPRISE", "STARTED", 1)

    # Frame 4: Face leaves frame -> ENDED
    res4 = VisionResult(detected=False, landmarks=[])
    model.get_gesture(res4)
    assert events_received[-1] == ("SURPRISE", "ENDED", 1)


def test_vision_face_facade_configuration():
    original_factory = model_registry.get_factory("face")

    def fake_face_model(*, config, **_kwargs):
        return type("FakeFaceModel", (), {"config": config, "events": EventManager()})()

    model_registry.register("face", fake_face_model, overwrite=True)
    try:
        vision = Vision.face(tracking=True, enhance_image=True)
        face_config = vision.model("face").config
        assert face_config.tracking is True
        assert face_config.lighting_correction is True
        assert face_config.noise_reduction is True

        # Test event subscription through facade
        calls = []
        vision.on(FaceExpression.SMILE, GestureState.STARTED, lambda ev: calls.append(ev))
        vision.model("face").events.fire(
            type("FakeEvent", (), {"gesture_name": "SMILE", "state": GestureState.STARTED})()
        )
        assert len(calls) == 1
    finally:
        model_registry.register("face", original_factory, overwrite=True)


def test_draw_face_results_annotates_image():
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    face = _create_synthetic_face()
    bbox = calculate_bbox(face)
    result = VisionResult(
        detected=True,
        landmarks=[face],
        bbox=[bbox],
        gesture=[FaceExpression.SMILE],
        track_ids=[42],
    )
    config = VisionConfig(landmark=True, bbox=True, annotations=True)

    annotated = draw_face_results(img, result, config)
    assert annotated.shape == img.shape
    # Image should no longer be completely black
    assert np.any(annotated > 0)
