"""Root-level thorough tests for gestures.face, gestures.hand, gestures.pose, and gestures.gesture."""

from __future__ import annotations

from typing import Any
import numpy as np
import pytest

from gestures.core.config import VisionConfig
from gestures.core.exceptions import ModelLoadError
from gestures.core.result import VisionResult
from gestures.core.types import Landmark
from gestures.drawing.common import invoke_renderer
from gestures.face import face_model as face_model_mod
from gestures.face.face_landmarks import FaceLandmarks
from gestures.face.face_model import FaceModel
from gestures.face.face_utils import calculate_face_center, estimate_head_pose
from gestures.gesture.classifier import (
    BaseGestureClassifier,
    ExportedClassifierBundle,
    RuleBasedClassifier,
    SequenceGestureClassifier,
)
from gestures.gesture.feature_extractor import Features
from gestures.hand import hand_model as hand_model_mod
from gestures.hand.hand_geometry import (
    INDEX_PIP,
    INDEX_TIP,
    angle,
    dist3d,
    finger_pointing_direction,
)
from gestures.hand.hand_gesture import HandGesture, classify_hand_gesture
from gestures.hand.hand_landmarks import HandLandmarks
from gestures.hand.hand_model import HandModel
from gestures.pose import pose_model as pose_model_mod
from gestures.pose.pose_gestures import PoseAction, classify_pose_action
from gestures.pose.pose_landmarks import PoseLandmarks
from gestures.pose.pose_model import PoseModel


def _make_hand_lms() -> HandLandmarks:
    pts = [Landmark(0.5, 0.8 - i * 0.01, 0.0) for i in range(21)]
    return HandLandmarks(pts)


def _make_pose_lms() -> PoseLandmarks:
    pts = [Landmark(0.5, 0.5, 0.0) for _ in range(33)]
    pts[11] = Landmark(0.4, 0.3, 0.0)  # left_shoulder
    pts[12] = Landmark(0.6, 0.3, 0.0)  # right_shoulder
    pts[13] = Landmark(0.3, 0.4, 0.0)  # left_elbow
    pts[14] = Landmark(0.7, 0.4, 0.0)  # right_elbow
    pts[15] = Landmark(0.55, 0.35, 0.0)  # left_wrist
    pts[16] = Landmark(0.45, 0.35, 0.0)  # right_wrist
    pts[23] = Landmark(0.42, 0.6, 0.0)  # left_hip
    pts[24] = Landmark(0.58, 0.6, 0.0)  # right_hip
    return PoseLandmarks(pts)


def _make_face_lms(n: int = 468) -> FaceLandmarks:
    return FaceLandmarks([Landmark(0.5 + (i % 5) * 0.01, 0.5 + (i % 7) * 0.01, 0.0) for i in range(n)])


def test_face_landmarks_utils_and_model(monkeypatch) -> None:
    assert calculate_face_center([]) == (0.0, 0.0, 0.0)
    assert estimate_head_pose([]) == {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

    fl_468 = _make_face_lms(468)
    _ = (
        fl_468.nose_top,
        fl_468.nose_bottom,
        fl_468.upper_lip,
        fl_468.left_iris,
        fl_468.right_iris,
        fl_468.left_eye,
        fl_468.right_eye,
    )
    fl_478 = _make_face_lms(478)
    assert fl_478.left_eye == fl_478[473]
    assert fl_478.right_eye == fl_478[468]

    # Renderer invocation variants
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    vr = VisionResult(detected=False)
    assert invoke_renderer(lambda i, r: i, img, vr, VisionConfig(), style=None, copy=True, prefer_drawing_style=True) is img
    assert invoke_renderer(lambda i, r, config, drawing_style=None, copy=True: i, img, vr, VisionConfig(), style=None, copy=True, prefer_drawing_style=True) is img
    assert invoke_renderer(lambda i, r, *, config, style=None, copy=True: i, img, vr, VisionConfig(), style=None, copy=True, prefer_drawing_style=True) is img
    assert invoke_renderer(lambda i, r, config=None, **kw: i, img, vr, VisionConfig(), style=None, copy=True, prefer_drawing_style=True) is img

    def _pos_only(i, r, config, drawing_style, copy, /):
        return i

    assert invoke_renderer(_pos_only, img, vr, VisionConfig(), style=None, copy=True, prefer_drawing_style=True) is img

    # Model load_model error wrapping & mp_image forwarding
    class _BoomDet:
        def __init__(self, *_a, **_kw) -> None:
            raise RuntimeError("face load boom")

    monkeypatch.setattr(face_model_mod, "MediaPipeFaceDetector", _BoomDet)
    fm = FaceModel(config=VisionConfig(), model_path="fake_face.task", detector=object())  # type: ignore[arg-type]
    fm._injected_detector = None
    with pytest.raises(ModelLoadError, match="face load boom"):
        fm.load_model()

    seen_mp: list[Any] = []

    class _MpDet:
        def detect(self, image, mp_image=None):
            seen_mp.append(mp_image)
            return type("R", (), {"face_landmarks": [], "face_blendshapes": []})()

        def close(self) -> None:
            pass

    fm2 = FaceModel(config=VisionConfig(gesture=True), model_path="fake.task", detector=_MpDet())
    fm2.detect(img, mp_image="SENTINEL")
    assert seen_mp == ["SENTINEL"]
    assert fm2.get_landmarks(VisionResult(detected=False)) is None
    assert fm2.get_gesture(VisionResult(detected=False)) == []
    fm2.close()


def test_hand_geometry_gesture_and_model(monkeypatch) -> None:
    lms = _make_hand_lms()
    assert dist3d(Landmark(0, 0, 0), Landmark(3, 4, 12)) == pytest.approx(13.0)

    class _Pt:
        def __init__(self, x, y, z) -> None:
            self.x, self.y, self.z = x, y, z

    assert dist3d(_Pt(0, 0, 0), _Pt(3, 4, 0)) == pytest.approx(5.0)  # type: ignore[arg-type]
    assert angle(Landmark(1, 0, 0), Landmark(0, 0, 0), Landmark(0, 1, 0)) == pytest.approx(90.0)

    pts = list(lms)
    pts[INDEX_PIP] = Landmark(0.5, 0.5, 0.0)
    pts[INDEX_TIP] = Landmark(0.8, 0.5, 0.0)
    assert finger_pointing_direction(pts, INDEX_TIP, INDEX_PIP) == "right"
    pts[INDEX_TIP] = Landmark(0.2, 0.5, 0.0)
    assert finger_pointing_direction(pts, INDEX_TIP, INDEX_PIP) == "left"
    pts[INDEX_TIP] = Landmark(0.5, 0.8, 0.0)
    assert finger_pointing_direction(pts, INDEX_TIP, INDEX_PIP) == "down"
    pts[INDEX_TIP] = Landmark(0.5, 0.2, 0.0)
    assert finger_pointing_direction(pts, INDEX_TIP, INDEX_PIP) == "up"

    assert classify_hand_gesture(lms, enabled_gestures=[]) == HandGesture.UNKNOWN
    assert classify_hand_gesture(lms, enabled_gestures=[HandGesture.PINCH]) in (HandGesture.PINCH, HandGesture.UNKNOWN)

    img = np.zeros((10, 10, 3), dtype=np.uint8)
    vr = VisionResult(detected=False)
    assert invoke_renderer(lambda i, r: i, img, vr, VisionConfig(), style=None, copy=True) is img
    assert invoke_renderer(lambda i, r, *, config, style=None, copy=True: i, img, vr, VisionConfig(), style=None, copy=True) is img
    assert invoke_renderer(lambda i, r, config=None, drawing_style=None, **kw: i, img, vr, VisionConfig(), style=None, copy=True) is img

    def _pos_only(i, r, config, style, copy, /):
        return i

    assert invoke_renderer(_pos_only, img, vr, VisionConfig(), style=None, copy=True) is img

    class _BoomDet:
        def __init__(self, *_a, **_kw) -> None:
            raise RuntimeError("hand load boom")

    monkeypatch.setattr(hand_model_mod, "MediaPipeHandDetector", _BoomDet)
    hm = HandModel(config=VisionConfig(), model_path="fake_hand.task", detector=object())  # type: ignore[arg-type]
    hm._injected_detector = None
    with pytest.raises(ModelLoadError, match="hand load boom"):
        hm.load_model()

    class _NoMpDet:
        def detect(self, image):
            return type("R", (), {"hand_landmarks": [], "handedness": []})()

        def close(self) -> None:
            pass

    hm2 = HandModel(config=VisionConfig(gesture=True), model_path="fake.task", detector=_NoMpDet())
    assert hm2.detect(img, mp_image="SENTINEL").detected is False
    assert hm2.get_landmarks(VisionResult(detected=False)) is None
    assert hm2._gesture_for_label("UNKNOWN").name == "UNKNOWN"
    gen = hm2._gesture_for_label("CUSTOM_LABEL")
    assert gen.name == "CUSTOM_LABEL"
    assert hm2._gesture_for_label("CUSTOM_LABEL") is gen
    hm2.close()


def test_pose_landmarks_actions_and_model(monkeypatch) -> None:
    pl = _make_pose_lms()
    assert 0.0 <= pl.left_shoulder_angle() <= 180.0
    assert 0.0 <= pl.right_shoulder_angle() <= 180.0
    assert pl.torso_height() == pytest.approx(0.3)

    # Raw list input triggers conversion branch in classify_pose_action.
    act = classify_pose_action(list(pl), enabled_actions=[PoseAction.ARMS_CROSSED])
    assert isinstance(act, PoseAction)

    img = np.zeros((10, 10, 3), dtype=np.uint8)
    vr = VisionResult(detected=False)
    assert invoke_renderer(lambda i, r: i, img, vr, VisionConfig(), style=None, copy=True) is img
    assert invoke_renderer(lambda i, r, *, config, style=None, copy=True: i, img, vr, VisionConfig(), style=None, copy=True) is img
    assert invoke_renderer(lambda i, r, config=None, drawing_style=None, **kw: i, img, vr, VisionConfig(), style=None, copy=True) is img

    def _pos_only(i, r, config, style, copy, /):
        return i

    assert invoke_renderer(_pos_only, img, vr, VisionConfig(), style=None, copy=True) is img

    class _BoomDet:
        def __init__(self, *_a, **_kw) -> None:
            raise RuntimeError("pose load boom")

    monkeypatch.setattr(pose_model_mod, "MediaPipePoseDetector", _BoomDet)
    pm = PoseModel(config=VisionConfig(), model_path="fake_pose.task", detector=object())  # type: ignore[arg-type]
    pm._injected_detector = None
    with pytest.raises(ModelLoadError, match="pose load boom"):
        pm.load_model()

    class _NoMpDet:
        def detect(self, image):
            return type("R", (), {"pose_landmarks": []})()

        def close(self) -> None:
            pass

    pm2 = PoseModel(config=VisionConfig(gesture=True), model_path="fake.task", detector=_NoMpDet())
    assert pm2.detect(img, mp_image="SENTINEL").detected is False
    assert pm2.get_landmarks(VisionResult(detected=False)) is None
    pm2.close()


def test_gesture_classifiers_edge_cases() -> None:
    with pytest.raises(TypeError):
        BaseGestureClassifier()  # type: ignore[abstract]

    rb = RuleBasedClassifier({"MATCH": lambda _f: True})
    assert rb.classify(Features()).label == "MATCH"

    class _SeqModel:
        def predict(self, _vecs):
            return ["WAVE"]

    from gestures.temporal.buffer import FeatureFrame
    seq = SequenceGestureClassifier(_SeqModel(), label_map={"WAVE": "WAVE"}, min_frames=2)
    ff = FeatureFrame(features=Features(), timestamp=0.0)
    assert seq.classify_sequence([ff]).label == "UNKNOWN"
    assert seq.classify_sequence([ff, ff]).label == "WAVE"

    bundle = ExportedClassifierBundle(
        {
            "algorithm": "centroid",
            "labels": ["A", "B"],
            "feature_dim": 2,
            "weights": {"centers": [[0.0, 0.0], [1.0, 1.0]]},
        }
    )
    probs = bundle.predict_proba([0.0, 0.0])  # type: ignore[arg-type]
    assert len(probs) == 1 and probs[0][0] > probs[0][1]
