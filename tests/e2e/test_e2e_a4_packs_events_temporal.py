"""E2E tests for Capability Area A4: Packs, Events, Tracking & Temporal Engine."""

from __future__ import annotations

import numpy as np
import pytest

from gestures import (
    ClassificationResult,
    FaceExpression,
    FaceLandmarks,
    FaceModel,
    FeatureExtractor,
    Features,
    GestureDefinition,
    GesturePack,
    GestureState,
    HandLandmarks,
    HandModel,
    MLGestureClassifier,
    PoseAction,
    PoseLandmarks,
    PoseModel,
    RuleBasedClassifier,
    RuleBasedTemporalClassifier,
    SequenceGestureClassifier,
    TemporalBuffer,
    TemporalGestureEngine,
    Tracker,
    VisionConfig,
    VisionResult,
    classify_pose_action,
    flatten_features,
    is_sad,
    is_wink_left,
    is_wink_right,
    swipe_left,
    swipe_right,
    wave,
)
from gestures.packs import UNKNOWN, asl, face, mudras, numbers, pose, static
from gestures.packs.hand.two_hand import (
    are_two_hands_framing,
    are_two_hands_heart,
    are_two_hands_prayer,
    two_hand_distance,
    two_hand_pinch_distance,
)
from tests.e2e.helpers import (
    make_bgr_frame,
    make_face_points,
    make_hand_points,
    make_pose_points,
    mp_face_payload,
    mp_hand_payload,
    mp_pose_payload,
)


# ---------------------------------------------------------------------------
# Tier 1 — Happy-Path Capability Verification (6 tests)
# ---------------------------------------------------------------------------


def test_builtin_packs_and_composition_classify_real_landmarks():
    """T1-A4-1: All built-in packs compose with + / sum() and classify matching landmarks."""
    assert len(static.pack) == 18
    assert len(numbers.pack) == 10
    assert len(asl.pack) == 24
    assert len(mudras.pack) == 19
    assert len(face.pack) == 7
    assert len(pose.pack) == 8

    combined = sum([numbers.pack, static.pack], GesturePack.empty())
    assert "5" in combined
    assert "THUMBS_UP" in combined
    assert combined.get("PEACE_SIGN") is not None

    # Peace sign landmarks: in static.pack -> PEACE_SIGN; in numbers.pack -> "2"; in asl.pack -> "V"
    peace_lm = make_hand_points((False, True, True, False, False), spread=0.06)
    peace_fs = [False, True, True, False, False]
    assert static.pack.classify(peace_lm, peace_fs).name == "PEACE_SIGN"
    assert numbers.pack.classify(peace_lm, peace_fs).name == "2"
    assert asl.pack.classify(peace_lm, peace_fs).name == "V"

    # Mudras: Tripataka = ring bent, others open (thumb closed)
    tripataka_lm = make_hand_points((False, True, True, False, True))
    assert mudras.pack.classify(tripataka_lm, [False, True, True, False, True]).name == "TRIPATAKA"

    # Face pack & expression predicates: WINK_LEFT, WINK_RIGHT, SAD
    wink_left_lm = FaceLandmarks(make_face_points(ear=0.28, left_ear=0.04))
    wink_right_lm = FaceLandmarks(make_face_points(ear=0.28, right_ear=0.04))
    sad_lm = FaceLandmarks(make_face_points(smile_bias=-0.05))
    assert is_wink_left(wink_left_lm) is True
    assert is_wink_right(wink_right_lm) is True
    assert is_sad(sad_lm) is True
    assert face.pack.classify(wink_left_lm, None).name == "WINK_LEFT"
    assert face.pack.classify(wink_right_lm, None).name == "WINK_RIGHT"
    assert face.pack.classify(sad_lm, None).name == "SAD"

    # Pose pack & classifier: SITTING
    sitting_lm = PoseLandmarks(make_pose_points("sitting"))
    assert 125.0 < sitting_lm.left_knee_angle() <= 130.0
    assert 125.0 < sitting_lm.right_knee_angle() <= 130.0
    assert classify_pose_action(sitting_lm) == PoseAction.SITTING
    assert pose.pack.classify(sitting_lm, None).name == "SITTING"


def test_hand_model_with_gesture_pack_emits_full_event_lifecycle(fake_mediapipe_tasks):
    """T1-A4-2: Public HandModel emits STARTED -> ACTIVE -> CHANGED -> ENDED and on_detect."""
    on_detect_calls: list[str] = []
    custom_thumb = GestureDefinition(
        "CUSTOM_THUMB",
        static.THUMBS_UP.detect,
        on_detect=lambda: on_detect_calls.append("CUSTOM_THUMB"),
    )
    pack = GesturePack("custom", [custom_thumb]) + static.pack

    thumbs_up = make_hand_points((True, False, False, False, False), thumb_up=True)
    peace = make_hand_points((False, True, True, False, False))
    fake_mediapipe_tasks.set_hand_sequence(
        [
            mp_hand_payload([thumbs_up]),
            mp_hand_payload([thumbs_up]),
            mp_hand_payload([peace]),
            mp_hand_payload([]),
        ]
    )

    started_custom: list[str] = []
    any_events: list[tuple[GestureState, str, int]] = []

    cfg = VisionConfig(gesture=True, tracking=True)
    with HandModel(config=cfg, gesture_pack=pack) as model:
        model.events.on("CUSTOM_THUMB", GestureState.STARTED, lambda e: started_custom.append(e.gesture_name))
        for st in (GestureState.STARTED, GestureState.ACTIVE, GestureState.CHANGED, GestureState.ENDED):
            model.events.on_any(st, lambda e, s=st: any_events.append((s, e.gesture_name, e.track_id)))

        img = make_bgr_frame()
        for _ in range(4):
            model.infer(img)

    assert started_custom == ["CUSTOM_THUMB"]
    assert on_detect_calls == ["CUSTOM_THUMB"]
    states = [ev[0] for ev in any_events]
    assert states[0] == GestureState.STARTED
    assert states[1] == GestureState.ACTIVE
    assert GestureState.CHANGED in states
    assert states[-1] == GestureState.ENDED
    assert any_events[0][1] == "CUSTOM_THUMB"
    assert any_events[-1][1] == "PEACE_SIGN"


def test_face_and_pose_models_emit_lifecycle_events_end_to_end(fake_mediapipe_tasks):
    """T1-A4-3: Public FaceModel and PoseModel emit STARTED/ACTIVE/CHANGED/ENDED events."""
    face_pts = make_face_points()
    fake_mediapipe_tasks.set_face_sequence(
        [
            mp_face_payload([face_pts], [{"mouthSmileLeft": 0.85, "mouthSmileRight": 0.85}]),
            mp_face_payload([face_pts], [{"mouthSmileLeft": 0.85, "mouthSmileRight": 0.85}]),
            mp_face_payload([face_pts], [{"jawOpen": 0.8}]),
            mp_face_payload([face_pts], [{"eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.0}]),
            mp_face_payload([face_pts], [{"eyeBlinkRight": 0.9, "eyeBlinkLeft": 0.0}]),
            mp_face_payload([face_pts], [{"mouthFrownLeft": 0.8, "mouthFrownRight": 0.8}]),
            mp_face_payload([]),
        ]
    )
    face_states: list[GestureState] = []
    observed_expressions: list[FaceExpression] = []
    with FaceModel(config=VisionConfig(gesture=True, tracking=True)) as fm:
        for st in (GestureState.STARTED, GestureState.ACTIVE, GestureState.CHANGED, GestureState.ENDED):
            fm.events.on_any(st, lambda e, s=st: face_states.append(s))
        img = make_bgr_frame()
        for _ in range(7):
            fres = fm.infer(img)
            if fres.detected and fres.gesture:
                observed_expressions.append(fres.gesture[0])

    assert observed_expressions == [
        FaceExpression.SMILE,
        FaceExpression.SMILE,
        FaceExpression.SURPRISE,
        FaceExpression.WINK_LEFT,
        FaceExpression.WINK_RIGHT,
        FaceExpression.SAD,
    ]
    assert GestureState.STARTED in face_states
    assert GestureState.ACTIVE in face_states
    assert GestureState.CHANGED in face_states
    assert face_states[-1] == GestureState.ENDED

    pose_states: list[tuple[GestureState, str]] = []
    pose_actions: list[PoseAction] = []
    fake_mediapipe_tasks.set_pose_sequence(
        [
            mp_pose_payload([make_pose_points("hands_up")]),
            mp_pose_payload([make_pose_points("hands_up")]),
            mp_pose_payload([make_pose_points("sitting")]),
            mp_pose_payload([make_pose_points("squat")]),
            mp_pose_payload([]),
        ]
    )
    with PoseModel(config=VisionConfig(gesture=True, tracking=True)) as pm:
        for st in (GestureState.STARTED, GestureState.ACTIVE, GestureState.CHANGED, GestureState.ENDED):
            pm.events.on_any(st, lambda e, s=st: pose_states.append((s, e.gesture_name)))
        img = make_bgr_frame()
        for _ in range(5):
            pres = pm.infer(img)
            if pres.detected and pres.gesture:
                pose_actions.append(pres.gesture[0])

    assert pose_actions == [
        PoseAction.HANDS_UP,
        PoseAction.HANDS_UP,
        PoseAction.SITTING,
        PoseAction.SQUAT,
    ]
    states_only = [st for st, _ in pose_states]
    assert GestureState.STARTED in states_only
    assert GestureState.ACTIVE in states_only
    assert (GestureState.CHANGED, "SITTING") in pose_states
    assert pose_states[-1] == (GestureState.ENDED, "SQUAT")


def test_tracker_multi_object_persistence_and_disappearance():
    """T1-A4-4: Tracker keeps IDs across movement, retires lost IDs, and assigns new ones."""
    tracker = Tracker(max_distance=0.2, max_disappeared=2)
    ids1 = tracker.update([(0.2, 0.5, 0.0), (0.8, 0.5, 0.0)])
    assert ids1 == [1, 2]

    # Small movement preserves swapped or same order by spatial proximity
    ids2 = tracker.update([(0.82, 0.51, 0.0), (0.21, 0.49, 0.0)])
    assert ids2 == [2, 1]

    # Object 2 disappears for 2 consecutive updates -> aged out
    assert tracker.update([(0.22, 0.49, 0.0)]) == [1]
    assert tracker.update([(0.23, 0.49, 0.0)]) == [1]
    assert 2 not in tracker.objects

    # Re-entry receives fresh ID 3
    ids_reenter = tracker.update([(0.23, 0.49, 0.0), (0.82, 0.51, 0.0)])
    assert ids_reenter == [1, 3]


def test_feature_extractor_ml_and_rule_classifiers(fake_mediapipe_tasks):
    """T1-A4-5: FeatureExtractor, flatten_features, RuleBasedClassifier, and MLGestureClassifier work end-to-end."""
    extractor = FeatureExtractor(history_size=5)
    h1 = HandLandmarks(make_hand_points((True, True, True, True, True), wrist=(0.3, 0.7, 0.0)))
    h2 = HandLandmarks(make_hand_points((True, True, True, True, True), wrist=(0.5, 0.7, 0.0)))

    f1 = extractor.extract(h1, timestamp=1.0)
    assert f1.velocities["wrist_speed"] == pytest.approx(0.0)
    f2 = extractor.extract(h2, timestamp=1.5)
    assert f2.velocities["wrist_velocity_x"] == pytest.approx(0.4)
    vec = flatten_features(f2)
    assert len(vec) > 0
    assert all(isinstance(v, float) for v in vec)

    rule_clf = RuleBasedClassifier({"FAST_MOVE": lambda feats: feats.velocities.get("wrist_speed", 0.0) > 0.1})
    assert rule_clf.classify(f2).label == "FAST_MOVE"

    class _DummyEstimator:
        def predict(self, X):
            return [1 for _ in X]

        def predict_proba(self, X):
            return [[0.1, 0.9] for _ in X]

    ml_clf = MLGestureClassifier(_DummyEstimator(), label_map={0: "IDLE", 1: "PALM"})
    fake_mediapipe_tasks.set_hand_sequence([mp_hand_payload([h1])])
    with HandModel(config=VisionConfig(gesture=True, tracking=True), classifier=ml_clf) as model:
        res = model.infer(make_bgr_frame())
        assert res.gesture[0].name == "PALM"


def test_temporal_engine_and_sequence_classifier_per_track(fake_mediapipe_tasks):
    """T1-A4-6: Temporal rules, SequenceGestureClassifier, and TemporalGestureEngine track per-ID sequences."""
    # Direct rule checks (swipe_left, swipe_right, wave)
    left_seq = [
        TemporalBuffer(10).push(Features(positions={"wrist": (0.8 - i * 0.1, 0.5, 0.0)}), timestamp=float(i))
        for i in range(4)
    ]
    right_seq = [
        TemporalBuffer(10).push(Features(positions={"wrist": (0.2 + i * 0.1, 0.5, 0.0)}), timestamp=float(i))
        for i in range(4)
    ]
    wave_xs = [0.40, 0.55, 0.38, 0.56, 0.39]
    wave_seq = [
        TemporalBuffer(10).push(Features(positions={"wrist": (x, 0.5, 0.0)}), timestamp=float(i))
        for i, x in enumerate(wave_xs)
    ]
    assert swipe_left(left_seq) is True
    assert swipe_right(right_seq) is True
    assert wave(wave_seq) is True

    # SequenceGestureClassifier inside TemporalGestureEngine
    class _SeqPredictor:
        def predict(self, vectors):
            return ("WAVE_SEQ", 0.92) if len(vectors) >= 3 else ("UNKNOWN", 0.0)

    seq_clf = SequenceGestureClassifier(_SeqPredictor(), label_map={}, min_frames=3)
    seq_engine = TemporalGestureEngine(seq_clf, buffer_size=10)
    f = FeatureExtractor().extract(HandLandmarks(make_hand_points()), timestamp=1.0)
    assert seq_engine.update(1, f, timestamp=1.0).label == "UNKNOWN"
    assert seq_engine.update(1, f, timestamp=2.0).label == "UNKNOWN"
    assert seq_engine.update(1, f, timestamp=3.0).label == "WAVE_SEQ"

    # End-to-end inside HandModel with RuleBasedTemporalClassifier
    frames = [
        mp_hand_payload([make_hand_points((True, True, True, True, True), wrist=(0.2 + i * 0.08, 0.75, 0.0))])
        for i in range(4)
    ]
    fake_mediapipe_tasks.set_hand_sequence(frames)
    temporal_clf = RuleBasedTemporalClassifier({"SWIPE_RIGHT": swipe_right}, min_frames=3)
    cfg = VisionConfig(gesture=True, tracking=True)
    with HandModel(config=cfg, gesture_pack=static.pack, temporal_classifier=temporal_clf) as model:
        img = make_bgr_frame()
        results = [model.infer(img) for _ in range(4)]
        assert results[0].gesture[0].name == "OPEN_HAND"
        assert results[-1].gesture[0].name == "SWIPE_RIGHT"


# ---------------------------------------------------------------------------
# Tier 2 — Boundary, Corner-Case & Error Handling (6 tests)
# ---------------------------------------------------------------------------


def test_empty_gesture_pack_and_faulty_predicate_resilience():
    """T2-A4-1: Empty GesturePack returns UNKNOWN and faulty IndexError/AttributeError predicates skip safely."""
    empty = GesturePack.empty()
    pts = make_hand_points()
    assert empty.classify(pts, [False] * 5) is UNKNOWN

    def broken_index(_lm, _fs):
        raise IndexError("bad index")

    def broken_attr(_lm, _fs):
        raise AttributeError("missing attr")

    pack = GesturePack(
        "resilient",
        [
            GestureDefinition("BROKEN_IDX", broken_index),
            GestureDefinition("BROKEN_ATTR", broken_attr),
            static.CLOSED_FIST,
        ],
    )
    matched = pack.classify(pts, [False] * 5)
    assert matched.name == "CLOSED_FIST"


def test_event_handler_exception_isolation_and_multiple_listeners(fake_mediapipe_tasks):
    """T2-A4-2: Failing listener does not prevent subsequent listeners or HandModel.infer()."""
    fake_mediapipe_tasks.set_hand_sequence(
        [mp_hand_payload([make_hand_points((True, False, False, False, False))])]
    )
    received: list[str] = []

    def failing_cb(_event):
        raise RuntimeError("boom in listener")

    with HandModel(config=VisionConfig(gesture=True, tracking=True), gesture_pack=static.pack) as model:
        model.events.on("THUMBS_UP", GestureState.STARTED, failing_cb)
        model.events.on("THUMBS_UP", GestureState.STARTED, lambda e: received.append(e.gesture_name))
        model.events.on_any(GestureState.STARTED, lambda e: received.append(f"any:{e.gesture_name}"))

        res = model.infer(make_bgr_frame())
        assert res.gesture[0].name == "THUMBS_UP"

    assert received == ["THUMBS_UP", "any:THUMBS_UP"]


def test_tracker_zero_landmarks_max_distance_and_track_ids_swap():
    """T2-A4-3: Tracker handles empty frames, exceeded max_distance, and multiple crossing centroids."""
    tracker = Tracker(max_distance=0.1, max_disappeared=1)
    assert tracker.update([]) == []

    first = tracker.update([(0.1, 0.1, 0.0), (0.9, 0.9, 0.0)])
    assert first == [1, 2]

    # Exceeding max_distance assigns brand-new IDs; missing old IDs expire at max_disappeared=1
    jumped = tracker.update([(0.5, 0.5, 0.0)])
    assert jumped == [3]
    assert tracker.update([]) == []
    assert tracker.objects == {}


def test_temporal_buffer_and_sequence_classifier_boundary_validation():
    """T2-A4-4: TemporalBuffer and classifiers validate boundaries and short sequences."""
    with pytest.raises(ValueError):
        TemporalBuffer(max_size=0)
    with pytest.raises(ValueError):
        RuleBasedTemporalClassifier({"SWIPE": swipe_left}, min_frames=0)
    with pytest.raises(ValueError):
        SequenceGestureClassifier(object(), label_map={}, min_frames=0)

    buf = TemporalBuffer(max_size=3)
    with pytest.raises(ValueError):
        buf.last(-1)
    assert buf.last(0) == ()

    clf = RuleBasedTemporalClassifier({"SWIPE": swipe_left}, min_frames=4)
    assert clf.classify_sequence([]) == ClassificationResult(label="UNKNOWN", confidence=0.0)


def test_two_hand_distance_and_pose_face_fallback_empty_blendshapes(fake_mediapipe_tasks):
    """T2-A4-5: Two-hand utilities, FaceModel geometric fallback, and PoseModel action filtering."""
    h_left = HandLandmarks(make_hand_points((True, True, True, True, True), wrist=(0.50, 0.70, 0.0)))
    h_right_near = HandLandmarks(make_hand_points((True, True, True, True, True), wrist=(0.52, 0.71, 0.0)))
    h_right_far = HandLandmarks(make_hand_points((True, True, True, True, True), wrist=(0.90, 0.70, 0.0)))

    assert are_two_hands_prayer(h_left, h_right_near) is True
    assert are_two_hands_prayer(h_left, h_right_far) is False
    assert two_hand_distance(h_left, h_right_far) == pytest.approx(0.40)
    assert two_hand_pinch_distance(h_left, h_right_far) > 0.3
    assert are_two_hands_heart(h_left, h_right_near) is True
    assert are_two_hands_framing(h_left, h_right_far) is False

    # FaceModel geometric fallback when face_blendshapes is empty
    surprised_face = make_face_points(mar=0.55)
    fake_mediapipe_tasks.set_face_sequence([mp_face_payload([surprised_face], blendshapes=None)])
    with FaceModel(config=VisionConfig(gesture=True)) as fm:
        fres = fm.infer(make_bgr_frame())
        assert fres.gesture == [FaceExpression.SURPRISE]

    # PoseModel enabled_actions filter ignores non-whitelisted HANDS_UP
    fake_mediapipe_tasks.set_pose_sequence([mp_pose_payload([make_pose_points("hands_up")])])
    with PoseModel(config=VisionConfig(gesture=True), enabled_actions=[PoseAction.SQUAT]) as pm:
        pres = pm.infer(make_bgr_frame())
        assert pres.gesture == [PoseAction.UNKNOWN]


def test_temporal_engine_rejects_invalid_classifier_interface():
    """T2-A4-6: TemporalGestureEngine raises TypeError for invalid classifier objects/outputs."""
    feat = FeatureExtractor().extract(HandLandmarks(make_hand_points()), timestamp=1.0)

    bad_missing_method = TemporalGestureEngine(object())
    with pytest.raises(TypeError):
        bad_missing_method.update(1, feat, timestamp=1.0)

    class _WrongReturnClassifier:
        min_frames = 1

        def classify_sequence(self, _sequence):
            return "NOT_A_CLASSIFICATION_RESULT"

    bad_return = TemporalGestureEngine(_WrongReturnClassifier())
    with pytest.raises(TypeError):
        bad_return.update(1, feat, timestamp=1.0)
