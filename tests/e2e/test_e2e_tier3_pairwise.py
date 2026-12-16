"""Tier 3 E2E tests: Pairwise Cross-Feature Integration (13 tests across all 10 A1-A5 pairs)."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pytest

import gestures
from gestures import (
    DrawingStyle,
    DynamicTextComponent,
    FaceExpression,
    FaceModel,
    Frame,
    FrameBuffer,
    GestureState,
    HandModel,
    Image,
    ImageEnhancer,
    MLGestureClassifier,
    Model,
    OverlayManager,
    PoseAction,
    PoseModel,
    RuleBasedTemporalClassifier,
    TextComponent,
    Vision,
    VisionConfig,
    VisionPipeline,
    cli,
    estimate_head_pose,
    get_model_path,
    model_registry,
    swipe_right,
)
from gestures.packs import asl, numbers, static
from tests.e2e.helpers import (
    FakeVideoCapture,
    make_bgr_frame,
    make_face_points,
    make_hand_points,
    make_low_contrast_noisy_frame,
    make_pose_points,
    mp_face_payload,
    mp_hand_payload,
    mp_pose_payload,
)


def test_a1_a2_registry_model_load_with_bundled_assets(fake_mediapipe_tasks):
    """T3-01 (A1+A2): model_registry, get_model_path, and Model.load wire bundled tasks cleanly."""
    asset_map = {
        "hand": "hand_landmarker.task",
        "face": "face_landmarker.task",
        "pose": "pose_landmarker.task",
    }
    for task, filename in asset_map.items():
        assert task in model_registry
        expected_path = get_model_path(filename)
        assert expected_path.is_file()

        with Model.load(task, config=VisionConfig(landmark=True)) as model:
            assert model.task == task
            assert model.capabilities.landmarks is True
            assert model.model_path.resolve() == expected_path.resolve()
            res = model.infer(make_bgr_frame())
            assert res.task == task


def test_a1_a4_pack_registry_and_enum_filtering(fake_mediapipe_tasks):
    """T3-02 (A1+A4): Built-in packs compose cleanly and domain models respect enum filters."""
    combined = static.pack + numbers.pack + asl.pack
    assert "THUMBS_UP" in combined
    assert "0" in combined
    assert "B" in combined

    fake_mediapipe_tasks.set_hand_sequence(
        [mp_hand_payload([make_hand_points((True, False, False, False, False))])]
    )
    fake_mediapipe_tasks.set_face_sequence(
        [mp_face_payload([make_face_points()], [{"mouthSmileLeft": 0.9, "mouthSmileRight": 0.9}])]
    )
    fake_mediapipe_tasks.set_pose_sequence(
        [mp_pose_payload([make_pose_points("t_pose")])]
    )

    from gestures import HandGesture

    with HandModel(
        config=VisionConfig(gesture=True),
        enabled_gestures=[HandGesture.THUMBS_UP],
    ) as hm:
        hres = hm.infer(make_bgr_frame())
        assert hres.gesture == [HandGesture.THUMBS_UP]

    with FaceModel(
        config=VisionConfig(gesture=True),
        enabled_expressions=[FaceExpression.SURPRISE],
    ) as fm:
        fres = fm.infer(make_bgr_frame())
        assert fres.gesture == [FaceExpression.UNKNOWN]

    with PoseModel(
        config=VisionConfig(gesture=True),
        enabled_actions=[PoseAction.T_POSE],
    ) as pm:
        pres = pm.infer(make_bgr_frame())
        assert pres.gesture == [PoseAction.T_POSE]


def test_a2_a3_vision_config_enhancement_wires_preprocessing_into_model_infer(
    fake_mediapipe_tasks,
):
    """T3-03 (A2+A3): Vision.hand(enhance_image=True) wires ImageEnhancer and respects draw_on_enhanced."""
    dark_img = make_low_contrast_noisy_frame(120, 90)
    fake_mediapipe_tasks.set_hand_sequence([mp_hand_payload([])])

    v_raw = Vision.hand(config=VisionConfig(enhance_image=True, draw_on_enhanced=False))
    v_enh = Vision.hand(config=VisionConfig(enhance_image=True, draw_on_enhanced=True))
    try:
        assert len(v_raw.model().preprocessors) == 1
        res_raw = v_raw.process(dark_img)["hand"]
        res_enh = v_enh.process(dark_img)["hand"]

        assert np.array_equal(res_raw.image, dark_img)
        assert float(np.mean(res_enh.image)) > float(np.mean(dark_img))
    finally:
        v_raw.model().close()
        v_enh.model().close()


def test_a2_a4_vision_facade_event_subscription_across_multi_frame_sequence(
    fake_mediapipe_tasks,
):
    """T3-04 (A2+A4): Fluent Vision.on/on_any subscriptions fire across process() calls."""
    thumbs_up = make_hand_points((True, False, False, False, False), thumb_up=True)
    fake_mediapipe_tasks.set_hand_sequence(
        [
            mp_hand_payload([thumbs_up]),
            mp_hand_payload([]),
        ]
    )

    started: list[int] = []
    ended: list[str] = []

    v = (
        Vision.hand(packs=static.pack, tracking=True)
        .on("THUMBS_UP", GestureState.STARTED, lambda e: started.append(e.track_id))
        .on_any(GestureState.ENDED, lambda e: ended.append(e.gesture_name))
    )
    try:
        img = make_bgr_frame()
        v.process(img)
        v.process(img)
    finally:
        v.model().close()

    assert len(started) == 1
    assert ended == ["THUMBS_UP"]


def test_a2_a5_vision_runner_with_video_and_camera_inputs(
    fake_mediapipe_tasks,
    headless_cv2,
):
    """T3-05 (A2+A5): Vision.face().video() and Vision.pose().camera() stream through process_frame."""
    frame = make_bgr_frame(160, 120, value=25)
    headless_cv2.set_capture_factory(lambda src: FakeVideoCapture([frame], opened=True, source=src))
    headless_cv2.set_wait_keys([1, ord("q")])

    fake_mediapipe_tasks.set_face_sequence(
        [mp_face_payload([make_face_points()], [{"mouthSmileLeft": 0.9, "mouthSmileRight": 0.9}])]
    )
    v_face = Vision.face(landmarks=True, annotations=True)
    try:
        v_face.video("clip.mp4").run()
        assert len(headless_cv2.imshow_frames) >= 1
    finally:
        v_face.model().close()

    fake_mediapipe_tasks.set_pose_sequence([mp_pose_payload([make_pose_points("hands_up")])])
    v_pose = Vision.pose(landmarks=True, annotations=True)
    try:
        v_pose.camera(camera_id=0).run()
        assert len(headless_cv2.imshow_frames) >= 2
    finally:
        v_pose.model().close()


def test_a3_a4_pipeline_frame_buffer_and_temporal_engine_velocity(fake_mediapipe_tasks):
    """T3-06 (A3+A4): VisionPipeline FrameBuffer and RuleBasedTemporalClassifier process timestamped Frames."""
    frames_pts = [
        mp_hand_payload([make_hand_points((True, True, True, True, True), wrist=(0.2 + i * 0.08, 0.75, 0.0))])
        for i in range(4)
    ]
    fake_mediapipe_tasks.set_hand_sequence(frames_pts)

    temporal_clf = RuleBasedTemporalClassifier({"SWIPE_RIGHT": swipe_right}, min_frames=3)
    cfg = VisionConfig(gesture=True, tracking=True)
    with HandModel(config=cfg, gesture_pack=static.pack, temporal_classifier=temporal_clf) as hand:
        pipeline = VisionPipeline({"hand": hand}, buffer_size=10)
        img = make_bgr_frame(160, 120)

        last_res = None
        for i in range(4):
            frame = Frame(image=img, frame_id=i, timestamp=10.0 + i * 0.1, fps=10.0, source="sim")
            last_res = pipeline.process(frame)["hand"]

        assert len(pipeline.buffer) == 4
        assert pipeline.buffer.avg_fps == pytest.approx(10.0)
        assert last_res is not None
        assert last_res.gesture[0].name == "SWIPE_RIGHT"


def test_a3_a5_pipeline_preprocessing_with_overlay_manager_and_image_input(
    tmp_path: Path,
    fake_mediapipe_tasks,
    headless_cv2,
):
    """T3-07 (A3+A5): Image input -> VisionPipeline(lighting+denoise) -> OverlayManager renders clean output."""
    dark_path = tmp_path / "dark_hand.png"
    dark = make_low_contrast_noisy_frame(160, 120)
    assert cv2.imwrite(str(dark_path), dark)

    fake_mediapipe_tasks.set_hand_sequence(
        [mp_hand_payload([make_hand_points((False, True, True, False, False))])]
    )
    overlay = OverlayManager()
    overlay.add(TextComponent("E2E HUD", x=10, y=25, color="cyan"))
    overlay.add(DynamicTextComponent(lambda: "Active", x=10, y=55, color="green"))

    with HandModel(config=VisionConfig(landmark=True, gesture=True), gesture_pack=static.pack) as hand:
        pipeline = VisionPipeline({"hand": hand}, lighting=True, denoise=True)
        outputs: list[np.ndarray] = []

        def run_frame(frame: Frame) -> np.ndarray:
            annotated = pipeline.process_frame(frame)
            composed = overlay.draw(annotated)
            outputs.append(composed)
            return composed

        Image(str(dark_path)).run(process_fn=run_frame)

    assert len(outputs) == 1
    assert outputs[0].shape == dark.shape
    assert not np.array_equal(outputs[0], dark)


def test_a4_a5_events_drive_dynamic_overlay_and_drawing_style(fake_mediapipe_tasks):
    """T3-08 (A4+A5): HandModel events update dynamic HUD text alongside custom DrawingStyle."""
    fake_mediapipe_tasks.set_hand_sequence(
        [mp_hand_payload([make_hand_points((True, False, False, False, False))])]
    )
    hud_state = {"label": "NONE"}
    style = DrawingStyle(colorful_connections=False, bbox_color="cyan", annotation_color="yellow")

    cfg = VisionConfig(landmark=True, bbox=True, gesture=True, tracking=True, annotations=True)
    with HandModel(config=cfg, gesture_pack=static.pack, drawing_style=style) as hand:
        hand.events.on_any(GestureState.STARTED, lambda e: hud_state.__setitem__("label", e.gesture_name))
        overlay = OverlayManager()
        overlay.add(DynamicTextComponent(lambda: f"Gesture: {hud_state['label']}", x=15, y=40, color="cyan"))

        raw = np.zeros((200, 200, 3), dtype=np.uint8)
        res = hand.infer(raw)
        final_img = overlay.draw(res.image)

    assert hud_state["label"] == "THUMBS_UP"
    assert np.any(final_img > 0)


def test_a2_a4_face_model_blendshapes_and_geometric_head_pose(fake_mediapipe_tasks):
    """T3-09 (A2+A4 Face): FaceModel combines blendshapes, geometric fallback, and estimate_head_pose."""
    turned_face = make_face_points(mar=0.55, nose_dx=0.06)
    fake_mediapipe_tasks.set_face_sequence(
        [
            mp_face_payload([turned_face], [{"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8}]),
            mp_face_payload([turned_face], blendshapes=None),
        ]
    )

    with FaceModel(config=VisionConfig(landmark=True, gesture=True, tracking=True)) as fm:
        r1 = fm.infer(make_bgr_frame())
        assert r1.gesture == [FaceExpression.SMILE]
        pose1 = estimate_head_pose(r1.landmarks[0])
        assert set(pose1.keys()) == {"yaw", "pitch", "roll"}
        assert abs(pose1["yaw"]) > 0.0

        r2 = fm.infer(make_bgr_frame())
        assert r2.gesture == [FaceExpression.SURPRISE]


def test_a2_a4_ml_classifier_with_feature_extractor_and_events(fake_mediapipe_tasks):
    """T3-10 (A2+A4 Classifier): HandModel + MLGestureClassifier extracts features and fires lifecycle events."""

    class _IndexModel:
        def predict(self, vectors):
            assert len(vectors[0]) > 0
            return [0 for _ in vectors]

        def predict_proba(self, vectors):
            return [[0.88, 0.12] for _ in vectors]

    ml = MLGestureClassifier(_IndexModel(), label_map={0: "ML_GESTURE"})
    hand_pts = make_hand_points((False, True, False, False, False))
    fake_mediapipe_tasks.set_hand_sequence([mp_hand_payload([hand_pts]), mp_hand_payload([])])

    events: list[tuple[str, GestureState]] = []
    with HandModel(config=VisionConfig(gesture=True, tracking=True), classifier=ml) as hm:
        hm.events.on_any(GestureState.STARTED, lambda e: events.append((e.gesture_name, e.state)))
        hm.events.on_any(GestureState.ENDED, lambda e: events.append((e.gesture_name, e.state)))

        res1 = hm.infer(make_bgr_frame())
        assert res1.features is not None and len(res1.features) == 1
        assert res1.gesture[0].name == "ML_GESTURE"

        hm.infer(make_bgr_frame())

    assert events == [
        ("ML_GESTURE", GestureState.STARTED),
        ("ML_GESTURE", GestureState.ENDED),
    ]


def test_a3_a5_cli_demo_with_enhance_runs_headless_camera_pipeline(
    fake_mediapipe_tasks,
    headless_cv2,
):
    """T3-11 (A3+A5 CLI): cli.main(['demo', '--enhance']) measurably enhances frames vs non-enhanced demo."""
    frame = make_low_contrast_noisy_frame(160, 120)
    headless_cv2.set_capture_factory(lambda src: FakeVideoCapture([frame.copy()], opened=True, source=src))
    headless_cv2.set_wait_keys([ord("q")])
    fake_mediapipe_tasks.set_hand_sequence(
        [
            mp_hand_payload([make_hand_points((True, False, False, False, False))]),
            mp_hand_payload([make_hand_points((True, False, False, False, False))]),
        ]
    )

    base_args = [
        "demo",
        "--model",
        "hand",
        "--pack",
        "all",
        "--camera",
        "0",
        "--width",
        "160",
        "--height",
        "120",
    ]
    cli.main(base_args)

    headless_cv2.set_capture_factory(lambda src: FakeVideoCapture([frame.copy()], opened=True, source=src))
    headless_cv2.set_wait_keys([ord("q")])
    cli.main([*base_args, "--enhance"])

    assert len(fake_mediapipe_tasks.hand_instances) == 2
    raw_mp_rgb = fake_mediapipe_tasks.hand_instances[0].detect_calls[0].numpy_view().copy()
    enh_mp_rgb = fake_mediapipe_tasks.hand_instances[1].detect_calls[0].numpy_view().copy()
    assert not np.array_equal(enh_mp_rgb, raw_mp_rgb)
    assert float(np.mean(enh_mp_rgb)) > float(np.mean(raw_mp_rgb)) + 5.0
    assert all(cap.released for cap in headless_cv2.captures)


def test_a1_a5_cli_benchmark_executes_all_three_real_models(fake_mediapipe_tasks, capsys):
    """T3-12 (A1+A5 CLI): cli.main(['benchmark', '--frames', '2']) benchmarks all three real models."""
    cli.main(["benchmark", "--frames", "2"])
    out = capsys.readouterr().out

    assert "HandModel" in out
    assert "FaceModel" in out
    assert "PoseModel" in out
    assert "FPS" in out
    # 5 warmup + 2 benchmark frames = 7 detect calls per model
    assert len(fake_mediapipe_tasks.hand_instances[0].detect_calls) == 7
    assert len(fake_mediapipe_tasks.face_instances[0].detect_calls) == 7
    assert len(fake_mediapipe_tasks.pose_instances[0].detect_calls) == 7


def test_a1_a3_public_exports_config_enhancer_and_frame_buffer(fake_mediapipe_tasks):
    """T3-13 (A1+A3): Top-level A1 exports wire VisionConfig, ImageEnhancer, Frame, and FrameBuffer into VisionPipeline."""
    assert gestures.VisionPipeline is VisionPipeline
    assert gestures.ImageEnhancer is ImageEnhancer
    assert gestures.FrameBuffer is FrameBuffer

    low = make_low_contrast_noisy_frame(120, 90)
    enhancer = ImageEnhancer(denoise=True, lighting=True, auto_gamma=True)
    seen_means: list[float] = []

    def record_mean(img: np.ndarray) -> np.ndarray:
        seen_means.append(float(np.mean(img)))
        return img

    fake_mediapipe_tasks.set_hand_sequence(
        [mp_hand_payload([make_hand_points((True, False, False, False, False))])]
    )
    cfg = VisionConfig(landmark=True, gesture=True)
    with HandModel(config=cfg, gesture_pack=static.pack) as hand:
        pipeline = VisionPipeline(
            {"hand": hand},
            buffer_size=3,
            preprocessors=[enhancer, record_mean],
        )
        for i in range(4):
            frm = Frame(image=low, frame_id=i, timestamp=1.0 + i * 0.5, fps=2.0, source="a1_a3")
            res = pipeline.process(frm)
            assert res["hand"].task == "hand"

        assert len(pipeline.buffer) == 3
        assert [f.frame_id for f in pipeline.buffer] == [1, 2, 3]
        assert pipeline.buffer.avg_fps == pytest.approx(2.0)
        assert len(seen_means) == 4
        assert all(m > float(np.mean(low)) + 20.0 for m in seen_means)
