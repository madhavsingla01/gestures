"""E2E tests for Capability Area A2: Vision Facade & Model Lifecycle."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from gestures import (
    BasePostprocessor,
    BasePreprocessor,
    BaseVisionModel,
    FaceExpression,
    FaceModel,
    Frame,
    GestureState,
    HandModel,
    Model,
    ModelLoadError,
    PoseAction,
    PoseModel,
    Vision,
    VisionConfig,
    VisionResult,
    model_registry,
)
from gestures.input.camera import Camera
from gestures.input.image import Image
from gestures.input.video import Video
from gestures.packs import static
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


def test_vision_hand_face_pose_facades_construct_and_infer(fake_mediapipe_tasks):
    """T1-A2-1: Vision.hand/face/pose build real models and return keyed VisionResults."""
    fake_mediapipe_tasks.set_hand_sequence(
        [mp_hand_payload([make_hand_points((True, False, False, False, False))])]
    )
    fake_mediapipe_tasks.set_face_sequence(
        [mp_face_payload([make_face_points()], [{"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8}])]
    )
    fake_mediapipe_tasks.set_pose_sequence(
        [mp_pose_payload([make_pose_points("hands_up")])]
    )

    img = make_bgr_frame()
    v_hand = Vision.hand(packs=static.pack)
    v_face = Vision.face()
    v_pose = Vision.pose()
    try:
        res_h = v_hand.process(img)
        res_f = v_face.process(img)
        res_p = v_pose.process(img)

        assert res_h["hand"].detected is True
        assert res_h["hand"].task == "hand"
        assert res_h["hand"].gesture[0].name == "THUMBS_UP"

        assert res_f["face"].detected is True
        assert res_f["face"].task == "face"
        assert res_f["face"].gesture == [FaceExpression.SMILE]

        assert res_p["pose"].detected is True
        assert res_p["pose"].task == "pose"
        assert res_p["pose"].gesture == [PoseAction.HANDS_UP]
    finally:
        v_hand.model().close()
        v_face.model().close()
        v_pose.model().close()


def test_model_load_infer_annotate_and_capabilities_for_all_tasks(fake_mediapipe_tasks):
    """T1-A2-2: Model.load supports hand/face/pose infer, annotate, and capabilities."""
    fake_mediapipe_tasks.set_hand_sequence([mp_hand_payload([make_hand_points((False, True, True, False, False))])])
    fake_mediapipe_tasks.set_face_sequence([mp_face_payload([make_face_points()])])
    fake_mediapipe_tasks.set_pose_sequence([mp_pose_payload([make_pose_points("t_pose")])])

    img = make_bgr_frame(240, 180, value=20)
    frame = Frame.from_image(img, source="e2e")
    cfg = VisionConfig(landmark=True, bbox=True, gesture=True, annotations=True)

    for task in ("hand", "face", "pose"):
        with Model.load(task, config=cfg) as model:
            assert model.task == task
            assert model.backend == "mediapipe"
            assert model.capabilities.task == task
            assert model.capabilities.landmarks is True
            assert model.capabilities.annotation is True

            result = model.infer(frame)
            assert isinstance(result, VisionResult)
            assert result.detected is True
            assert result.task == task

            annotated = model.annotate(img, result)
            assert isinstance(annotated, np.ndarray)
            assert annotated.shape == img.shape
            assert not np.array_equal(annotated, img)


def test_model_context_manager_and_idempotent_close_release_backend(fake_mediapipe_tasks):
    """T1-A2-3: Context manager and repeated close() release backend at most once."""
    fake_mediapipe_tasks.set_hand_sequence([mp_hand_payload([make_hand_points()])])

    with HandModel(config=VisionConfig(landmark=True)) as model:
        res = model.infer(make_bgr_frame())
        assert res.detected is True
        stub = fake_mediapipe_tasks.hand_instances[-1]
        assert stub.close_calls == 0

    assert stub.close_calls == 1
    # Second close must be idempotent
    model.close()
    assert stub.close_calls == 1


def test_vision_config_options_propagate_to_detector_and_outputs(fake_mediapipe_tasks):
    """T1-A2-4: VisionConfig flags propagate to MediaPipe options and VisionResult."""
    h1 = make_hand_points((True, False, False, False, False), wrist=(0.25, 0.75, 0.0))
    h2 = make_hand_points((False, True, True, False, False), wrist=(0.75, 0.75, 0.0))
    fake_mediapipe_tasks.set_hand_sequence(
        [mp_hand_payload([h1, h2], handedness=["Left", "Right"])]
    )

    cfg = VisionConfig(
        landmark=True,
        bbox=True,
        gesture=True,
        annotations=True,
        tracking=True,
        max_objects=2,
        confidence=0.75,
    )
    with HandModel(config=cfg, gesture_pack=static.pack) as model:
        opts = fake_mediapipe_tasks.hand_instances[-1].options
        assert opts.num_hands == 2
        assert opts.min_hand_detection_confidence == pytest.approx(0.75)

        res = model.infer(make_bgr_frame())
        assert res.detected is True
        assert len(res.landmarks) == 2
        assert len(res.bbox) == 2
        assert [g.name for g in res.gesture] == ["THUMBS_UP", "PEACE_SIGN"]
        assert len(res.track_ids) == 2
        assert res.image is not None


def test_custom_model_registration_and_load_via_registry():
    """T1-A2-5: Custom BaseVisionModel registered in model_registry works via Model.load."""

    class _ScalePreprocessor(BasePreprocessor):
        def process(self, image: np.ndarray) -> np.ndarray:
            return np.clip(image.astype(np.int16) + 10, 0, 255).astype(np.uint8)

    class _TagPostprocessor(BasePostprocessor):
        def process(self, result: VisionResult) -> VisionResult:
            result.handedness = ["CustomTagged"]
            return result

    class _CustomModel(BaseVisionModel):
        task_name = "custom_task"
        backend_name = "custom_backend"

        def load_model(self) -> None:
            from types import SimpleNamespace

            self.closed_flag = False
            self.model = SimpleNamespace(close=lambda: setattr(self, "closed_flag", True))

        def detect(self, image: np.ndarray) -> VisionResult:
            return VisionResult(
                detected=True,
                confidence=[float(np.mean(image))],
            )

    model_registry.register(
        "custom_task",
        lambda *, config, model_path=None, **kw: _CustomModel(
            model_path=model_path,
            config=config,
            preprocessors=[_ScalePreprocessor()],
            postprocessors=[_TagPostprocessor()],
            **kw,
        ),
    )

    base_img = np.full((32, 32, 3), 50, dtype=np.uint8)
    with Model.load("custom_task") as m:
        assert m.backend == "custom_backend"
        res = m.infer(base_img)
        assert res.task == "custom_task"
        assert res.confidence[0] == pytest.approx(60.0)
        assert res.handedness == ["CustomTagged"]
    assert m.closed_flag is True


def test_vision_facade_runner_bindings_and_model_escape_hatch(fake_mediapipe_tasks):
    """T1-A2-6: Vision exposes underlying models and binds Camera/Video/Image runners."""
    v = Vision.hand(packs=static.pack)
    try:
        assert isinstance(v.model(), HandModel)
        assert isinstance(v.model("hand"), HandModel)

        cam_runner = v.camera(camera_id=0, width=320, height=240)
        vid_runner = v.video("sample.mp4", loop=True)
        img_runner = v.image("frame.png")

        assert isinstance(cam_runner.source, Camera)
        assert cam_runner.vision is v
        assert isinstance(vid_runner.source, Video)
        assert vid_runner.source.loop is True
        assert isinstance(img_runner.source, Image)
    finally:
        v.model().close()


# ---------------------------------------------------------------------------
# Tier 2 — Boundary, Corner-Case & Error Handling (6 tests)
# ---------------------------------------------------------------------------


def test_model_load_unknown_task_and_non_model_factory_errors():
    """T2-A2-1: Model.load rejects unknown tasks and factories returning non-BaseVisionModel."""
    with pytest.raises(KeyError):
        Model.load("nonexistent-task")

    model_registry.register("bad_factory", lambda **_kw: object())
    with pytest.raises(TypeError):
        Model.load("bad_factory")


def test_hand_face_pose_missing_model_path_raises_model_load_error(tmp_path: Path):
    """T2-A2-2: HandModel, FaceModel, and PoseModel raise ModelLoadError on missing files."""
    missing = tmp_path / "missing_model.task"
    cfg = VisionConfig()

    with pytest.raises(ModelLoadError):
        HandModel(config=cfg, model_path=missing)
    with pytest.raises(ModelLoadError):
        FaceModel(config=cfg, model_path=missing)
    with pytest.raises(ModelLoadError):
        PoseModel(config=cfg, model_path=missing)


def test_closed_model_rejects_infer_process_and_reenter(fake_mediapipe_tasks):
    """T2-A2-3: Closed model raises RuntimeError on infer(), process(), and __enter__()."""
    model = HandModel(config=VisionConfig())
    model.close()

    with pytest.raises(RuntimeError):
        model.infer(make_bgr_frame())
    with pytest.raises(RuntimeError):
        model.process(make_bgr_frame())
    with pytest.raises(RuntimeError):
        with model:
            pass


def test_vision_hand_rejects_both_packs_and_gesture_pack_and_missing_events(
    fake_mediapipe_tasks,
):
    """T2-A2-4: Vision validates ambiguous packs, missing events, and missing model keys."""
    with pytest.raises(ValueError):
        Vision.hand(packs=static.pack, gesture_pack=static.pack)

    plain_vision = Vision({"custom": object()})
    with pytest.raises(TypeError):
        plain_vision.on("THUMBS_UP", GestureState.STARTED, lambda _e: None, model="custom")
    with pytest.raises(TypeError):
        plain_vision.on_any(GestureState.STARTED, lambda _e: None, model="custom")
    with pytest.raises(KeyError):
        plain_vision.model("missing")

    empty_vision = Vision({})
    with pytest.raises(KeyError):
        empty_vision.model()


def test_vision_config_preserves_explicit_flags_under_facade_overrides(
    fake_mediapipe_tasks,
):
    """T2-A2-5: Vision facade copies caller config and honors explicit overrides cleanly."""
    caller_cfg = VisionConfig(tracking=False, landmark=True)
    v1 = Vision.hand(config=caller_cfg)
    v2 = Vision.hand(config=caller_cfg, tracking=True, enhance_image=True)
    try:
        assert v1.model().config.tracking is False
        assert v2.model().config.tracking is True
        assert v2.model().config.enhance_image is True
        assert v2.model().config.lighting_correction is True
        assert v2.model().config.noise_reduction is True
        # Original caller config must not be mutated
        assert caller_cfg.tracking is False
        assert caller_cfg.enhance_image is False
    finally:
        v1.model().close()
        v2.model().close()


def test_empty_detections_and_postprocessor_type_enforcement(fake_mediapipe_tasks):
    """T2-A2-6: Empty MediaPipe outputs return detected=False; bad postprocessor raises TypeError."""
    fake_mediapipe_tasks.set_hand_sequence([mp_hand_payload([])])
    fake_mediapipe_tasks.set_face_sequence([mp_face_payload([])])
    fake_mediapipe_tasks.set_pose_sequence([mp_pose_payload([])])

    cfg = VisionConfig(landmark=True, bbox=True, gesture=True, tracking=True, annotations=True)
    img = make_bgr_frame()
    for task in ("hand", "face", "pose"):
        with Model.load(task, config=cfg) as m:
            res = m.infer(img)
            assert res.detected is False
            assert res.landmarks is None
            assert res.bbox is None

    with HandModel(config=VisionConfig(), postprocessors=[lambda _res: {"bad": True}]) as bad_m:
        with pytest.raises(TypeError):
            bad_m.infer(img)
