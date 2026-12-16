"""Tests for Phase 2 universal backend abstraction, Custom backend, and registry extensions."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import gestures
from gestures import (
    BackendCapabilities,
    BackendError,
    BackendInfo,
    BackendProtocol,
    BackendRegistry,
    BackendType,
    BaseBackend,
    BaseONNXBackend,
    BaseOpenVINOBackend,
    BasePyTorchBackend,
    BaseRemoteBackend,
    BaseTFLiteBackend,
    BaseVisionModel,
    CustomBackend,
    CustomModel,
    CustomVisionModel,
    FaceExpression,
    FaceModel,
    Frame,
    GesturesError,
    HandGesture,
    HandModel,
    Landmark,
    MediaPipeBackend,
    Model,
    ModelCapabilities,
    ModelLoadError,
    ModelRegistry,
    ModelSpec,
    PlaceholderBackend,
    PoseAction,
    PoseModel,
    UnsupportedBackendError,
    Vision,
    VisionConfig,
    VisionPipeline,
    VisionResult,
    backend_registry,
    model_registry,
)
from gestures.core.geometry import BaseLandmarks
from gestures.core.protocols import RendererProtocol


class _UserSubclassedModel(BaseVisionModel):
    """Genuine user-defined BaseVisionModel subclass for Custom backend duality tests."""

    task_name = "user-gesture"
    backend_name = "custom"
    supports_landmarks = True
    supports_gestures = True
    supports_annotation = True

    def load_model(self) -> None:
        self.load_calls = getattr(self, "load_calls", 0) + 1
        self.closed_handles = 0
        self.detector = SimpleNamespace(
            tag="user-subclass-handle",
            close=self._mark_closed,
        )

    def _mark_closed(self) -> None:
        self.closed_handles += 1

    def detect(self, image: np.ndarray) -> VisionResult:
        mean_val = float(np.mean(image))
        return VisionResult(
            detected=True,
            landmarks=[[Landmark(0.1, 0.2, 0.0), Landmark(0.8, 0.9, 0.0)]],
            gesture=["USER_OK"],
            confidence=[mean_val],
        )

    def draw(self, image: np.ndarray, _result: VisionResult, copy: bool = True) -> np.ndarray:
        canvas = image.copy() if copy else image
        canvas[0, 0] = (10, 20, 30)
        return canvas


class _ConcreteONNXTestBackend(BaseONNXBackend):
    """Simulated external ONNX backend subclassing BaseONNXBackend without touching core."""

    backend_info = BackendCapabilities(
        name="onnx",
        available=True,
        implemented=True,
        is_placeholder=False,
        supports_custom_models=True,
        supports_local_files=True,
        supports_batch=True,
        requires_model_path=False,
        supported_tasks=("hand", "custom-onnx"),
        supported_formats=(".onnx",),
        aliases=("onnxruntime", "ort"),
        description="Test ONNX backend implementation.",
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_count = 0

    def _load_backend(self) -> Any:
        return {"providers": self.providers, "path": self.model_path}

    def _infer_backend(self, image: Any, **_kwargs: Any) -> VisionResult:
        return VisionResult(
            detected=True,
            confidence=[float(np.max(image)) / 255.0],
            gesture=["ONNX_PING"],
            task=self.task,
        )

    def _close_backend(self, _handle: Any) -> None:
        self.closed_count += 1


class _ThirdPartyBackend(BaseBackend):
    """Independent custom backend class registered dynamically on BackendRegistry."""

    backend_name = "mock-runtime"
    backend_info = BackendCapabilities(
        name="mock-runtime",
        available=True,
        implemented=True,
        is_placeholder=False,
        supports_custom_models=True,
        supported_tasks=("object-zone",),
        description="Simulated third-party runtime backend.",
    )

    def _load_backend(self) -> Any:
        return SimpleNamespace(runtime="mock", closed=False)

    def _infer_backend(self, image: Any, **_kwargs: Any) -> VisionResult:
        return VisionResult(
            detected=True,
            confidence=[float(image.shape[0])],
            task=self.task,
        )

    def _close_backend(self, handle: Any) -> None:
        if handle is not None:
            handle.closed = True


# ---------------------------------------------------------------------------
# 1. Core Backend Contracts, Enums, Exceptions & Future Backend ABCs
# ---------------------------------------------------------------------------


def test_backend_enums_exceptions_and_abstract_contracts() -> None:
    assert BackendType.MEDIAPIPE.value == "mediapipe"
    assert BackendType.CUSTOM.value == "custom"
    assert BackendType.ONNX.value == "onnx"
    assert BackendType.PYTORCH.value == "pytorch"
    assert BackendType.TFLITE.value == "tflite"
    assert BackendType.OPENVINO.value == "openvino"
    assert BackendType.REMOTE.value == "remote"

    # Existing domain enum counts remain untouched.
    assert len(HandGesture) == 19
    assert len(FaceExpression) == 8
    assert len(PoseAction) == 11

    assert issubclass(BackendError, GesturesError)
    assert issubclass(UnsupportedBackendError, BackendError)
    assert BackendInfo is BackendCapabilities
    assert CustomVisionModel is CustomModel

    for abstract_cls in (
        BaseBackend,
        BaseONNXBackend,
        BasePyTorchBackend,
        BaseTFLiteBackend,
        BaseOpenVINOBackend,
        BaseRemoteBackend,
    ):
        assert inspect.isabstract(abstract_cls)
        assert issubclass(abstract_cls, BaseBackend)
        with pytest.raises(TypeError):
            abstract_cls()  # type: ignore[abstract]

    info = BackendCapabilities(
        name=" CustomRuntime ",
        aliases=("CR", "cr"),
        metadata={"tier": "test"},
    )
    assert info.name == "customruntime"
    assert info.aliases == ("cr", "cr")
    assert info.metadata["tier"] == "test"
    with pytest.raises(TypeError):
        info.metadata["tier"] = "mutated"  # type: ignore[index]


def test_future_placeholder_backends_raise_unsupported_error() -> None:
    reg = ModelRegistry()
    for backend_name in ("onnx", "pytorch", "tflite", "openvino", "remote"):
        info = reg.backends.info(backend_name)
        assert info.is_placeholder is True
        assert info.implemented is False
        assert info.available is False

        placeholder = reg.backends.create(backend_name)
        assert isinstance(placeholder, PlaceholderBackend)
        assert isinstance(placeholder, BackendProtocol)
        assert placeholder.is_loaded is False

        with pytest.raises(UnsupportedBackendError, match=backend_name):
            placeholder.load()

        with pytest.raises(UnsupportedBackendError, match=backend_name):
            Model.load("custom-task", backend=backend_name, registry=reg)

    # VisionConfig.backend also triggers backend resolution cleanly.
    with pytest.raises(UnsupportedBackendError, match="onnx"):
        Model.load("hand", config=VisionConfig(backend="onnx"))
    with pytest.raises(UnsupportedBackendError, match="onnx"):
        Vision.hand(config=VisionConfig(backend="onnx"))


# ---------------------------------------------------------------------------
# 2. Custom Backend & CustomModel (Callables, Objects, Loaders, Subclasses)
# ---------------------------------------------------------------------------


def test_custom_backend_callable_pipeline_and_lifecycle() -> None:
    draw_calls = 0

    def predict(image: np.ndarray) -> dict[str, Any]:
        return {
            "landmarks": [BaseLandmarks([Landmark(0.2, 0.3, 0.0), Landmark(0.6, 0.7, 0.0)])],
            "confidence": [float(np.mean(image))],
            "gesture": ["WAVE"],
        }

    def draw_overlay(image: np.ndarray, _result: VisionResult, copy: bool = True) -> np.ndarray:
        nonlocal draw_calls
        draw_calls += 1
        out = image.copy() if copy else image
        out[0, 0] = (99, 88, 77)
        return out

    reg = ModelRegistry()
    reg.register_custom(
        "wave-detector",
        infer_fn=predict,
        draw_fn=draw_overlay,
        capabilities={"landmarks": True, "gestures": True, "annotation": True},
        description="Callable wave detector",
    )

    image = np.full((6, 6, 3), 12, dtype=np.uint8)
    frame = Frame.from_image(image, source="unit", frame_id=3)

    model = Model.load(
        "wave-detector",
        config=VisionConfig(bbox=True, gesture=True, annotations=True),
        registry=reg,
    )
    assert isinstance(model, CustomModel)
    assert model.task == "wave-detector"
    assert model.backend == "custom"
    assert model.capabilities == ModelCapabilities(
        task="wave-detector",
        landmarks=True,
        tracking=False,
        gestures=True,
        temporal=False,
        multi_object=False,
        annotation=True,
    )

    # Frame input + ndarray input + VisionPipeline compatibility without double-draw.
    res_frame = model.infer(frame)
    assert res_frame.detected is True
    assert res_frame.task == "wave-detector"
    assert res_frame.confidence == [12.0]
    assert res_frame.gesture == ["WAVE"]
    assert res_frame.bbox is not None and len(res_frame.bbox) == 1
    assert res_frame.image is not None and tuple(res_frame.image[0, 0]) == (99, 88, 77)

    pipeline = VisionPipeline({"wave": model})
    annotated = pipeline.process_frame(image)
    assert tuple(annotated[0, 0]) == (99, 88, 77)
    assert draw_calls == 2  # once in model.infer, once in pipeline.process_frame

    pipeline.close()
    assert model.raw is None
    with pytest.raises(RuntimeError, match="closed vision model"):
        model.infer(image)


def test_custom_backend_loader_path_validation_and_idempotent_close(tmp_path: Path) -> None:
    weights_file = tmp_path / "custom_weights.bin"
    weights_file.write_bytes(b"weights-v1")
    missing_file = tmp_path / "does_not_exist.bin"

    load_log: list[Path | None] = []
    close_log: list[Any] = []

    class _LoadedPredictor:
        def __init__(self, path: Path | None) -> None:
            self.path = path
            self.closed = False

        def predict(self, image: np.ndarray) -> VisionResult:
            return VisionResult(detected=True, confidence=[float(image.sum())])

    def loader_fn(model_path: Path | None, _config: VisionConfig) -> _LoadedPredictor:
        load_log.append(model_path)
        return _LoadedPredictor(model_path)

    def close_fn(handle: _LoadedPredictor) -> None:
        handle.closed = True
        close_log.append(handle)

    with pytest.raises(ModelLoadError, match="not found"):
        CustomModel(
            model_path=missing_file,
            loader=loader_fn,
            validate_model_path=True,
        )

    model = CustomModel(
        model_path=weights_file,
        config=VisionConfig(),
        loader=loader_fn,
        close_fn=close_fn,
        validate_model_path=True,
        task="file-backed-custom",
    )
    handle = model.raw
    assert isinstance(handle, _LoadedPredictor)
    assert load_log == [weights_file]

    with model:
        result = model.infer(np.ones((2, 2, 3), dtype=np.uint8))
        assert result.detected is True
        assert result.confidence == [12.0]
        assert result.task == "file-backed-custom"

    # Idempotent close: already closed by context manager exit.
    model.close()
    assert handle.closed is True
    assert len(close_log) == 1
    assert model.raw is None
    with pytest.raises(RuntimeError, match="closed"):
        model.annotate(np.zeros((2, 2, 3), dtype=np.uint8), result)
    with pytest.raises(RuntimeError, match="closed"):
        with model:
            pass


def test_custom_backend_object_handle_and_normalizer_and_error_guards() -> None:
    class _ObjectDetector:
        def __init__(self) -> None:
            self.close_calls = 0

        def detect(self, image: np.ndarray) -> tuple[str, int]:
            return ("raw-tag", int(image.shape[1]))

        def close(self) -> None:
            self.close_calls += 1

    detector = _ObjectDetector()
    model = CustomModel(
        model=detector,
        normalizer=lambda raw: VisionResult(detected=True, gesture=[raw[0]], confidence=[float(raw[1])]),
        task="normalized-object",
    )
    assert model.raw is detector
    out = model.infer(np.zeros((4, 7, 3), dtype=np.uint8))
    assert out.gesture == ["raw-tag"]
    assert out.confidence == [7.0]
    model.close()
    model.close()
    assert detector.close_calls == 1

    # Loader + two-arg infer_fn(handle, image) signature support.
    model_with_handle = CustomModel(
        loader=lambda: {"bias": 5.0},
        infer_fn=lambda handle, img: VisionResult(
            detected=True,
            confidence=[handle["bias"] + float(img[0, 0, 0])],
        ),
        task="handle-infer",
    )
    res = model_with_handle.infer(np.full((2, 2, 3), 3, dtype=np.uint8))
    assert res.confidence == [8.0]
    model_with_handle.close()

    # Error handling for invalid configs and bad outputs.
    with pytest.raises(BackendError):
        CustomBackend()

    bad_normalizer_model = CustomModel(
        infer_fn=lambda _img: 123,
        normalizer=lambda _raw: "not-a-vision-result",  # type: ignore[arg-type, return-value]
    )
    with pytest.raises(TypeError, match="VisionResult"):
        bad_normalizer_model.infer(np.zeros((2, 2, 3), dtype=np.uint8))

    bad_output_model = CustomModel(infer_fn=lambda _img: {"unsupported_field": 1})
    with pytest.raises(TypeError, match="unsupported VisionResult keys"):
        bad_output_model.infer(np.zeros((2, 2, 3), dtype=np.uint8))

    # Failure inside close_fn still transitions backend/model to closed state.
    def failing_close(_handle: Any) -> None:
        raise OSError("simulated cleanup failure")

    faulty = CustomModel(infer_fn=lambda _img: None, close_fn=failing_close)
    with pytest.raises(OSError, match="simulated cleanup failure"):
        faulty.close()
    assert faulty.raw is None
    faulty.close()  # idempotent on repeat call
    with pytest.raises(RuntimeError, match="closed"):
        faulty.infer(np.zeros((1, 1, 3), dtype=np.uint8))


def test_user_base_vision_model_subclass_with_custom_backend_and_facade() -> None:
    reg = ModelRegistry()
    reg.register_custom("user-subclass", model=_UserSubclassedModel, description="User subclass")

    loaded = Model.load("user-subclass", registry=reg)
    assert isinstance(loaded, _UserSubclassedModel)
    assert loaded.backend == "custom"
    assert loaded.task == "user-gesture"

    img = np.full((3, 3, 3), 10, dtype=np.uint8)
    result = loaded.infer(img)
    assert result.detected is True
    assert result.gesture == ["USER_OK"]
    assert result.confidence == [10.0]

    # Vision.custom supports both BaseVisionModel subclass and callable backends,
    # and VisionPipeline runs them seamlessly together.
    vis_cls = Vision.custom(model=_UserSubclassedModel, task="user-cls")
    vis_fn = Vision.custom(
        task="fn-task",
        infer_fn=lambda im: VisionResult(detected=True, confidence=[float(im.shape[0])]),
    )
    pipe = VisionPipeline({"sub": vis_cls.model("user-cls"), "fn": vis_fn.model("fn-task")})
    pipe_results = pipe.process(img)
    assert pipe_results["sub"].gesture == ["USER_OK"]
    assert pipe_results["fn"].confidence == [3.0]

    pipe.close()
    vis_cls.close()
    vis_fn.close()
    loaded.close()
    assert loaded.closed_handles == 1


# ---------------------------------------------------------------------------
# 3. Universal Backend Extensibility & Multi-Backend Registry Dispatch
# ---------------------------------------------------------------------------


def test_plugging_external_and_future_backends_without_modifying_core() -> None:
    reg = ModelRegistry()

    # 1) Activate extensible future backend 'onnx' using a BaseONNXBackend subclass.
    reg.register_backend("onnx", _ConcreteONNXTestBackend)
    onnx_info = reg.backends.info("onnxruntime")  # alias lookup
    assert onnx_info.implemented is True
    assert onnx_info.is_placeholder is False
    assert "onnx" in reg.backends.implemented

    # Duplicate active backend registration without overwrite=True fails loudly.
    with pytest.raises(ValueError, match="already registered"):
        reg.register_backend("onnx", _ConcreteONNXTestBackend)

    # Register an ONNX variant alongside a default task without breaking default.
    reg.register("demo-task", _UserSubclassedModel, backend="custom")
    reg.register("demo-task", lambda config=None, model_path=None: CustomModel(
        model_path=model_path,
        config=config,
        task="demo-task",
        backend="onnx",
        backend_registry=reg.backends,
    ), backend="onnx")

    assert reg.backends_for("demo-task") == ("custom", "onnx")
    assert reg.supports_backend("demo-task", "onnxruntime") is True

    default_model = Model.load("demo-task", registry=reg)
    onnx_model = Model.load("demo-task", backend="onnx", registry=reg)
    assert default_model.backend == "custom"
    assert onnx_model.backend == "onnx"
    assert isinstance(onnx_model.detector, _ConcreteONNXTestBackend)

    img = np.full((5, 5, 3), 255, dtype=np.uint8)
    onnx_res = onnx_model.infer(img)
    assert onnx_res.detected is True
    assert onnx_res.gesture == ["ONNX_PING"]
    assert onnx_res.confidence == [1.0]

    # 2) Register an arbitrary third-party backend and resolve via Model.load / Vision.load / VisionPipeline.from_registry.
    reg.register_backend("mock-runtime", _ThirdPartyBackend)
    with Vision.load("object-zone", backend="mock-runtime", registry=reg) as vis:
        res = vis.process(img)
        assert res["object-zone"].confidence == [5.0]
        assert vis.model("object-zone").backend == "mock-runtime"

    with VisionPipeline.from_registry(
        {"demo": "onnx", "zone": "mock-runtime"},
        registry=reg,
    ) as pipe:
        batch = pipe.process(img)
        assert batch["demo"].gesture == ["ONNX_PING"]
        assert batch["zone"].confidence == [5.0]

    specs = reg.list_models(backend="onnx")
    assert len(specs) == 1 and specs[0].name == "demo-task"

    reg.unregister("demo-task", backend="onnx")
    assert reg.backends_for("demo-task") == ("custom",)

    default_model.close()
    onnx_model.close()


# ---------------------------------------------------------------------------
# 4. MediaPipe Default Detection & Public Surface Preservation
# ---------------------------------------------------------------------------


def test_mediapipe_defaults_preserved_and_mediapipe_backend_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mediapipe as mp

    class _StubLandmarker:
        def __init__(self, payload: Any) -> None:
            self._payload = payload
            self.closed = False

        def detect(self, _mp_image: Any) -> Any:
            return self._payload

        def close(self) -> None:
            self.closed = True

    hand_payload = SimpleNamespace(
        hand_landmarks=[[SimpleNamespace(x=0.25, y=0.5, z=0.0)]],
        handedness=[[SimpleNamespace(category_name="Right")]],
    )
    empty_payload = SimpleNamespace(
        hand_landmarks=[],
        handedness=[],
        face_landmarks=[],
        face_blendshapes=[],
        pose_landmarks=[],
    )

    monkeypatch.setattr(
        mp.tasks.vision.HandLandmarker,
        "create_from_options",
        staticmethod(lambda _opts: _StubLandmarker(hand_payload)),
    )
    monkeypatch.setattr(
        mp.tasks.vision.FaceLandmarker,
        "create_from_options",
        staticmethod(lambda _opts: _StubLandmarker(empty_payload)),
    )
    monkeypatch.setattr(
        mp.tasks.vision.PoseLandmarker,
        "create_from_options",
        staticmethod(lambda _opts: _StubLandmarker(empty_payload)),
    )

    # Default global registry entries remain MediaPipe.
    for task_name, expected_cls in (
        ("hand", HandModel),
        ("face", FaceModel),
        ("pose", PoseModel),
    ):
        spec = model_registry.get_spec(task_name)
        assert spec.backend == "mediapipe"
        assert model_registry.get_factory(task_name) is expected_cls

    hand = Model.load("hand", config=VisionConfig(tracking=False))
    face = Model.load("face", backend="mediapipe", config=VisionConfig(tracking=False))
    pose = Model.load("pose", config=VisionConfig(backend="mediapipe", tracking=False))
    assert isinstance(hand, HandModel)
    assert isinstance(face, FaceModel)
    assert isinstance(pose, PoseModel)
    assert hand.backend == "mediapipe"
    assert face.backend == "mediapipe"
    assert pose.backend == "mediapipe"

    hand_res = hand.infer(np.zeros((8, 8, 3), dtype=np.uint8))
    assert hand_res.detected is True
    assert hand_res.handedness == ["Right"]

    with Vision.hand(tracking=False) as v_hand, Vision.face(tracking=False) as v_face, Vision.pose(tracking=False) as v_pose:
        assert v_hand.model().backend == "mediapipe"
        assert v_face.model().backend == "mediapipe"
        assert v_pose.model().backend == "mediapipe"

    # MediaPipeBackend can also be used directly via backend_registry.
    assert "mediapipe" in backend_registry.implemented
    mp_backend = backend_registry.create("mediapipe", task="hand", config=VisionConfig())
    assert isinstance(mp_backend, MediaPipeBackend)
    with mp_backend:
        mp_result = mp_backend.detect(np.zeros((8, 8, 3), dtype=np.uint8))
        assert isinstance(mp_result, VisionResult)
        assert mp_result.task == "hand"
        assert mp_result.detected is True
        assert mp_result.handedness == ["Right"]

    hand.close()
    face.close()
    pose.close()

    # MediaPipe*Detector classes remain isolated from top-level gestures.__all__.
    for hidden in (
        "MediaPipeHandDetector",
        "MediaPipeFaceDetector",
        "MediaPipePoseDetector",
        "MediaPipeLandmarkerDetector",
    ):
        assert hidden not in gestures.__all__


# ---------------------------------------------------------------------------
# 5. Regression Tests for Verification Findings (Iteration 2)
# ---------------------------------------------------------------------------


def test_subclassing_future_backend_under_new_name_and_aliases_handling() -> None:
    class _SimpleONNXSubclass(BaseONNXBackend):
        def _load_backend(self) -> Any:
            return {"loaded": True}

        def _infer_backend(self, image: Any, **_kwargs: Any) -> VisionResult:
            return VisionResult(detected=True, confidence=[float(image.shape[0])])

    # 1) Default aliases=None under a new name: no collision with 'onnx' aliases, implemented/available=True.
    reg1 = ModelRegistry()
    reg1.register_backend("my_onnx", _SimpleONNXSubclass)
    info1 = reg1.backends.info("my_onnx")
    assert info1.name == "my_onnx"
    assert info1.implemented is True
    assert info1.available is True
    assert info1.is_placeholder is False
    assert info1.aliases == ()
    assert "my_onnx" in reg1.backends.implemented
    assert reg1.backends.resolve_name("onnxruntime") == "onnx"

    # 2) Explicit aliases=(): clears inherited aliases even when registering under canonical 'onnx'.
    reg2 = ModelRegistry()
    reg2.register_backend("my_onnx", _SimpleONNXSubclass, aliases=())
    assert reg2.backends.info("my_onnx").aliases == ()
    assert reg2.backends.info("my_onnx").implemented is True
    assert reg2.backends.info("my_onnx").available is True

    reg_canonical_clear = ModelRegistry()
    reg_canonical_clear.register_backend("onnx", _SimpleONNXSubclass, aliases=())
    assert reg_canonical_clear.backends.info("onnx").aliases == ()
    assert "onnxruntime" not in reg_canonical_clear.backends

    # 3) Custom aliases=("my_ort",): resolves cleanly and stays implemented/available=True.
    reg3 = ModelRegistry()
    reg3.register_backend("my_onnx", _SimpleONNXSubclass, aliases=("my_ort",))
    info3 = reg3.backends.info("my_ort")
    assert info3.name == "my_onnx"
    assert info3.aliases == ("my_ort",)
    assert info3.implemented is True
    assert info3.available is True
    assert "my_onnx" in reg3.backends.implemented

    # Explicit info override is still respected.
    reg4 = ModelRegistry()
    reg4.register_backend(
        "disabled_onnx",
        _SimpleONNXSubclass,
        info=BackendCapabilities(name="disabled_onnx", available=False, implemented=False),
    )
    assert reg4.backends.info("disabled_onnx").implemented is False
    assert reg4.backends.info("disabled_onnx").available is False


def test_model_registry_overwrite_restore_does_not_leak_custom_slot() -> None:
    reg = ModelRegistry()
    reg.register("hand", HandModel, backend="mediapipe", task="hand", default=True)

    def fake_hand(*, config: VisionConfig, **_kwargs: Any) -> Any:
        return SimpleNamespace(config=config, mocked=True)

    reg.register("hand", fake_hand, overwrite=True)
    assert reg.create("hand", config=VisionConfig()).mocked is True

    reg.register("hand", HandModel, overwrite=True)
    assert reg.backends_for("hand") == ("mediapipe",)
    assert reg.get_factory("hand") is HandModel

    custom_hand = reg.create(
        "hand",
        backend="custom",
        infer_fn=lambda img: VisionResult(detected=True, confidence=[float(img.shape[0])]),
    )
    assert isinstance(custom_hand, CustomModel)
    res = custom_hand.infer(np.zeros((4, 4, 3), dtype=np.uint8))
    assert res.confidence == [4.0]
    custom_hand.close()

    # Explicit custom registration alongside mediapipe must remain intact across mediapipe overwrite.
    reg.register("hand", lambda **_kw: "explicit-custom", backend="custom")
    assert reg.backends_for("hand") == ("custom", "mediapipe")
    reg.register("hand", HandModel, overwrite=True)
    assert reg.backends_for("hand") == ("custom", "mediapipe")
    assert reg.create("hand", backend="custom") == "explicit-custom"


def test_base_vision_model_does_not_double_infer_on_internal_type_error() -> None:
    calls = 0

    def counting_infer(_image: np.ndarray) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"bad_key": 1}

    model = CustomModel(infer_fn=counting_infer)
    with pytest.raises(TypeError, match="unsupported VisionResult keys"):
        model.infer(np.zeros((2, 2, 3), dtype=np.uint8))
    assert calls == 1

    # Also verify kwargs path does not re-run detect() on internal TypeError.
    calls = 0
    with pytest.raises(TypeError, match="unsupported VisionResult keys"):
        model.infer(np.zeros((2, 2, 3), dtype=np.uint8), extra_flag=True)
    assert calls == 1
    model.close()


def test_custom_model_mapping_task_alias_resolution_and_renderer_protocol() -> None:
    # 1) Mapping capabilities["task"] overrides task parameter in model.capabilities.task.
    cap_model = CustomModel(
        infer_fn=lambda _img: None,
        task="alpha",
        capabilities={"task": "beta", "landmarks": True},
    )
    assert cap_model.capabilities.task == "beta"
    assert cap_model.capabilities.landmarks is True
    cap_model.close()

    # 2) Alias resolution in CustomModel.load_model forwards _custom_backend_kwargs.
    alias_model = CustomModel(
        backend="user",
        backend_registry=backend_registry,
        infer_fn=lambda img: VisionResult(detected=True, confidence=[float(img.shape[1])]),
    )
    assert alias_model.backend == "custom"
    assert alias_model.infer(np.zeros((2, 5, 3), dtype=np.uint8)).confidence == [5.0]
    alias_model.close()

    # 3) RendererProtocol (.draw) works seamlessly in CustomModel.draw.
    class _ProtocolRenderer:
        def __init__(self) -> None:
            self.draw_calls = 0

        def draw(
            self,
            image: np.ndarray,
            result: VisionResult,
            style: Any = None,
            copy: bool = True,
        ) -> np.ndarray:
            _ = (result, style)
            self.draw_calls += 1
            out = image.copy() if copy else image
            out[0, 0] = (1, 2, 3)
            return out

    renderer = _ProtocolRenderer()
    assert isinstance(renderer, RendererProtocol)
    draw_model = CustomModel(
        infer_fn=lambda _img: VisionResult(detected=True),
        renderer=renderer,
    )
    res = draw_model.infer(np.zeros((3, 3, 3), dtype=np.uint8))
    assert renderer.draw_calls == 1
    assert res.image is not None and tuple(res.image[0, 0]) == (1, 2, 3)
    draw_model.close()
