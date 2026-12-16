"""Root-level thorough tests for root modules, gestures.core, and gestures.models."""

from __future__ import annotations

import hashlib
import http.server
import io
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from gestures import Vision, camera_diagnostics, cli
from gestures.core.advanced_tracker import (
    AdvancedTracker,
    PersonAssociator,
    evaluate_track_continuity,
    linear_sum_assignment_min_cost,
)
from gestures.core.backend import (
    BackendCapabilities,
    BackendRegistry,
    BaseBackend,
    BaseONNXBackend,
    BaseOpenVINOBackend,
    BasePyTorchBackend,
    BaseRemoteBackend,
    BaseTFLiteBackend,
    CustomBackend,
    ModelSpec,
    PlaceholderBackend,
    normalize_backend_name,
)
from gestures.core.base_model import BaseVisionModel
from gestures.core.capabilities import (
    ActionCapability,
    BBoxCapability,
    DrawingCapability,
    ExpressionCapability,
    GestureCapability,
    LandmarkCapability,
    ModelCapabilities,
)
from gestures.core.config import VisionConfig
from gestures.core.custom_model import CustomModel
from gestures.core.devices import discover_devices, evaluate_precision_parity, select_device
from gestures.core.events import EventManager, GestureEvent, GestureEventTracker, GestureState
from gestures.core.exceptions import BackendError, GesturesError, ModelLoadError, UnsupportedBackendError
from gestures.core.filters import ExponentialFilter, OneEuroFilter, PerTrackLandmarkFilter
from gestures.core.frame import Frame
from gestures.core.frame_buffer import FrameBuffer
from gestures.core.geometry import (
    angular_difference,
    bbox_iou,
    bbox_to_roi,
    dot_product,
    normalize_landmarks,
    normalized_to_pixel,
    pixel_to_normalized,
    point_in_bbox,
    quaternion_from_axis_angle,
    rotate_landmarks_2d,
    scale_landmarks,
    translate_landmarks,
    vector_magnitude,
    vector_normalize,
    vector_project,
    vector_scale,
)
from gestures.core.model_registry import ModelRegistry
from gestures.core.observability import (
    DataRetentionPolicy,
    PermissionGuard,
    PipelineMetrics,
    StructuredJSONFormatter,
    ensure_within_directory,
    redact_sensitive_value,
    strip_raw_frame_data,
    validate_frame_bounds,
)
from gestures.core.orchestrator import (
    AllOf,
    AnyOf,
    BoundedEventBus,
    GestureOrchestrator,
    GesturePolicy,
    GestureRuleExpr,
    HasGesture,
    OrchestratedState,
    SequenceRule,
)
from gestures.core.processors import get_enhancer_factory, register_enhancer_factory
from gestures.core.protocols import (
    DetectorProtocol,
    EventBusProtocol,
    FeatureExtractorProtocol,
    GestureClassifierProtocol,
    RendererProtocol,
    TemporalClassifierProtocol,
    TrackerProtocol,
)
from gestures.core.result import VisionResult
from gestures.core.serialization import (
    CoordinateSpace,
    RecognitionMetadata,
    TrackMetadata,
    build_frozen_snapshot,
    classify_confidence,
    landmarks_to_numpy,
    serialize_result_payload,
)
from gestures.core.types import BBox, Landmark
from gestures.models.assets import ModelAssetManager, ModelManifest
from gestures.models.backends import MediaPipeBackend
from gestures.models.loader import ModelLoader
from gestures.vision import _build_vision_config, _VisionRunner


# ---------------------------------------------------------------------------
# Root modules: camera_diagnostics, cli, vision
# ---------------------------------------------------------------------------

def test_camera_diagnostics_preview_and_main(monkeypatch, capsys) -> None:
    class _FakeCap:
        def __init__(self, opened: bool, frames: list[tuple[bool, Any]]) -> None:
            self._opened = opened
            self._frames = list(frames)
            self.released = False

        def isOpened(self) -> bool:
            return self._opened

        def read(self):
            return self._frames.pop(0) if self._frames else (False, None)

        def release(self) -> None:
            self.released = True

    closed_cap = _FakeCap(False, [])
    monkeypatch.setattr(camera_diagnostics.cv2, "VideoCapture", lambda _idx: closed_cap)
    with pytest.raises(RuntimeError, match="Unable to open camera 7"):
        camera_diagnostics.preview_camera(7)
    assert closed_cap.released

    fail_read_cap = _FakeCap(True, [(False, None)])
    monkeypatch.setattr(camera_diagnostics.cv2, "VideoCapture", lambda _idx: fail_read_cap)
    destroyed: list[bool] = []
    monkeypatch.setattr(camera_diagnostics.cv2, "destroyAllWindows", lambda: destroyed.append(True))
    with pytest.raises(RuntimeError, match="Unable to read a frame"):
        camera_diagnostics.preview_camera(2)
    assert fail_read_cap.released and destroyed

    img = np.zeros((4, 4, 3), dtype=np.uint8)
    ok_cap = _FakeCap(True, [(True, img)])
    monkeypatch.setattr(camera_diagnostics.cv2, "VideoCapture", lambda _idx: ok_cap)
    monkeypatch.setattr(camera_diagnostics.cv2, "imshow", lambda _w, _f: None)
    monkeypatch.setattr(camera_diagnostics.cv2, "waitKey", lambda _ms: ord("q"))
    camera_diagnostics.preview_camera(0)
    assert ok_cap.released

    previewed: list[int] = []
    monkeypatch.setattr(camera_diagnostics, "scan_cameras", lambda: [1, 3])
    monkeypatch.setattr(camera_diagnostics, "preview_camera", lambda cid: previewed.append(cid))
    camera_diagnostics.main()
    out = capsys.readouterr().out
    assert "Working cameras: 1, 3" in out and previewed == [1]


def test_cli_demo_face_pose_unknown_and_test_cam(monkeypatch, capsys) -> None:
    calls: list[str] = []

    class _FakeSource:
        def run(self) -> None:
            calls.append("run")

    class _FakeVision:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return None

        def camera(self, **_kw):
            calls.append(f"camera:{self.tag}")
            return _FakeSource()

    monkeypatch.setattr(Vision, "face", classmethod(lambda cls, **_kw: _FakeVision("face")))
    monkeypatch.setattr(Vision, "pose", classmethod(lambda cls, **_kw: _FakeVision("pose")))
    cli.main(["demo", "--model", "face", "--enhance"])
    cli.main(["demo", "--model", "pose"])
    assert calls == ["camera:face", "run", "camera:pose", "run"]

    ns = MagicMock(model="unknown", enhance=False, camera="auto", width=640, height=480, pack="static")
    cli.cmd_demo(ns)
    assert "Unknown model type" in capsys.readouterr().out

    ran_cam: list[bool] = []
    monkeypatch.setattr(camera_diagnostics, "main", lambda: ran_cam.append(True))
    cli.main(["test-cam"])
    assert ran_cam == [True]


def test_vision_helpers_and_custom_variants() -> None:
    cfg = _build_vision_config(
        config=VisionConfig(),
        landmarks=True,
        gesture=True,
        annotations=False,
        tracking=True,
        lighting_correction=False,
        noise_reduction=True,
        enhance_image=True,
    )
    assert cfg.tracking and cfg.lighting_correction and cfg.noise_reduction and cfg.enhance_image

    assert _VisionRunner._to_bgr_image("bad") is None
    assert _VisionRunner._to_bgr_image(np.zeros((0, 4, 3), dtype=np.uint8)) is None
    assert _VisionRunner._to_bgr_image(np.zeros((4, 4), dtype=np.uint8)).shape == (4, 4, 3)
    assert _VisionRunner._to_bgr_image(np.zeros((4, 4, 1), dtype=np.uint8)).shape == (4, 4, 3)
    assert _VisionRunner._to_bgr_image(np.zeros((4, 4, 4), dtype=np.uint8)).shape == (4, 4, 3)
    assert _VisionRunner._to_bgr_image(np.zeros((4, 4, 2), dtype=np.uint8)) is None

    class _EchoVision:
        def process_frame(self, item):
            img = item.image if isinstance(item, Frame) else item
            return Frame.from_image(img, source="echo")

    runner = _VisionRunner(MagicMock(), _EchoVision())  # type: ignore[arg-type]
    single = runner._process_multi_camera_payload(np.zeros((4, 5, 3), dtype=np.uint8))
    assert single is not None and single.shape == (4, 5, 3)
    empty = runner._process_multi_camera_payload({"a": None, "b": np.zeros((0, 2, 3), dtype=np.uint8)})
    assert empty is None
    one = runner._process_multi_camera_payload({"a": np.zeros((4, 5, 3), dtype=np.uint8)})
    assert one is not None and one.shape == (4, 5, 3)

    custom_model = CustomModel(infer_fn=lambda img: VisionResult(detected=True))
    v = Vision.custom(task="demo", model=custom_model)
    assert v.model("demo") is custom_model
    v.close()

    # _from_task with BackendProtocol instance
    class _DirectBackend(BaseBackend):
        backend_name = "direct"

        def _load_backend(self):
            return object()

        def _infer_backend(self, image, **kwargs):
            return VisionResult(detected=True)

    direct = _DirectBackend()
    v2 = Vision._from_task("direct_task", config=VisionConfig(), backend=direct)
    assert v2.process(np.zeros((4, 4, 3), dtype=np.uint8))["direct_task"].detected
    v2.close()


# ---------------------------------------------------------------------------
# gestures.core: advanced_tracker, backend, base_model, custom_model,
#                capabilities, protocols, devices, events, filters, frame,
#                frame_buffer, geometry, model_registry, observability,
#                orchestrator, processors, result, serialization
# ---------------------------------------------------------------------------

def test_advanced_tracker_edge_cases() -> None:
    assert linear_sum_assignment_min_cost([]) == []
    assert linear_sum_assignment_min_cost([[], []]) == []
    with pytest.raises(ValueError):
        linear_sum_assignment_min_cost([[1.0, 2.0], [3.0]])
    # More rows than cols triggers transpose branch.
    pairs = linear_sum_assignment_min_cost([[1.0, 9.0], [8.0, 2.0], [5.0, 6.0]])
    assert len(pairs) == 2

    with pytest.raises(ValueError, match="equal length"):
        evaluate_track_continuity([1, 2], [1])
    switches, frags = evaluate_track_continuity([1, None, 1], [10, None, 10])
    assert switches == 0 and frags == 0

    for bad in (
        {"max_distance": 0.0},
        {"max_lost_seconds": -1.0},
        {"min_hits": 0},
        {"default_dt": 0.0},
    ):
        with pytest.raises(ValueError):
            AdvancedTracker(**bad)  # type: ignore[arg-type]

    tracker = AdvancedTracker(max_distance=0.5, scale_weight=0.5, min_hits=1)
    assert isinstance(tracker, TrackerProtocol)
    ids1 = tracker.update([(0.1, 0.2, 0.0)])
    assert len(ids1) == 1
    assert ids1[0] in tracker.objects
    assert tracker.get_track(ids1[0]) is not None
    assert tracker.get_track(9999) is None
    t_next = tracker.update_tracks([(0.11, 0.2, 0.0)], scales=[1.2])
    assert t_next and t_next[0].scale == pytest.approx(1.2)
    t_next2 = tracker.update_tracks([(0.12, 0.2, 0.0)], scales=[1.4])
    assert t_next2 and t_next2[0].scale == pytest.approx(1.4)
    with pytest.raises(ValueError, match="finite"):
        tracker.update_tracks([(0.1, 0.2, 0.0)], timestamp=float("nan"))
    tracker.reset()
    assert tracker.objects == {}

    with pytest.raises(ValueError, match="finite and positive"):
        PersonAssociator(max_distance=-1.0)


def test_backend_abcs_custom_edges_and_registry() -> None:
    with pytest.raises(ValueError):
        normalize_backend_name("   ")
    assert normalize_backend_name("ONNX") == "onnx"

    class _DummyONNX(BaseONNXBackend):
        def _load_backend(self):
            return object()

        def _infer_backend(self, image, **kwargs):
            return VisionResult(detected=False)

    class _DummyTorch(BasePyTorchBackend):
        def _load_backend(self):
            return object()

        def _infer_backend(self, image, **kwargs):
            return VisionResult(detected=False)

    class _DummyTFLite(BaseTFLiteBackend):
        def _load_backend(self):
            return object()

        def _infer_backend(self, image, **kwargs):
            return VisionResult(detected=False)

    class _DummyOV(BaseOpenVINOBackend):
        def _load_backend(self):
            return object()

        def _infer_backend(self, image, **kwargs):
            return VisionResult(detected=False)

    class _DummyRemote(BaseRemoteBackend):
        def _load_backend(self):
            return object()

        def _infer_backend(self, image, **kwargs):
            return VisionResult(detected=False)

    onnx_b = _DummyONNX(providers=["CPUExecutionProvider"], output_names=["out"])
    with pytest.raises(NotImplementedError):
        onnx_b.prepare_inputs(None)
    with pytest.raises(NotImplementedError):
        onnx_b.parse_outputs(None)

    torch_b = _DummyTorch(device="cpu", dtype="float32")
    with pytest.raises(NotImplementedError):
        torch_b.prepare_tensor(None)
    with pytest.raises(NotImplementedError):
        torch_b.parse_outputs(None)

    assert _DummyTFLite(num_threads=2).num_threads == 2
    assert _DummyOV(device="CPU", performance_mode="LATENCY").device == "CPU"
    assert _DummyRemote(endpoint="http://127.0.0.1:8000", timeout=2.0).timeout == 2.0

    # PlaceholderBackend raises UnsupportedBackendError on infer/load
    ph = PlaceholderBackend()
    assert not ph.is_closed
    assert ph.info.is_placeholder
    with pytest.raises(GesturesError):
        ph.detect(None)

    # Lifecycle error paths on closed backend
    cb = CustomBackend(infer_fn=lambda img: VisionResult(detected=True))
    cb.load()
    cb.load()  # idempotent
    assert cb.raw is not None
    assert cb.infer(np.zeros((2, 2, 3), dtype=np.uint8)).detected
    cb.close()
    cb.close()  # idempotent
    assert cb.is_closed and cb.raw is None
    with pytest.raises(RuntimeError, match="closed"):
        cb.load()
    with pytest.raises(RuntimeError, match="closed"):
        cb.detect(None)
    with pytest.raises(RuntimeError, match="closed"):
        with cb:
            pass

    # Loader signatures: **kwargs with pos-only, failing loader, missing path, non-callable handle
    def _loader_pos_only(path, /, **kw):
        return lambda img: None

    c_pos = CustomBackend(loader=_loader_pos_only, model_path="fake.bin")
    assert c_pos.detect(None).detected is False
    c_pos.close()

    with pytest.raises(ModelLoadError, match="required"):
        CustomBackend(infer_fn=lambda x: None, validate_model_path=True).load()

    with pytest.raises(ModelLoadError, match="Custom loader failed"):
        CustomBackend(loader=lambda: (_ for _ in ()).throw(RuntimeError("boom"))).load()

    with pytest.raises(BackendError, match="not callable"):
        CustomBackend(model=object()).load()

    with pytest.raises(TypeError, match="cannot be converted"):
        CustomBackend(infer_fn=lambda x: 12345).detect(None)

    with pytest.raises(TypeError, match="unsupported VisionResult keys"):
        CustomBackend(infer_fn=lambda x: {"bogus": 1}).detect(None)

    closed_flags: list[str] = []
    c_close0 = CustomBackend(infer_fn=lambda x: None, close_fn=lambda: closed_flags.append("zero"))
    c_close0.load()
    c_close0.close()
    assert closed_flags == ["zero"]

    # BackendRegistry CRUD and aliases
    reg = BackendRegistry()
    reg.register("my_b", _DummyONNX, aliases=("mb",), supports_custom_models=True)
    assert "my_b" in reg and "mb" in reg and reg.has("mb") and 123 not in reg and "" not in reg
    assert reg.get_factory("mb") is _DummyONNX
    assert reg.get_capabilities("mb").name == "my_b"
    assert any(info.name == "my_b" for info in reg.list_backends(implemented_only=True))
    with pytest.raises(ValueError, match="already assigned"):
        reg.register("other_b", _DummyTorch, aliases=("mb",))
    with pytest.raises(UnsupportedBackendError):
        reg.create("nonexistent_backend")
    reg.unregister("mb")
    assert "my_b" not in reg and "mb" not in reg


def test_base_model_custom_model_and_registry_edges(tmp_path: Path) -> None:
    class _MinimalModel(BaseVisionModel):
        task_name = "minimal"

        def load_model(self) -> None:
            self.detector = type("_Wrapper", (), {"detector": type("_Inner", (), {"closed": False, "close": lambda s: setattr(s, "closed", True)})()})()

        def detect(self, image: np.ndarray, extra: int = 0) -> VisionResult:
            return VisionResult(detected=True, confidence=[float(extra)])

    m = _MinimalModel(model_path=None, config=VisionConfig())
    assert m.detect(np.zeros((2, 2, 3), dtype=np.uint8)).detected
    res = m.process(np.zeros((2, 2, 3), dtype=np.uint8), extra=7, ignored=99)
    assert res.confidence == [7.0]
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    assert m.annotate(img, res) is img
    inner = m.detector.detector
    m.close()
    assert inner.closed

    # CustomModel edges
    with pytest.raises(UnsupportedBackendError):
        CustomModel(backend="no_such_backend", infer_fn=lambda x: None)

    class _NoDetect:
        pass

    cm = CustomModel(infer_fn=lambda img: VisionResult(detected=True, bbox=[BBox(0, 0, 1, 1)]))
    assert cm.get_bbox(VisionResult(bbox=[BBox(0, 0, 0.5, 0.5)])) == [BBox(0, 0, 0.5, 0.5)]
    assert cm.get_bbox(VisionResult()) is None
    assert cm.get_gesture(VisionResult(gesture=["OK"])) == ["OK"]
    cm.close()
    with pytest.raises(RuntimeError, match="closed"):
        cm.detect(img)
    cm_bad = CustomModel(infer_fn=lambda x: None)
    cm_bad.detector = _NoDetect()
    with pytest.raises(TypeError, match="detect\\(\\) or infer\\(\\)"):
        cm_bad.detect(img)
    cm_bad.close()

    # ModelRegistry edges
    reg = ModelRegistry()
    reg.register_backend("alpha", CustomBackend)
    assert "alpha" in reg.available_backends
    spec = ModelSpec(name="m1", backend="custom", factory=lambda **_kw: CustomModel(infer_fn=lambda x: None), is_default=True)
    reg.register_spec(spec)
    with pytest.raises(ValueError, match="already registered"):
        reg.register("m1", spec.factory, backend="custom")
    with pytest.raises(BackendError, match="requires at least one"):
        reg.register_custom("empty_custom")
    reg.register("m1", spec.factory, backend="alpha", overwrite=True)
    reg.unregister("m1", backend="custom")
    assert "m1" in reg
    reg.unregister("m1", backend="alpha")
    assert "m1" not in reg
    with pytest.raises(KeyError):
        reg.unregister("m1", backend="alpha")
    reg.unregister_backend("alpha")
    assert "alpha" not in reg.available_backends

    # ModelRegistry.load with BaseVisionModel._default_registry unset -> RuntimeError
    saved_reg = BaseVisionModel._default_registry
    saved_fac = BaseVisionModel._backend_model_factory
    try:
        BaseVisionModel._default_registry = None
        BaseVisionModel._backend_model_factory = None
        with pytest.raises(RuntimeError, match="No model registry"):
            BaseVisionModel.load("hand")

        class _B(BaseBackend):
            backend_name = "b_tmp"

            def _load_backend(self):
                return object()

            def _infer_backend(self, image, **kwargs):
                return VisionResult(detected=False)

        with pytest.raises(RuntimeError, match="No backend model factory"):
            BaseVisionModel.load("hand", backend=_B())
    finally:
        BaseVisionModel._default_registry = saved_reg
        BaseVisionModel._backend_model_factory = saved_fac


def test_capabilities_and_protocols_abcs() -> None:
    for abc_cls in (
        LandmarkCapability,
        BBoxCapability,
        GestureCapability,
        ExpressionCapability,
        ActionCapability,
        DrawingCapability,
    ):
        with pytest.raises(TypeError):
            abc_cls()  # type: ignore[abstract]

    caps = ModelCapabilities(
        task="test",
        landmarks=True,
        tracking=False,
        gestures=True,
        temporal=False,
        multi_object=True,
        annotation=False,
    )
    assert caps.task == "test"

    # Confirm runtime-checkable protocols do not match plain object.
    for proto in (
        DetectorProtocol,
        TrackerProtocol,
        RendererProtocol,
        EventBusProtocol,
        TemporalClassifierProtocol,
        FeatureExtractorProtocol,
        GestureClassifierProtocol,
    ):
        assert not isinstance(object(), proto)


def test_devices_events_filters_frame_buffer_and_processors() -> None:
    # devices
    devs = discover_devices()
    assert any(d.device_id == "cpu" and d.available for d in devs)
    sel_auto = select_device("auto", provider_order=("nonexistent",))
    assert sel_auto.selected_device == "cpu" and sel_auto.fallback_occurred
    sel_gpu = select_device("cuda", runtime_probe={"cuda": True})
    assert sel_gpu.selected_device == "cuda" and not sel_gpu.fallback_occurred
    with pytest.raises(ValueError, match="Shape mismatch"):
        evaluate_precision_parity([1.0, 2.0], [1.0])

    # events: emit_started_on_change & global handler error isolation
    em = EventManager()
    seen: list[tuple[str, GestureState]] = []
    em.on_any(GestureState.STARTED, lambda e: (_ for _ in ()).throw(RuntimeError("handler boom")))
    em.on_any(GestureState.CHANGED, lambda e: seen.append((e.gesture_name, e.state)))
    tracker_ign = GestureEventTracker(em, ignore_unknown=True, emit_started_on_change=True)
    tracker_ign.update(1, "A")
    assert tracker_ign.update(1, "B") == GestureState.CHANGED
    tracker_no_ign = GestureEventTracker(em, ignore_unknown=False, emit_started_on_change=False)
    tracker_no_ign.update(2, "A")
    assert tracker_no_ign.update(2, "B") == GestureState.CHANGED
    assert ("A", GestureState.CHANGED) in seen and ("B", GestureState.CHANGED) in seen

    # filters edge cases
    with pytest.raises(ValueError):
        ExponentialFilter(alpha=0.0)
    ef = ExponentialFilter(0.5)
    with pytest.raises(ValueError):
        ef.filter(float("nan"))
    with pytest.raises(ValueError):
        ef.filter(1.0, timestamp=float("inf"))

    for bad_kw in ({"min_cutoff": 0.0}, {"beta": -1.0}, {"d_cutoff": 0.0}):
        with pytest.raises(ValueError):
            OneEuroFilter(**bad_kw)
    oe = OneEuroFilter()
    with pytest.raises(ValueError):
        oe.filter(float("nan"), 0.0)
    with pytest.raises(ValueError):
        oe.filter(1.0, float("nan"))
    assert oe.filter(1.0, 1.0) == 1.0
    assert oe.filter(9.0, 0.5) == 1.0  # non-monotonic timestamp holds prev
    oe.reset()
    assert oe._x_prev is None

    ptf = PerTrackLandmarkFilter()
    with pytest.raises(ValueError):
        ptf.update(1, [], timestamp=float("nan"))
    assert ptf.update(1, [], timestamp=0.0) == []
    with pytest.raises(ValueError):
        ptf.update(1, [Landmark(float("nan"), 0.0, 0.0)], timestamp=0.0)

    # frame & frame_buffer
    fr = Frame.from_image(np.zeros((2, 3, 3), dtype=np.uint8), frame_id=1)
    assert fr.dt == fr.timestamp and fr.to_image().shape == (2, 3, 3)
    prev_factory = get_enhancer_factory()
    try:
        register_enhancer_factory(None)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="No default enhancer factory"):
            fr.enhanced()
    finally:
        if prev_factory is not None:
            register_enhancer_factory(prev_factory)

    fb = FrameBuffer(max_size=3)
    fb.push(fr)
    assert "FrameBuffer(1/3 frames" in repr(fb)


def test_geometry_observability_orchestrator_serialization_and_result(tmp_path: Path) -> None:
    # geometry edge cases
    assert vector_scale((1, 2), 2.0) == (2.0, 4.0, 0.0)
    with pytest.raises(ValueError):
        vector_scale((1, 2, 3), float("nan"))
    with pytest.raises(ValueError):
        vector_magnitude((1, 2, 3), dims=4)
    assert vector_normalize((3, 4), dims=2) == pytest.approx((0.6, 0.8, 0.0))
    assert dot_product((1, 2), (3, 4), dims=2) == 11.0
    with pytest.raises(ValueError):
        dot_product((1, 2), (3, 4), dims=4)
    assert vector_project((3, 4), (0, 0), dims=2) == (0.0, 0.0, 0.0)
    assert vector_project((3, 4), (1, 0), dims=2) == (3.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        vector_project((1, 2), (3, 4), dims=4)
    assert bbox_iou(BBox(0, 0, 0, 0), BBox(0, 0, 0, 0)) == 0.0
    assert angular_difference(0.0, 180.0) == 180.0
    with pytest.raises(ValueError):
        angular_difference(float("nan"), 0.0)
    assert not point_in_bbox(Landmark(float("nan"), 0.5, 0.0), BBox(0, 0, 1, 1))
    assert not point_in_bbox((float("nan"), 0.5), BBox(0, 0, 1, 1))
    assert point_in_bbox((0.5, 0.5), BBox(0, 0, 1, 1))
    with pytest.raises(ValueError):
        bbox_to_roi(BBox(0, 0, 1, 1), 0, 10)
    with pytest.raises(ValueError):
        bbox_to_roi(BBox(0, 0, 1, 1), 10, 0)
    with pytest.raises(ValueError):
        bbox_to_roi(BBox(0, 0, 1, 1), 10, 10, padding=-1.0)
    with pytest.raises(ValueError):
        normalized_to_pixel(Landmark(0.5, 0.5, 0.0), 10, 0)
    with pytest.raises(ValueError):
        normalized_to_pixel(Landmark(0.5, 0.5, 0.0), 0, 10)
    with pytest.raises(ValueError):
        pixel_to_normalized(Landmark(5, 5, 0), 0, 10)
    with pytest.raises(ValueError):
        pixel_to_normalized(Landmark(5, 5, 0), 10, 0)
    with pytest.raises(ValueError):
        translate_landmarks([Landmark(0, 0, 0)], dx=float("nan"), dy=0.0)
    with pytest.raises(ValueError):
        scale_landmarks([Landmark(1, 1, 0)], sx=float("inf"))
    with pytest.raises(ValueError):
        rotate_landmarks_2d([Landmark(1, 0, 0)], float("nan"))
    assert normalize_landmarks([]) == []
    assert normalize_landmarks([Landmark(1, 2, 0), Landmark(3, 4, 0)], mode="centroid")[0] != Landmark(1, 2, 0)
    with pytest.raises(ValueError):
        normalize_landmarks([Landmark(0, 0, 0)], reference_scale=0.0)
    with pytest.raises(IndexError):
        normalize_landmarks([Landmark(0, 0, 0)], anchor_index=5)
    with pytest.raises(ValueError):
        normalize_landmarks([Landmark(0, 0, 0)], mode="bad")
    with pytest.raises(ValueError):
        quaternion_from_axis_angle((0, 0, 1), float("nan"))
    assert quaternion_from_axis_angle((0, 0, 0), 45.0) == (1.0, 0.0, 0.0, 0.0)

    # observability
    assert redact_sensitive_value(b"secret", key="api_key") == "<redacted bytes len=6>"
    assert redact_sensitive_value(b"raw") == "<redacted bytes len=3>"
    assert redact_sensitive_value({"url": "rtsp://u:p@host/s", "nested": [1, "http://a:b@c"]})["url"] == "rtsp://***@host/s"
    fmt = StructuredJSONFormatter()
    try:
        1 / 0
    except ZeroDivisionError:
        import sys
        rec = logging.LogRecord("t", logging.ERROR, "", 1, "rtsp://u:p@h", (), sys.exc_info())
        parsed = json.loads(fmt.format(rec))
        assert "exception" in parsed and "***@" in parsed["message"]
    with pytest.raises(ValueError):
        validate_frame_bounds((10,))
    with pytest.raises(ValueError):
        validate_frame_bounds((0, 10))
    assert ensure_within_directory(tmp_path, "sub/a.txt") == (tmp_path / "sub" / "a.txt").resolve()

    ret = DataRetentionPolicy(max_age_seconds=10.0, max_total_bytes=5)
    assert ret.apply(tmp_path / "missing_dir") == []
    d = tmp_path / "ret"
    d.mkdir()
    f1, f2 = d / "old.bin", d / "new.bin"
    f1.write_bytes(b"123456")
    f2.write_bytes(b"123456")
    now = time.time()
    deleted = ret.apply(d, now=now + 1.0, dry_run=True)
    assert len(deleted) >= 1 and f1.exists()

    denied: list[str] = []
    pg = PermissionGuard(allow_screen=False, on_denied=denied.append)
    with pytest.raises(PermissionError):
        pg.require("screen")
    pg.grant("screen")
    pg.require("screen")
    pg.revoke("screen")
    assert denied == ["screen"]
    res_img = VisionResult(image=np.zeros((2, 2, 3), dtype=np.uint8))
    assert strip_raw_frame_data(res_img).image is None

    # orchestrator
    with pytest.raises(ValueError):
        GesturePolicy(debounce_seconds=-1.0)
    with pytest.raises(NotImplementedError):
        GestureRuleExpr().evaluate({}, (), 0.0)
    assert not AllOf(("A", "B")).evaluate({"A"}, (), 0.0)
    assert AnyOf(("A", "B")).evaluate({"B"}, (), 0.0)
    assert not AnyOf(("A", "B")).evaluate({"C"}, (), 0.0)
    assert not SequenceRule(("A", "B")).evaluate({}, [(1.0, "A")], 2.0)
    assert not SequenceRule(()).evaluate({}, [(1.0, "A")], 2.0)

    with pytest.raises(ValueError):
        BoundedEventBus(max_queue_size=0)
    bus = BoundedEventBus(max_queue_size=1, drop_oldest=True)
    gate = threading.Event()

    def _slow_handler(_e):
        gate.wait(0.05)
        raise RuntimeError("async err")

    bus.subscribe(_slow_handler, asynchronous=True)
    from gestures.core.orchestrator import OrchestratedEvent
    ev = OrchestratedEvent(
        event_id=1,
        gesture_id="G",
        track_id=1,
        source_id="s",
        state=OrchestratedState.STARTED,
        timestamp=0.0,
        duration=0.0,
        confidence=1.0,
    )
    for _ in range(5):
        bus.publish(ev)
    gate.set()
    bus.flush(timeout=2.0)
    bus.close()
    assert bus.handler_errors >= 1 and bus.dropped_events >= 0

    with pytest.raises(ValueError):
        GestureOrchestrator(conflict_mode="invalid")
    orch = GestureOrchestrator(
        policies={"HOLD": GesturePolicy(debounce_seconds=0.0, repeat_interval_seconds=0.5)},
    )
    orch.add_composite("COMBO", HasGesture("HOLD"))
    with pytest.raises(ValueError):
        orch.step(track_id=1, scores={"HOLD": 1.0}, timestamp=float("nan"))
    orch.step(track_id=1, scores={"HOLD": 1.0}, timestamp=0.0)
    ev_rep = orch.step(track_id=1, scores={"HOLD": 1.0}, timestamp=0.6)
    ev_rep.extend(orch.step(track_id=1, scores={"HOLD": 1.0}, timestamp=1.2))
    assert any(e.reason == "repeat" for e in ev_rep)
    ev_end = orch.step(track_id=1, scores={}, timestamp=2.0)
    assert any(e.reason == "composite_ended" for e in ev_end)
    assert orch.recorded_events

    # serialization & result
    with pytest.raises(ValueError):
        CoordinateSpace(space="weird")
    with pytest.raises(ValueError):
        CoordinateSpace(width=0)
    with pytest.raises(ValueError):
        CoordinateSpace(height=0)
    with pytest.raises(ValueError):
        TrackMetadata(track_id=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TrackMetadata(track_id=1, age=-1)
    with pytest.raises(ValueError):
        TrackMetadata(track_id=1, confidence=float("nan"))
    with pytest.raises(ValueError):
        TrackMetadata(track_id=1, state="bogus")
    with pytest.raises(ValueError):
        RecognitionMetadata(label="X", confidence=float("nan"))
    with pytest.raises(ValueError):
        RecognitionMetadata(label="X", start_timestamp=float("inf"))
    with pytest.raises(ValueError):
        RecognitionMetadata(label="X", end_timestamp=float("nan"))
    assert classify_confidence(None) == "missing"
    assert classify_confidence(float("nan")) == "invalid"

    class _ToDict:
        def to_dict(self):
            return {"k": 1}

    vr = VisionResult(
        detected=True,
        gesture=[_ToDict(), "PLAIN", object()],
        bbox=[BBox(0.0, 0.0, 1.0, 1.0)],
        blendshapes=[{"smile": 0.8}],
        image=np.zeros((2, 3, 3), dtype=np.uint8),
    )
    d_out = serialize_result_payload(vr, include_image=True)
    assert d_out["image_shape"] == (2, 3, 3) and d_out["gesture"][0] == {"k": 1}
    frozen = build_frozen_snapshot(vr)
    assert frozen.blendshapes is not None and frozen.bbox is not None
    assert landmarks_to_numpy(None).shape == (0, 3)
    assert VisionResult().to_numpy_landmarks().shape == (0, 3)
    assert not VisionResult().has_valid_landmarks()


# ---------------------------------------------------------------------------
# gestures.models: assets, backends, loader
# ---------------------------------------------------------------------------

def test_models_assets_backends_and_loader(tmp_path: Path) -> None:
    data = b"model-weights-v1"
    sha = hashlib.sha256(data).hexdigest()

    # ModelManifest validation & from_dict
    with pytest.raises(ValueError):
        ModelManifest(model_id=" ", version="1", task="hand", format="task", backend="mediapipe", sha256=sha)
    with pytest.raises(ValueError):
        ModelManifest(model_id="m", version=" ", task="hand", format="task", backend="mediapipe", sha256=sha)
    with pytest.raises(ValueError):
        ModelManifest(model_id="m", version="1", task="hand", format="task", backend="mediapipe", sha256="bad")
    mm = ModelManifest.from_dict({
        "model_id": "m",
        "version": "1.0",
        "task": "hand",
        "format": "task",
        "backend": "mediapipe",
        "sha256": sha,
        "filename": "m.task",
    })
    assert mm.model_id == "m"

    mgr = ModelAssetManager(tmp_path / "cache", offline=True)
    with pytest.raises(ValueError, match="Unsafe path"):
        mgr._confine_path(tmp_path / "outside.bin")
    f1 = tmp_path / "m1.task"
    f1.write_bytes(data)
    mgr.register(mm, local_path=f1)
    with pytest.raises(KeyError):
        mgr.pin_version("m", "9.9")
    with pytest.raises(ValueError, match="No prior version"):
        mgr.rollback("m")
    with pytest.raises(KeyError):
        mgr.inspect_model("missing")
    assert mgr.inspect_model("m")["size_bytes"] == len(data)
    assert mgr.resolve_verified("m") == f1.resolve()

    # ModelLoader register & local HTTP download
    loader = ModelLoader(tmp_path)
    loader.register("custom_a", "m1.task")
    with pytest.raises(ValueError, match="cannot be empty"):
        loader.register("   ", "x")
    with pytest.raises(ValueError, match="already registered"):
        loader.register("custom_a", "m1.task")

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        cache = tmp_path / "dl"
        got = loader.resolve("dl_m", url=f"http://127.0.0.1:{port}/m.task", sha256=sha, cache_dir=cache)
        assert got.read_bytes() == data
        # Cached fast path
        assert loader.resolve("dl_m", url=f"http://127.0.0.1:{port}/m.task", sha256=sha, cache_dir=cache) == got
        with pytest.raises(ModelLoadError, match="SHA-256"):
            loader.resolve("dl_bad", url=f"http://127.0.0.1:{port}/bad.task", sha256="0" * 64, cache_dir=cache)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)

    # MediaPipeBackend tasks (hand, face, pose, unsupported) with fake raw results
    class _FakeCat:
        def __init__(self, name: str, score: float = 0.9) -> None:
            self.category_name = name
            self.score = score

    class _FakeLM:
        def __init__(self, x: float) -> None:
            self.x = x
            self.y = 0.2
            self.z = 0.0

    class _FakeDet:
        def __init__(self, payload: Any) -> None:
            self.payload = payload

        def detect(self, image, mp_image=None):
            return self.payload

        def close(self) -> None:
            pass

    for task, payload, attr in (
        ("hand", type("R", (), {"hand_landmarks": [[_FakeLM(0.1)]], "handedness": [[_FakeCat("Right")]]})(), "handedness"),
        ("face", type("R", (), {"face_landmarks": [[_FakeLM(0.2)]], "face_blendshapes": [[_FakeCat("smile", 0.7)]]})(), "blendshapes"),
        ("pose", type("R", (), {"pose_landmarks": [[_FakeLM(0.3)]]})(), "landmarks"),
    ):
        be = MediaPipeBackend(task=task, detector=_FakeDet(payload))
        assert be.raw is None
        be.load()
        assert be.raw is not None
        res = be.detect(np.zeros((4, 4, 3), dtype=np.uint8))
        assert res.detected and res.task == task and getattr(res, attr) is not None
        assert be.detect(None).detected is False
        be.close()

    with pytest.raises(ModelLoadError, match="Unsupported MediaPipe task"):
        MediaPipeBackend(task="unsupported")._build_task_spec()
    for t in ("hand", "face", "pose"):
        cls_ref, opt_fn, _reason = MediaPipeBackend(task=t)._build_task_spec()
        assert cls_ref is not None and callable(opt_fn)
    mp_path = MediaPipeBackend(task="hand", model_path=f1)
    assert mp_path._resolve_model_path() == f1
