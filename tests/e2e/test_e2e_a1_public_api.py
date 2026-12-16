"""E2E tests for Capability Area A1: Public API & Submodule Contracts."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import FrozenInstanceError
import hashlib
import importlib
import io
import logging
from pathlib import Path

import numpy as np
import pytest

import gestures
from gestures import (
    FACE_LANDMARKER,
    HAND_LANDMARKER,
    POSE_LANDMARKER,
    BBox,
    DetectionError,
    FaceExpression,
    FaceLandmarks,
    GesturesError,
    HandGesture,
    HandLandmarks,
    HandModel,
    Landmark,
    ModelCapabilities,
    ModelLoadError,
    ModelLoader,
    ModelRegistry,
    PoseAction,
    PoseLandmarks,
    VisionConfig,
    VisionResult,
    enable_file_logging,
    get_logger,
    get_model_loader,
    get_model_path,
    model_registry,
)
from gestures.core.exceptions import CameraError
from gestures.drawing.face_drawer import draw_face_results
from gestures.drawing.hand_drawer import draw_hand_results
from gestures.drawing.pose_drawer import draw_pose_results
from gestures.packs import static
from tests.e2e.helpers import make_bgr_frame, make_face_points, make_hand_points, make_pose_points


@contextmanager
def _managed_file_logging(log_path: Path):
    """Enable file logging for a test and remove the added FileHandler afterwards."""
    import os

    root_logger = logging.getLogger("gestures")
    before = list(root_logger.handlers)
    nul_path = os.path.abspath(os.devnull).lower()
    stashed = [
        h
        for h in before
        if isinstance(h, logging.FileHandler)
        and os.path.abspath(getattr(h, "baseFilename", "")).lower() == nul_path
    ]
    for h in stashed:
        root_logger.removeHandler(h)
    try:
        enable_file_logging(log_path)
        yield
    finally:
        for handler in list(root_logger.handlers):
            if handler not in before and isinstance(handler, logging.FileHandler):
                root_logger.removeHandler(handler)
                handler.close()
        for h in stashed:
            if h not in root_logger.handlers:
                root_logger.addHandler(h)


# ---------------------------------------------------------------------------
# Tier 1 — Happy-Path Capability Verification (6 tests)
# ---------------------------------------------------------------------------


def test_top_level_all_exports_resolvable_and_star_importable():
    """T1-A1-1: Every symbol in gestures.__all__ resolves and supports star import."""
    assert gestures.__version__ == "0.1.0"
    assert len(gestures.__all__) >= 88

    for name in gestures.__all__:
        assert hasattr(gestures, name), f"Missing top-level export: {name}"

    namespace: dict[str, object] = {}
    exec("from gestures import *", namespace)
    for name in gestures.__all__:
        assert name in namespace


def test_all_documented_subpackages_and_submodules_importable():
    """T1-A1-2: All public subpackages and submodules import cleanly."""
    module_names = [
        "gestures.core.base_model",
        "gestures.core.capabilities",
        "gestures.core.config",
        "gestures.core.enums",
        "gestures.core.events",
        "gestures.core.exceptions",
        "gestures.core.frame",
        "gestures.core.frame_buffer",
        "gestures.core.logger",
        "gestures.core.model_registry",
        "gestures.core.processors",
        "gestures.core.result",
        "gestures.core.tracker",
        "gestures.core.types",
        "gestures.models",
        "gestures.models.loader",
        "gestures.hand",
        "gestures.hand.hand_model",
        "gestures.hand.hand_landmarks",
        "gestures.hand.hand_gesture",
        "gestures.hand.hand_utils",
        "gestures.face",
        "gestures.face.face_model",
        "gestures.face.face_landmarks",
        "gestures.face.face_gestures",
        "gestures.face.face_utils",
        "gestures.pose",
        "gestures.pose.pose_model",
        "gestures.pose.pose_landmarks",
        "gestures.pose.pose_gestures",
        "gestures.pose.pose_utils",
        "gestures.drawing",
        "gestures.drawing.hand_drawer",
        "gestures.drawing.face_drawer",
        "gestures.drawing.pose_drawer",
        "gestures.drawing.overlay_drawer",
        "gestures.drawing.style",
        "gestures.input",
        "gestures.input.base",
        "gestures.input.camera",
        "gestures.input.video",
        "gestures.input.image",
        "gestures.packs",
        "gestures.packs.base",
        "gestures.packs.hand.static",
        "gestures.packs.hand.numbers",
        "gestures.packs.hand.two_hand",
        "gestures.packs.hand.alphabets.asl",
        "gestures.packs.hand.mudras.basic",
        "gestures.packs.face.expressions",
        "gestures.packs.pose.actions",
        "gestures.pipeline.pipeline",
        "gestures.preprocessing",
        "gestures.preprocessing.lighting",
        "gestures.preprocessing.noise",
        "gestures.preprocessing.enhancer",
        "gestures.gesture",
        "gestures.gesture.feature_extractor",
        "gestures.gesture.classifier",
        "gestures.temporal",
        "gestures.temporal.buffer",
        "gestures.temporal.classifier",
        "gestures.temporal.engine",
        "gestures.temporal.rules",
        "gestures.vision",
        "gestures.registry",
        "gestures.cli",
        "gestures.camera_diagnostics",
    ]
    for mod_name in module_names:
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_bundled_model_assets_and_loader_resolve_defaults():
    """T1-A1-3: Bundled .task assets and default ModelLoader resolve valid files."""
    for path in (HAND_LANDMARKER, FACE_LANDMARKER, POSE_LANDMARKER):
        assert path.is_file()
        assert path.suffix == ".task"
        assert path.stat().st_size > 0

    loader = get_model_loader()
    assert loader.resolve("hand") == HAND_LANDMARKER.resolve()
    assert loader.resolve("face") == FACE_LANDMARKER.resolve()
    assert loader.resolve("pose") == POSE_LANDMARKER.resolve()

    assert get_model_path("hand_landmarker.task").is_file()
    assert get_model_path("face_landmarker.task").is_file()
    assert get_model_path("pose_landmarker.task").is_file()


def test_core_value_types_enums_and_result_defaults():
    """T1-A1-4: Core types, enums, VisionConfig, and VisionResult expose documented defaults."""
    p1 = Landmark(0.0, 0.0, 0.0)
    p2 = Landmark(3.0, 4.0, 0.0)
    assert p1.distance_to(p2) == pytest.approx(5.0)

    bbox = BBox(0.1, 0.2, 0.8, 0.9)
    assert (bbox.x_min, bbox.y_min, bbox.x_max, bbox.y_max) == (0.1, 0.2, 0.8, 0.9)

    assert len(HandGesture) == 19
    assert len(FaceExpression) == 8
    assert len(PoseAction) == 11

    cfg = VisionConfig()
    assert cfg.landmark is False
    assert cfg.connections is True
    assert cfg.confidence == pytest.approx(0.5)
    assert cfg.max_objects == 1

    res = VisionResult()
    assert res.detected is False
    assert res.landmarks is None
    assert res.bbox is None
    assert res.gesture is None
    assert res.task is None

    # Public exception hierarchy and formatting contracts
    assert issubclass(ModelLoadError, GesturesError)
    assert issubclass(DetectionError, GesturesError)
    assert issubclass(CameraError, GesturesError)

    base_err = GesturesError("bad input", solution="pass valid BGR array")
    assert base_err.message == "bad input"
    assert base_err.solution == "pass valid BGR array"
    assert "ERROR: bad input" in str(base_err)
    assert "SOLUTION: pass valid BGR array" in str(base_err)

    det_err = DetectionError("corrupted frame")
    assert isinstance(det_err, GesturesError)
    assert "corrupted frame" in det_err.message
    assert "corrupted frame" in str(det_err)


def test_model_registry_lists_default_tasks_and_creates_independent_instances(
    fake_mediapipe_tasks,
):
    """T1-A1-5: model_registry lists built-in tasks and creates distinct instances."""
    available = model_registry.available
    assert {"face", "hand", "pose"}.issubset(set(available))
    assert "HAND" in model_registry

    m1 = model_registry.create("HAND", config=VisionConfig())
    m2 = model_registry.create("hand", config=VisionConfig())
    try:
        assert m1 is not m2
        assert m1.task == "hand"
        assert m2.task == "hand"
        assert len(fake_mediapipe_tasks.hand_instances) == 2
    finally:
        m1.close()
        m2.close()


def test_public_logger_and_capability_metadata_types(tmp_path: Path):
    """T1-A1-6: Logger helpers and frozen ModelCapabilities work via public exports."""
    log_path = tmp_path / "gestures_e2e.log"
    sub_logger = get_logger("e2e_test")
    assert sub_logger.name.endswith("e2e_test")

    with _managed_file_logging(log_path):
        sub_logger.info("e2e file logging check")

    assert log_path.is_file()
    assert "e2e file logging check" in log_path.read_text(encoding="utf-8")

    caps = ModelCapabilities(
        task="hand",
        landmarks=True,
        tracking=True,
        gestures=True,
        temporal=True,
        multi_object=True,
        annotation=True,
    )
    assert caps.task == "hand"
    with pytest.raises(FrozenInstanceError):
        caps.task = "face"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Tier 2 — Boundary, Corner-Case & Error Handling (6 tests)
# ---------------------------------------------------------------------------


def test_model_loader_errors_on_unknown_name_missing_file_and_bad_remote_args(
    tmp_path: Path,
):
    """T2-A1-1: ModelLoader enforces asset presence, URL scheme, and SHA-256 args."""
    loader = ModelLoader(tmp_path)

    with pytest.raises(ModelLoadError):
        loader.resolve("unknown-model")

    with pytest.raises(ModelLoadError):
        loader.resolve("hand", model_path=tmp_path / "does_not_exist.task")

    with pytest.raises(ValueError):
        loader.resolve("hand", url="https://example.com/model.task")

    with pytest.raises(ValueError):
        loader.resolve(
            "hand",
            url="ftp://example.com/model.task",
            sha256="a" * 64,
            cache_dir=tmp_path,
        )

    with pytest.raises(ValueError):
        loader.resolve(
            "hand",
            url="https://example.com/model.task",
            sha256="not-a-valid-sha256",
            cache_dir=tmp_path,
        )


def test_model_registry_rejects_empty_duplicate_noncallable_and_unknown():
    """T2-A1-2: ModelRegistry validates names, callability, duplicates, and lookups."""
    reg = ModelRegistry()

    with pytest.raises(ValueError):
        reg.register("   ", lambda **_: None)

    with pytest.raises(TypeError):
        reg.register("bad", "not-callable")  # type: ignore[arg-type]

    reg.register("custom", lambda **_: "ok")
    with pytest.raises(ValueError):
        reg.register("CUSTOM", lambda **_: "dup")

    reg.register("custom", lambda **_: "overwritten", overwrite=True)
    assert reg.create("custom") == "overwritten"

    with pytest.raises(KeyError):
        reg.create("missing-model")

    with pytest.raises(KeyError):
        reg.unregister("missing-model")


def test_landmark_and_bbox_degenerate_and_negative_coordinate_handling():
    """T2-A1-3: Landmarks and domain containers handle zero/negative/empty bounds."""
    pt = Landmark(-0.25, 1.5, -0.5)
    assert pt.distance_to(pt) == pytest.approx(0.0)
    assert pt.distance_to(Landmark(0.75, 1.5, -0.5)) == pytest.approx(1.0)

    empty_face = FaceLandmarks([])
    assert empty_face.nose_tip == Landmark(0.0, 0.0, 0.0)
    assert empty_face.eye_aspect_ratio() == pytest.approx(0.0)
    assert empty_face.mouth_aspect_ratio() == pytest.approx(0.0)

    empty_pose = PoseLandmarks([])
    assert empty_pose.nose == Landmark(0.0, 0.0, 0.0)
    assert empty_pose.left_knee_angle() == pytest.approx(0.0)

    hand = HandLandmarks(make_hand_points())
    assert len(hand) == 21
    assert hand.wrist == hand[0]


def test_vision_result_and_config_edge_values(fake_mediapipe_tasks):
    """T2-A1-4: All-False VisionConfig suppresses all drawing/annotation output on non-empty results."""
    cfg = VisionConfig(
        landmark=False,
        connections=False,
        bbox=False,
        gesture=False,
        annotations=False,
        tracking=False,
        confidence=0.0,
        max_objects=1,
    )
    assert cfg.landmark is False
    assert cfg.connections is False
    assert cfg.tracking is False
    assert cfg.confidence == 0.0

    res = VisionResult()
    assert not res.detected
    assert res.track_ids is None
    assert res.blendshapes is None
    assert res.features is None
    assert res.image is None

    blank = np.zeros((160, 160, 3), dtype=np.uint8)
    populated = VisionResult(
        detected=True,
        landmarks=[HandLandmarks(make_hand_points((True, False, False, False, False)))],
        bbox=[BBox(0.2, 0.2, 0.8, 0.8)],
        gesture=[static.THUMBS_UP],
        handedness=["Right"],
        track_ids=[1],
    )
    drawn = draw_hand_results(blank, populated, cfg, copy=True)
    assert np.array_equal(drawn, blank)

    face_populated = VisionResult(
        detected=True,
        landmarks=[FaceLandmarks(make_face_points())],
        bbox=[BBox(0.2, 0.2, 0.8, 0.8)],
        gesture=[FaceExpression.SMILE],
        track_ids=[2],
    )
    assert np.array_equal(draw_face_results(blank, face_populated, cfg, copy=True), blank)

    pose_populated = VisionResult(
        detected=True,
        landmarks=[PoseLandmarks(make_pose_points("hands_up"))],
        bbox=[BBox(0.1, 0.1, 0.9, 0.9)],
        gesture=[PoseAction.HANDS_UP],
        track_ids=[3],
    )
    assert np.array_equal(draw_pose_results(blank, pose_populated, cfg, copy=True), blank)

    with HandModel(config=cfg, gesture_pack=static.pack) as model:
        annotated = model.annotate(blank, populated)
    assert np.array_equal(annotated, blank)


def test_logger_repeated_file_logging_and_missing_dir_behavior(tmp_path: Path):
    """T2-A1-5: Repeated enable_file_logging stays safe and missing parent dirs raise FileNotFoundError."""
    import os

    log_a = tmp_path / "first.log"
    log_b = tmp_path / "second.log"

    l1 = get_logger("same_name")
    l2 = get_logger("same_name")
    assert l1 is l2

    root_logger = logging.getLogger("gestures")
    with _managed_file_logging(log_a):
        count_after_first = sum(
            isinstance(h, logging.FileHandler) for h in root_logger.handlers
        )
        enable_file_logging(log_b)
        count_after_second = sum(
            isinstance(h, logging.FileHandler) for h in root_logger.handlers
        )
        assert count_after_first == count_after_second
        assert not log_b.exists()

    # With no active FileHandler, a non-existent nested parent directory raises FileNotFoundError
    nul_path = os.path.abspath(os.devnull).lower()
    stashed = [
        h
        for h in list(root_logger.handlers)
        if isinstance(h, logging.FileHandler)
        and os.path.abspath(getattr(h, "baseFilename", "")).lower() == nul_path
    ]
    for h in stashed:
        root_logger.removeHandler(h)
    try:
        with pytest.raises(FileNotFoundError):
            enable_file_logging(tmp_path / "missing_nested_dir" / "gestures.log")
    finally:
        for h in stashed:
            if h not in root_logger.handlers:
                root_logger.addHandler(h)


def test_model_loader_remote_sha256_mismatch_and_cache_hit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """T2-A1-6: ModelLoader returns cache hits without network and rejects checksum mismatches."""
    loader = ModelLoader(tmp_path)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    valid_bytes = b"valid-mediapipe-task-payload"
    valid_sha = hashlib.sha256(valid_bytes).hexdigest()
    cached_file = cache_dir / "custom_model.task"
    cached_file.write_bytes(valid_bytes)

    def fail_urlopen(*_args, **_kwargs):
        raise AssertionError("urlopen must not be called on cache hit")

    monkeypatch.setattr("gestures.models.loader.urlopen", fail_urlopen)
    resolved = loader.resolve(
        "custom",
        url="https://example.invalid/custom_model.task",
        sha256=valid_sha,
        cache_dir=cache_dir,
    )
    assert resolved == cached_file

    # Now test download path with checksum mismatch
    class _FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    monkeypatch.setattr(
        "gestures.models.loader.urlopen",
        lambda *_args, **_kwargs: _FakeResponse(b"corrupted-bytes"),
    )
    wrong_sha = hashlib.sha256(b"expected-different-bytes").hexdigest()
    with pytest.raises(ModelLoadError, match="SHA-256"):
        loader.resolve(
            "custom_bad",
            url="https://example.invalid/bad_model.task",
            sha256=wrong_sha,
            cache_dir=cache_dir,
        )
    assert not (cache_dir / "bad_model.task").exists()
    assert list(cache_dir.glob("*.download")) == []
