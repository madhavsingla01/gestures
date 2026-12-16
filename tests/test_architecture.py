"""Architecture, dependency boundary, API, protocol, lifecycle, and deduplication tests."""

from __future__ import annotations

import ast
import importlib
import inspect
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import gestures
from gestures.core.base_model import BaseVisionModel, Model
from gestures.core.capabilities import (
    ActionCapability,
    BBoxCapability,
    DrawingCapability,
    ExpressionCapability,
    GestureCapability,
    LandmarkCapability,
)
from gestures.core.config import VisionConfig
from gestures.core.events import EventManager, GestureEventTracker
from gestures.core.frame import Frame
from gestures.core.frame_buffer import FrameBuffer
from gestures.core.geometry import BaseLandmarks, calculate_bbox as core_calculate_bbox, extract_landmarks as core_extract_landmarks
from gestures.core.model_registry import ModelRegistry
from gestures.core.processors import (
    BasePostprocessor,
    BasePreprocessor,
    CallablePostprocessor,
    CallablePreprocessor,
    Processor,
    get_enhancer_factory,
)
from gestures.core.protocols import (
    DetectorProtocol,
    EnhancerProtocol,
    EventBusProtocol,
    FeatureExtractorProtocol,
    GestureClassifierProtocol,
    RendererProtocol,
    ResultRenderer,
    TemporalClassifierProtocol,
    TrackerProtocol,
)
from gestures.core.result import VisionResult
from gestures.core.tracker import Tracker
from gestures.core.types import Landmark
from gestures.models.loader import ModelAsset, ModelLoader
from gestures.models.mediapipe_detector import MediaPipeLandmarkerDetector
from gestures.registry import model_registry
from gestures.vision import Vision


class _TestModel(BaseVisionModel):
    def load_model(self):
        self.loaded = True

    def detect(self, value):
        return VisionResult(detected=True, confidence=[float(value)])


def test_processor_hooks_run_around_inference():
    model = _TestModel(
        model_path=None,
        config=VisionConfig(),
        preprocessors=[lambda value: value + 2],
        postprocessors=[lambda result: VisionResult(detected=result.detected, confidence=[result.confidence[0] * 3])],
    )

    result = model.process(4)

    assert result.confidence == [18.0]


def test_model_registry_creates_fresh_instances_and_validates_names():
    registry = ModelRegistry()
    registry.register("example", lambda value: {"value": value})

    assert registry.available == ("example",)
    assert registry.create("EXAMPLE", 1) == {"value": 1}
    assert registry.create("example", 2) == {"value": 2}


def test_model_loader_resolves_bundled_and_local_paths():
    with TemporaryDirectory() as temporary_directory:
        asset_dir = Path(temporary_directory)
        bundled = asset_dir / "demo.task"
        bundled.write_bytes(b"demo-model")
        loader = ModelLoader(asset_dir, assets=(ModelAsset("demo", "demo.task"),))

        assert loader.resolve("demo") == bundled.resolve()
        assert loader.resolve("ignored", model_path=bundled) == bundled.resolve()


def test_vision_facade_preserves_explicit_tracking_config():
    original_factory = model_registry.get_factory("hand")

    def fake_hand_model(*, config, **_kwargs):
        return type("FakeHandModel", (), {"config": config})()

    model_registry.register("hand", fake_hand_model, overwrite=True)
    try:
        vision = Vision.hand(config=VisionConfig(tracking=False))
        assert vision.model().config.tracking is False
    finally:
        model_registry.register("hand", original_factory, overwrite=True)


# ---------------------------------------------------------------------------
# AST & Graph Helpers for R5 Architecture Validation
# ---------------------------------------------------------------------------

_PACKAGE_ROOT = Path(gestures.__file__).resolve().parent


@dataclass(frozen=True)
class _ImportEdge:
    source: str
    target: str
    lineno: int
    in_function: bool
    in_type_checking: bool


@dataclass(frozen=True)
class _ModuleInfo:
    name: str
    path: Path
    is_package: bool
    tree: ast.Module


def _discover_modules() -> dict[str, _ModuleInfo]:
    modules: dict[str, _ModuleInfo] = {}
    for py_path in sorted(_PACKAGE_ROOT.rglob("*.py")):
        rel = py_path.relative_to(_PACKAGE_ROOT)
        parts = list(rel.parts)
        is_package = parts[-1] == "__init__.py"
        if is_package:
            parts = parts[:-1]
        else:
            parts[-1] = parts[-1][:-3]
        mod_name = "gestures" if not parts else "gestures." + ".".join(parts)
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        modules[mod_name] = _ModuleInfo(
            name=mod_name,
            path=py_path,
            is_package=is_package,
            tree=tree,
        )
    return modules


def _is_type_checking_guard(test: ast.AST) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def _resolve_relative_base(module_name: str, is_package: bool, level: int, raw_module: str | None) -> str:
    if level == 0:
        return raw_module or ""
    parts = module_name.split(".")
    anchor = parts if is_package else parts[:-1]
    ascend = level - 1
    if ascend > len(anchor):
        base_parts: list[str] = []
    elif ascend > 0:
        base_parts = anchor[:-ascend]
    else:
        base_parts = anchor
    if raw_module:
        return ".".join([*base_parts, raw_module]) if base_parts else raw_module
    return ".".join(base_parts)


def _collect_imports(modules: dict[str, _ModuleInfo]) -> list[_ImportEdge]:
    edges: list[_ImportEdge] = []
    known = set(modules.keys())

    for mod_name, info in modules.items():
        def visit(node: ast.AST, *, in_function: bool, in_type_checking: bool) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for child in ast.iter_child_nodes(node):
                    visit(child, in_function=True, in_type_checking=in_type_checking)
                return

            if isinstance(node, ast.If):
                tc = _is_type_checking_guard(node.test)
                for stmt in node.body:
                    visit(stmt, in_function=in_function, in_type_checking=in_type_checking or tc)
                for stmt in node.orelse:
                    visit(stmt, in_function=in_function, in_type_checking=in_type_checking)
                return

            if isinstance(node, ast.Import):
                for alias in node.names:
                    edges.append(
                        _ImportEdge(
                            source=mod_name,
                            target=alias.name,
                            lineno=node.lineno,
                            in_function=in_function,
                            in_type_checking=in_type_checking,
                        )
                    )
                return

            if isinstance(node, ast.ImportFrom):
                base = _resolve_relative_base(mod_name, info.is_package, node.level, node.module)
                resolved_targets: list[str] = []
                for alias in node.names:
                    if alias.name == "*":
                        if base:
                            resolved_targets.append(base)
                        continue
                    candidate = f"{base}.{alias.name}" if base else alias.name
                    if candidate in known:
                        resolved_targets.append(candidate)
                    elif base:
                        resolved_targets.append(base)
                if not resolved_targets and base:
                    resolved_targets.append(base)
                for target in dict.fromkeys(resolved_targets):
                    edges.append(
                        _ImportEdge(
                            source=mod_name,
                            target=target,
                            lineno=node.lineno,
                            in_function=in_function,
                            in_type_checking=in_type_checking,
                        )
                    )
                return

            for child in ast.iter_child_nodes(node):
                visit(child, in_function=in_function, in_type_checking=in_type_checking)

        for stmt in info.tree.body:
            visit(stmt, in_function=False, in_type_checking=False)

    return edges


def _tarjan_sccs(nodes: set[str], adjacency: dict[str, set[str]]) -> list[list[str]]:
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for neighbor in sorted(adjacency.get(node, ())):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])

        if lowlink[node] == indices[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            if len(component) > 1 or (len(component) == 1 and node in adjacency.get(node, ())):
                cycles.append(sorted(component))

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)
    return cycles


def _matches_module_prefix(imported: str, prefix: str) -> bool:
    return imported == prefix or imported.startswith(f"{prefix}.")


def _matches_segment(imported: str, forbidden: set[str]) -> bool:
    return any(segment in forbidden for segment in imported.split("."))


# ---------------------------------------------------------------------------
# R5-1: Zero Circular Dependencies & No Dynamic Import Bypass
# ---------------------------------------------------------------------------


def test_zero_circular_dependencies_and_no_dynamic_imports():
    modules = _discover_modules()
    assert len(modules) >= 131, f"Expected >= 131 modules under gestures/, found {len(modules)}"

    known = set(modules.keys())
    edges = _collect_imports(modules)

    runtime_adj: dict[str, set[str]] = {mod: set() for mod in known}
    all_adj: dict[str, set[str]] = {mod: set() for mod in known}

    for edge in edges:
        if edge.target not in known:
            continue
        all_adj[edge.source].add(edge.target)
        if not edge.in_type_checking:
            runtime_adj[edge.source].add(edge.target)

    runtime_cycles = _tarjan_sccs(known, runtime_adj)
    assert runtime_cycles == [], f"Runtime circular dependencies detected: {runtime_cycles}"

    all_cycles = _tarjan_sccs(known, all_adj)
    assert all_cycles == [], f"Circular dependencies (including TYPE_CHECKING) detected: {all_cycles}"

    dynamic_calls: list[str] = []
    for mod_name, info in modules.items():
        for node in ast.walk(info.tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in {"__import__", "import_module"}:
                    dynamic_calls.append(f"{mod_name}:{node.lineno} {func.id}")
                elif isinstance(func, ast.Attribute) and func.attr in {"import_module", "__import__"}:
                    dynamic_calls.append(f"{mod_name}:{node.lineno} {func.attr}")

    assert dynamic_calls == [], f"Dynamic imports bypassing AST checks found: {dynamic_calls}"


# ---------------------------------------------------------------------------
# R5-2: Strict Layer DAG & Separation of Concerns Boundaries
# ---------------------------------------------------------------------------


def test_layer_dependency_boundaries_and_separation_of_concerns():
    modules = _discover_modules()
    edges = _collect_imports(modules)
    violations: list[str] = []

    core_forbidden = {
        "preprocessing",
        "registry",
        "models",
        "hand",
        "face",
        "pose",
        "drawing",
        "gesture",
        "temporal",
        "pipeline",
        "vision",
        "input",
        "packs",
        "datasets",
        "calibration",
        "evaluation",
        "training",
        "fusion",
        "integrations",
        "plugins",
        "vision_ext",
        "cli",
        "camera_diagnostics",
    }
    drawing_forbidden = {
        "hand",
        "face",
        "pose",
        "models",
        "preprocessing",
        "gesture",
        "temporal",
        "pipeline",
        "vision",
        "input",
        "packs",
        "datasets",
        "calibration",
        "evaluation",
        "training",
        "fusion",
        "integrations",
        "plugins",
        "vision_ext",
        "cli",
        "camera_diagnostics",
    }
    detector_forbidden = {
        "drawing",
        "tracker",
        "events",
        "hand_gesture",
        "face_gestures",
        "pose_gestures",
        "packs",
        "gesture",
        "temporal",
    }
    classifier_forbidden = {"mediapipe", "cv2", "drawing", "input", "pipeline", "vision"}
    input_forbidden = {"camera_diagnostics", "cli", "pipeline", "vision", "hand", "face", "pose"}
    model_prep_forbidden = {"pipeline", "vision", "cli", "integrations", "plugins", "input"}
    extension_forbidden = {"cli", "input", "vision", "pipeline"}

    for edge in edges:
        src = edge.source
        tgt = edge.target
        scope = "TYPE_CHECKING" if edge.in_type_checking else ("local" if edge.in_function else "top-level")

        # 1. gestures.core.* cannot depend on higher layers.
        if _matches_module_prefix(src, "gestures.core"):
            for bad in core_forbidden:
                if _matches_module_prefix(tgt, f"gestures.{bad}") or _matches_module_prefix(tgt, bad):
                    violations.append(f"[core] {src}:{edge.lineno} ({scope}) -> {tgt}")

        # 2. gestures.drawing.* cannot depend on domain models, pipeline, vision, input, packs, cli.
        if _matches_module_prefix(src, "gestures.drawing"):
            for bad in drawing_forbidden:
                if _matches_module_prefix(tgt, f"gestures.{bad}") or _matches_module_prefix(tgt, bad):
                    violations.append(f"[drawing] {src}:{edge.lineno} ({scope}) -> {tgt}")

        # 3. Detectors cannot import rendering, tracking, events, classifiers, or packs.
        if src.endswith("_detector") or src == "gestures.models.mediapipe_detector":
            if _matches_segment(tgt, detector_forbidden):
                violations.append(f"[detector] {src}:{edge.lineno} ({scope}) -> {tgt}")

        # 4. Pure classifiers / temporal / packs cannot import mediapipe, cv2, drawing, input, pipeline, vision.
        is_classifier_layer = (
            src.endswith("_gesture")
            or src.endswith("_gestures")
            or _matches_module_prefix(src, "gestures.gesture")
            or _matches_module_prefix(src, "gestures.temporal")
            or _matches_module_prefix(src, "gestures.packs")
        )
        if is_classifier_layer:
            if _matches_segment(tgt, classifier_forbidden):
                violations.append(f"[classifier/temporal/packs] {src}:{edge.lineno} ({scope}) -> {tgt}")

        # 5. Domain modules cannot import private packs._* or concrete packs.{hand,face,pose}.* (packs.base allowed).
        if (
            _matches_module_prefix(src, "gestures.hand")
            or _matches_module_prefix(src, "gestures.face")
            or _matches_module_prefix(src, "gestures.pose")
        ):
            parts = tgt.split(".")
            if len(parts) >= 3 and parts[0] == "gestures" and parts[1] == "packs":
                if parts[2].startswith("_") or parts[2] in {"hand", "face", "pose"}:
                    violations.append(f"[domain->packs] {src}:{edge.lineno} ({scope}) -> {tgt}")

        # 6. Pipeline orchestration must stay decoupled from cv2 / mediapipe.
        if _matches_module_prefix(src, "gestures.pipeline"):
            if _matches_segment(tgt, {"cv2", "mediapipe"}):
                violations.append(f"[pipeline] {src}:{edge.lineno} ({scope}) -> {tgt}")

        # 7. Input layer cannot depend on root diagnostics, CLI, domain models, pipeline, or vision.
        if _matches_module_prefix(src, "gestures.input"):
            for bad in input_forbidden:
                if _matches_module_prefix(tgt, f"gestures.{bad}"):
                    violations.append(f"[input] {src}:{edge.lineno} ({scope}) -> {tgt}")

        # 8. Models & preprocessing stay below orchestration, input, CLI, and ecosystem layers.
        if _matches_module_prefix(src, "gestures.models") or _matches_module_prefix(src, "gestures.preprocessing"):
            for bad in model_prep_forbidden:
                if _matches_module_prefix(tgt, f"gestures.{bad}"):
                    violations.append(f"[models/prep] {src}:{edge.lineno} ({scope}) -> {tgt}")

        # 9. Inference-only gesture layer (incl. ExportedClassifierBundle) must never import gestures.training.
        if _matches_module_prefix(src, "gestures.gesture") and _matches_module_prefix(tgt, "gestures.training"):
            violations.append(f"[gesture->training] {src}:{edge.lineno} ({scope}) -> {tgt}")

        # 10. Extension/ML subpackages cannot depend on CLI, input, vision, or pipeline.
        if any(
            _matches_module_prefix(src, f"gestures.{pkg}")
            for pkg in ("datasets", "calibration", "evaluation", "training", "fusion")
        ):
            for bad in extension_forbidden:
                if _matches_module_prefix(tgt, f"gestures.{bad}"):
                    violations.append(f"[extension] {src}:{edge.lineno} ({scope}) -> {tgt}")

    assert violations == [], "Layer/SoC boundary violations:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# R5-3: Explicit __all__, Backend Isolation & Backward Compatibility
# ---------------------------------------------------------------------------


def _ast_defines_all(tree: ast.Module) -> bool:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    return True
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id == "__all__":
                return True
    return False


def test_explicit_all_backend_isolation_and_backward_compatibility():
    modules = _discover_modules()
    assert len(modules) >= 131

    missing_ast_all: list[str] = []
    missing_runtime_all: list[str] = []
    private_exports: list[str] = []
    unresolvable_exports: list[str] = []

    for mod_name, info in modules.items():
        if not _ast_defines_all(info.tree):
            missing_ast_all.append(mod_name)
        mod = importlib.import_module(mod_name)
        if not hasattr(mod, "__all__") or not isinstance(mod.__all__, (list, tuple)):
            missing_runtime_all.append(mod_name)
            continue
        for sym in mod.__all__:
            if sym.startswith("_"):
                private_exports.append(f"{mod_name}.{sym}")
            if not hasattr(mod, sym):
                unresolvable_exports.append(f"{mod_name}.{sym}")

    assert missing_ast_all == [], f"Modules missing AST __all__: {missing_ast_all}"
    assert missing_runtime_all == [], f"Modules missing runtime __all__: {missing_runtime_all}"
    assert private_exports == [], f"Private symbols exported in __all__: {private_exports}"
    assert unresolvable_exports == [], f"Unresolvable symbols in __all__: {unresolvable_exports}"

    # Backend isolation: MediaPipe*Detector classes must stay out of top-level and domain __all__.
    import gestures.face as face_pkg
    import gestures.hand as hand_pkg
    import gestures.pose as pose_pkg

    backend_detectors = {
        "MediaPipeHandDetector",
        "MediaPipeFaceDetector",
        "MediaPipePoseDetector",
        "MediaPipeLandmarkerDetector",
    }
    for pkg_name, pkg in (
        ("gestures", gestures),
        ("gestures.hand", hand_pkg),
        ("gestures.face", face_pkg),
        ("gestures.pose", pose_pkg),
    ):
        leaked = backend_detectors & set(pkg.__all__)
        assert not leaked, f"{pkg_name}.__all__ leaks backend detector(s): {sorted(leaked)}"

    # Backward compatibility: public surface, aliases, compat shims, bare object.__new__, monkeypatch targets.
    assert len(gestures.__all__) >= 135
    for sym in gestures.__all__:
        assert hasattr(gestures, sym), f"gestures.{sym} missing"
    assert gestures.Model is gestures.BaseVisionModel
    assert gestures.LightingAndNoiseReducer is gestures.ImageEnhancer

    from gestures.hand import hand_geometry
    from gestures.packs.hand import _helpers

    for attr in ("dist", "dist3d", "angle", "get_fingers_state", "tips_touching", "finger_pointing_direction"):
        assert getattr(_helpers, attr) is getattr(hand_geometry, attr)

    from gestures.face.face_model import FaceModel
    from gestures.hand.hand_model import HandModel
    from gestures.pose.pose_model import PoseModel

    for cls in (HandModel, FaceModel, PoseModel):
        bare = object.__new__(cls)
        empty = bare.detect(None)
        assert empty.detected is False
        assert bare.get_bbox(empty) is None
        assert bare.get_gesture(empty) == []
        if cls is FaceModel:
            assert bare.get_expression(empty) == []
        if cls is PoseModel:
            assert bare.get_action(empty) == []
        bare.close()
        bare.close()  # idempotent on bare shell

    import gestures.camera_diagnostics as cam_diag
    import gestures.input.camera as cam_mod
    import gestures.input.video as vid_mod
    import gestures.registry as reg_mod

    assert hasattr(cam_diag, "cv2")
    assert hasattr(cam_mod, "cv2")
    assert hasattr(vid_mod, "cv2")
    assert hasattr(reg_mod, "model_registry")


# ---------------------------------------------------------------------------
# R5-4: Standardized ABCs, @runtime_checkable Protocols, DI & Lifecycles
# ---------------------------------------------------------------------------


def test_abcs_cannot_be_instantiated_and_concrete_subclasses_conform():
    from gestures.drawing.common import BaseResultRenderer
    from gestures.drawing.face_drawer import FaceRenderer
    from gestures.drawing.hand_drawer import HandRenderer
    from gestures.drawing.overlay_drawer import DynamicTextComponent, TextComponent, UIComponent
    from gestures.drawing.pose_drawer import PoseRenderer
    from gestures.face.face_landmarks import FaceLandmarks
    from gestures.face.face_model import FaceModel
    from gestures.gesture.classifier import (
        BaseGestureClassifier,
        BaseTemporalClassifier,
        MLGestureClassifier,
        RuleBasedClassifier,
        SequenceGestureClassifier,
    )
    from gestures.hand.hand_landmarks import HandLandmarks
    from gestures.hand.hand_model import HandModel
    from gestures.input.base import BaseInput
    from gestures.input.camera import Camera
    from gestures.input.image import Image
    from gestures.input.video import Video
    from gestures.pose.pose_landmarks import PoseLandmarks
    from gestures.pose.pose_model import PoseModel
    from gestures.preprocessing.enhancer import ImageEnhancer
    from gestures.preprocessing.lighting import CLAHEEnhancer, GammaCorrector, LightingEnhancer
    from gestures.preprocessing.noise import NoiseReducer
    from gestures.temporal.classifier import RuleBasedTemporalClassifier

    abstract_cases: list[tuple[type[Any], tuple[Any, ...]]] = [
        (BaseVisionModel, (None, VisionConfig())),
        (BaseInput, ()),
        (BaseGestureClassifier, ()),
        (BaseTemporalClassifier, ()),
        (BasePreprocessor, ()),
        (BasePostprocessor, ()),
        (UIComponent, ()),
        (LandmarkCapability, ()),
        (BBoxCapability, ()),
        (GestureCapability, ()),
        (ExpressionCapability, ()),
        (ActionCapability, ()),
        (DrawingCapability, ()),
    ]
    for abc_cls, init_args in abstract_cases:
        assert inspect.isabstract(abc_cls), f"{abc_cls.__name__} must be abstract"
        with pytest.raises(TypeError):
            abc_cls(*init_args)

    # Domain model inheritance & exact capability conformance
    assert issubclass(HandModel, (BaseVisionModel, LandmarkCapability, BBoxCapability, GestureCapability, DrawingCapability))
    assert not issubclass(HandModel, ExpressionCapability)
    assert not issubclass(HandModel, ActionCapability)

    assert issubclass(
        FaceModel,
        (BaseVisionModel, LandmarkCapability, BBoxCapability, GestureCapability, ExpressionCapability, DrawingCapability),
    )
    assert not issubclass(FaceModel, ActionCapability)

    assert issubclass(PoseModel, (BaseVisionModel, LandmarkCapability, BBoxCapability, ActionCapability, DrawingCapability))
    assert not issubclass(PoseModel, GestureCapability)
    assert not issubclass(PoseModel, ExpressionCapability)

    # Concrete subclasses across subsystems
    assert issubclass(Camera, BaseInput)
    assert issubclass(Video, BaseInput)
    assert issubclass(Image, BaseInput)

    assert issubclass(RuleBasedClassifier, BaseGestureClassifier)
    assert issubclass(MLGestureClassifier, BaseGestureClassifier)
    assert issubclass(SequenceGestureClassifier, BaseGestureClassifier)
    assert issubclass(RuleBasedTemporalClassifier, BaseTemporalClassifier)
    assert issubclass(SequenceGestureClassifier, BaseTemporalClassifier)

    for pre_cls in (
        CallablePreprocessor,
        ImageEnhancer,
        LightingEnhancer,
        CLAHEEnhancer,
        GammaCorrector,
        NoiseReducer,
    ):
        assert issubclass(pre_cls, BasePreprocessor)
    assert issubclass(CallablePostprocessor, BasePostprocessor)

    assert issubclass(TextComponent, UIComponent)
    assert issubclass(DynamicTextComponent, UIComponent)

    for lm_cls in (HandLandmarks, FaceLandmarks, PoseLandmarks):
        assert issubclass(lm_cls, BaseLandmarks)
        assert issubclass(lm_cls, list)

    for renderer_cls in (HandRenderer, FaceRenderer, PoseRenderer):
        assert issubclass(renderer_cls, BaseResultRenderer)


def test_runtime_checkable_protocols_conformance(tmp_path: Path):
    from gestures.core import capabilities as cap_mod
    from gestures.core import protocols as proto_mod
    from gestures.drawing.common import BaseResultRenderer
    from gestures.drawing.face_drawer import FaceRenderer
    from gestures.drawing.hand_drawer import HandRenderer
    from gestures.drawing.pose_drawer import PoseRenderer
    from gestures.face.face_detector import MediaPipeFaceDetector
    from gestures.gesture.classifier import MLGestureClassifier, RuleBasedClassifier, SequenceGestureClassifier
    from gestures.gesture.feature_extractor import FeatureExtractor
    from gestures.hand.hand_detector import MediaPipeHandDetector
    from gestures.pose.pose_detector import MediaPipePoseDetector
    from gestures.preprocessing.enhancer import ImageEnhancer
    from gestures.preprocessing.lighting import CLAHEEnhancer, GammaCorrector, LightingEnhancer
    from gestures.preprocessing.noise import NoiseReducer
    from gestures.temporal.classifier import RuleBasedTemporalClassifier

    # All 16 protocols in core.protocols (+ Processor in core.processors) are runtime-checkable and re-exported identically.
    assert len(proto_mod.__all__) == 16
    for name in proto_mod.__all__:
        proto = getattr(proto_mod, name)
        assert getattr(proto, "_is_protocol", False) is True
        assert getattr(proto, "_is_runtime_protocol", False) is True
        assert getattr(cap_mod, name) is proto
    assert getattr(Processor, "_is_protocol", False) is True
    assert getattr(Processor, "_is_runtime_protocol", False) is True

    # DetectorProtocol (method-only -> issubclass and isinstance)
    for det_cls in (MediaPipeLandmarkerDetector, MediaPipeHandDetector, MediaPipeFaceDetector, MediaPipePoseDetector):
        assert issubclass(det_cls, DetectorProtocol)

    task_file = tmp_path / "dummy.task"
    task_file.write_bytes(b"stub")

    class _FakeLandmarker:
        @staticmethod
        def create_from_options(_options):
            return SimpleNamespace(detect=lambda _img: None, close=lambda: None)

    with MediaPipeLandmarkerDetector(
        task_file,
        landmarker_cls=_FakeLandmarker,
        options_factory=lambda base, mode: (base, mode),
    ) as det_instance:
        assert isinstance(det_instance, DetectorProtocol)

    # Note: TrackerProtocol and TemporalClassifierProtocol declare non-method attributes (`objects`, `min_frames`),
    # so Python 3.12 supports isinstance() for them but raises TypeError on issubclass().
    assert isinstance(Tracker(), TrackerProtocol)
    assert isinstance(RuleBasedTemporalClassifier({}), TemporalClassifierProtocol)
    assert isinstance(SequenceGestureClassifier(object(), {}), TemporalClassifierProtocol)

    # Method-only protocols: both issubclass and isinstance
    assert issubclass(EventManager, EventBusProtocol)
    assert isinstance(EventManager(), EventBusProtocol)

    for renderer_cls in (BaseResultRenderer, HandRenderer, FaceRenderer, PoseRenderer):
        assert issubclass(renderer_cls, RendererProtocol)
        assert issubclass(renderer_cls, ResultRenderer)
    assert isinstance(BaseResultRenderer(lambda img, res, cfg, **kw: img), RendererProtocol)
    assert isinstance(HandRenderer(), RendererProtocol)
    assert isinstance(FaceRenderer(), RendererProtocol)
    assert isinstance(PoseRenderer(), RendererProtocol)

    assert issubclass(FeatureExtractor, FeatureExtractorProtocol)
    assert isinstance(FeatureExtractor(), FeatureExtractorProtocol)

    for clf_cls in (RuleBasedClassifier, MLGestureClassifier, SequenceGestureClassifier):
        assert issubclass(clf_cls, GestureClassifierProtocol)
    assert isinstance(RuleBasedClassifier({}), GestureClassifierProtocol)
    assert isinstance(MLGestureClassifier(object(), {}), GestureClassifierProtocol)
    assert isinstance(SequenceGestureClassifier(object(), {}), GestureClassifierProtocol)

    for enh_cls in (ImageEnhancer, LightingEnhancer, CLAHEEnhancer, GammaCorrector, NoiseReducer):
        assert issubclass(enh_cls, EnhancerProtocol)
        assert issubclass(enh_cls, Processor)
        inst = enh_cls()
        assert isinstance(inst, EnhancerProtocol)
        assert isinstance(inst, Processor)

    assert isinstance(CallablePreprocessor(lambda x: x), Processor)
    assert isinstance(CallablePostprocessor(lambda x: x), Processor)


class _StubDetector:
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.detect_calls = 0
        self.close_calls = 0

    def detect(self, image: Any, mp_image: Any = None) -> Any:
        _ = (image, mp_image)
        self.detect_calls += 1
        return self.payload

    def close(self) -> None:
        self.close_calls += 1

    def __enter__(self) -> _StubDetector:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


class _StubTracker:
    def __init__(self) -> None:
        self.objects: dict[int, tuple[float, float, float]] = {}
        self.update_calls = 0
        self.reset_calls = 0

    def update(self, current_centroids: Any) -> list[int]:
        self.update_calls += 1
        ids: list[int] = []
        for idx, pt in enumerate(current_centroids, start=1):
            self.objects[idx] = pt
            ids.append(idx)
        return ids

    def reset(self) -> None:
        self.reset_calls += 1
        self.objects.clear()


class _StubRenderer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def draw(self, image: np.ndarray, result: VisionResult, style: Any = None, copy: bool = True) -> np.ndarray:
        self.calls.append({"result": result, "style": style, "copy": copy})
        return image.copy() if copy else image


def _make_fake_landmarks(count: int) -> list[SimpleNamespace]:
    return [SimpleNamespace(x=0.1 + 0.01 * i, y=0.2 + 0.01 * i, z=0.0) for i in range(count)]


@pytest.mark.parametrize("task", ["hand", "face", "pose"])
def test_domain_models_constructor_di_and_lifecycle_without_task_inference(task: str):
    from gestures.face.face_model import FaceModel
    from gestures.hand.hand_model import HandModel
    from gestures.pose.pose_model import PoseModel

    if task == "hand":
        payload = SimpleNamespace(
            hand_landmarks=[_make_fake_landmarks(21)],
            handedness=[[SimpleNamespace(category_name="Right")]],
        )
        model_cls = HandModel
        state_attr = "_active_gestures"
    elif task == "face":
        payload = SimpleNamespace(
            face_landmarks=[_make_fake_landmarks(468)],
            face_blendshapes=[[SimpleNamespace(category_name="jawOpen", score=0.0)]],
        )
        model_cls = FaceModel
        state_attr = "_active_expressions"
    else:
        payload = SimpleNamespace(pose_landmarks=[_make_fake_landmarks(33)])
        model_cls = PoseModel
        state_attr = "_active_actions"

    detector = _StubDetector(payload)
    tracker = _StubTracker()
    events = EventManager()
    renderer = _StubRenderer()
    active_states: dict[int, str] = {}
    event_tracker = GestureEventTracker(events, active_states=active_states)
    style_sentinel = object()

    extra_kwargs: dict[str, Any] = {}
    extractor_factory_calls = 0
    temporal_calls: list[int] = []
    temporal_cleanup_calls: list[set[int]] = []

    if task == "hand":
        class _FakeExtractor:
            def extract(self, landmarks: Any, timestamp: Any = None) -> dict[str, Any]:
                _ = timestamp
                return {"count": len(landmarks)}

        def _make_extractor() -> _FakeExtractor:
            nonlocal extractor_factory_calls
            extractor_factory_calls += 1
            return _FakeExtractor()

        class _FakeTemporalEngine:
            def update(self, track_id: int, _features: Any) -> SimpleNamespace:
                temporal_calls.append(track_id)
                return SimpleNamespace(label="WAVE_TEST")

            def cleanup(self, active_ids: set[int]) -> None:
                temporal_cleanup_calls.append(set(active_ids))

        extra_kwargs["feature_extractor_factory"] = _make_extractor
        extra_kwargs["temporal_engine"] = _FakeTemporalEngine()

    config = VisionConfig(landmark=True, bbox=True, gesture=True, tracking=True, annotations=True)
    model = model_cls(
        config=config,
        model_path="unused.task",
        drawing_style=style_sentinel,
        detector=detector,
        tracker=tracker,
        events=events,
        renderer=renderer,
        event_tracker=event_tracker,
        **extra_kwargs,
    )

    assert model.detector is detector
    assert model.tracker is tracker
    assert model.events is events
    assert model.renderer is renderer
    assert model._event_tracker is event_tracker

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    with model as entered:
        assert entered is model
        res = model.infer(frame)
        assert res.detected is True
        assert detector.detect_calls == 1
        assert tracker.update_calls == 1
        assert len(renderer.calls) == 1
        assert renderer.calls[0]["style"] is style_sentinel
        if task == "hand":
            assert extractor_factory_calls == 1
            assert temporal_calls == [1]
            assert res.gesture and res.gesture[0].name == "WAVE_TEST"

    # __exit__ called close() once; calling close() again must be idempotent.
    model.close()
    assert detector.close_calls == 1
    assert tracker.reset_calls == 1
    assert model.detector is None
    assert getattr(model, state_attr) == {}
    if task == "hand":
        assert model.feature_extractors == {}
        assert set() in temporal_cleanup_calls

    with pytest.raises(RuntimeError):
        model.infer(frame)
    with pytest.raises(RuntimeError):
        model.process(frame)
    with pytest.raises(RuntimeError):
        model.process_frame(frame)
    with pytest.raises(RuntimeError):
        model.annotate(frame, VisionResult())
    with pytest.raises(RuntimeError):
        model.__enter__()


def test_mediapipe_landmarker_detector_lifecycle_and_error_handling(tmp_path: Path):
    from gestures.core.exceptions import ModelLoadError

    missing = tmp_path / "does_not_exist.task"
    with pytest.raises(ModelLoadError):
        MediaPipeLandmarkerDetector(
            missing,
            landmarker_cls=object(),
            options_factory=lambda base, mode: (base, mode),
        )

    task_file = tmp_path / "valid.task"
    task_file.write_bytes(b"fake-task-bytes")

    seen: dict[str, Any] = {"closed": 0, "images": []}

    class _FakeInnerLandmarker:
        def detect(self, mp_img: Any) -> str:
            seen["images"].append(mp_img.numpy_view().copy())
            return "ok"

        def close(self) -> None:
            seen["closed"] += 1

    class _FakeLandmarkerCls:
        @staticmethod
        def create_from_options(options: Any) -> _FakeInnerLandmarker:
            seen["options"] = options
            return _FakeInnerLandmarker()

    with pytest.raises(ModelLoadError):
        MediaPipeLandmarkerDetector(
            task_file,
            landmarker_cls=SimpleNamespace(create_from_options=lambda _opts: (_ for _ in ()).throw(RuntimeError("boom"))),
            options_factory=lambda base, mode: (base, mode),
        )

    det = MediaPipeLandmarkerDetector(
        task_file,
        landmarker_cls=_FakeLandmarkerCls,
        options_factory=lambda base, mode: (base, mode),
    )
    bgr = np.array([[[10, 20, 30]]], dtype=np.uint8)  # B=10, G=20, R=30
    with det as entered:
        assert entered is det
        assert det.detect(bgr) == "ok"
        assert tuple(seen["images"][0][0, 0]) == (30, 20, 10)  # RGB converted

    det.close()  # idempotent
    assert seen["closed"] == 1
    assert det.detector is None
    with pytest.raises(RuntimeError):
        det.detect(bgr)
    with pytest.raises(RuntimeError):
        det.__enter__()


def test_pipeline_vision_base_model_and_inputs_di_and_lifecycle(monkeypatch: pytest.MonkeyPatch):
    import cv2
    from gestures.hand.hand_model import HandModel
    from gestures.input.base import BaseInput
    from gestures.input.camera import Camera
    from gestures.input.image import Image
    from gestures.input.video import Video
    from gestures.pipeline.pipeline import VisionPipeline

    baseline_registry = BaseVisionModel.get_registry()
    baseline_enhancer = get_enhancer_factory()
    baseline_hand_factory = model_registry.get_factory("hand")

    # 1. VisionPipeline: buffer DI, single-preprocess & single-draw per step, shared-model close dedup.
    payload = SimpleNamespace(
        hand_landmarks=[_make_fake_landmarks(21)],
        handedness=[[SimpleNamespace(category_name="Left")]],
    )
    detector = _StubDetector(payload)
    renderer = _StubRenderer()
    preprocess_calls = 0

    def _counting_pre(img: np.ndarray) -> np.ndarray:
        nonlocal preprocess_calls
        preprocess_calls += 1
        return img

    shared_model = HandModel(
        config=VisionConfig(landmark=True, annotations=True),
        model_path="unused.task",
        preprocessors=[_counting_pre],
        detector=detector,
        renderer=renderer,
    )
    custom_buffer = FrameBuffer(max_size=4)
    single_pipe = VisionPipeline(models={"hand": shared_model}, buffer=FrameBuffer(max_size=2))
    frame = np.zeros((24, 24, 3), dtype=np.uint8)
    single_out = single_pipe.process_frame(frame)
    assert isinstance(single_out, np.ndarray)
    assert preprocess_calls == 1
    assert detector.detect_calls == 1
    assert len(renderer.calls) == 1

    pipeline = VisionPipeline(models={"primary": shared_model, "alias": shared_model}, buffer=custom_buffer)
    assert pipeline.buffer is custom_buffer

    with pipeline as entered_pipe:
        assert entered_pipe is pipeline
        out = pipeline.process_frame(frame)
        assert isinstance(out, np.ndarray)
        assert len(custom_buffer) == 1
        # Shared model appears under 2 keys: each pipeline slot runs detect+preprocess once and draw once.
        assert preprocess_calls == 3
        assert detector.detect_calls == 3
        assert len(renderer.calls) == 3

    pipeline.close()  # idempotent
    assert detector.close_calls == 1  # shared model closed once
    assert len(custom_buffer) == 0
    with pytest.raises(RuntimeError):
        pipeline.process(frame)
    with pytest.raises(RuntimeError):
        pipeline.process_frame(frame)
    with pytest.raises(RuntimeError):
        pipeline.__enter__()

    # 2. Vision facade & Model.load registry DI without mutating global singletons.
    from gestures.face.face_model import FaceModel
    from gestures.pose.pose_model import PoseModel

    custom_registry = ModelRegistry()
    created: list[Any] = []

    def _hand_factory(**kwargs: Any) -> HandModel:
        kwargs.setdefault("model_path", "unused.task")
        if kwargs["model_path"] is None:
            kwargs["model_path"] = "unused.task"
        m = HandModel(
            detector=_StubDetector(SimpleNamespace(hand_landmarks=[], handedness=[])),
            **kwargs,
        )
        created.append(m)
        return m

    def _face_factory(**kwargs: Any) -> FaceModel:
        kwargs["model_path"] = kwargs.get("model_path") or "unused.task"
        m = FaceModel(
            detector=_StubDetector(SimpleNamespace(face_landmarks=[], face_blendshapes=[])),
            **kwargs,
        )
        created.append(m)
        return m

    def _pose_factory(**kwargs: Any) -> PoseModel:
        kwargs["model_path"] = kwargs.get("model_path") or "unused.task"
        m = PoseModel(
            detector=_StubDetector(SimpleNamespace(pose_landmarks=[])),
            **kwargs,
        )
        created.append(m)
        return m

    custom_registry.register("hand", _hand_factory)
    custom_registry.register("face", _face_factory)
    custom_registry.register("pose", _pose_factory)
    loaded = Model.load("hand", config=VisionConfig(tracking=False), registry=custom_registry)
    assert loaded is created[0]
    loaded.close()

    with Vision.hand(config=VisionConfig(tracking=False), registry=custom_registry) as vis:
        assert vis.model() is created[1]
        assert vis.process(frame)["hand"].detected is False
    vis.close()  # idempotent
    assert created[1]._closed is True
    with pytest.raises(RuntimeError):
        vis.process(frame)
    with pytest.raises(RuntimeError):
        vis.process_frame(frame)
    with pytest.raises(RuntimeError):
        vis.__enter__()

    with Vision.face(config=VisionConfig(tracking=False), registry=custom_registry) as vis_face:
        assert vis_face.model("face") is created[2]
        assert vis_face.process(frame)["face"].detected is False
    assert created[2]._closed is True

    with Vision.pose(config=VisionConfig(tracking=False), registry=custom_registry) as vis_pose:
        assert vis_pose.model("pose") is created[3]
        assert vis_pose.process(frame)["pose"].detected is False
    assert created[3]._closed is True

    # 3. BaseVisionModel & Frame.enhanced enhancer_factory DI.
    enhancer_calls: list[dict[str, Any]] = []

    class _FakeEnhancer:
        def process(self, image: np.ndarray) -> np.ndarray:
            return image + 1

    def _fake_enhancer_factory(**kwargs: Any) -> _FakeEnhancer:
        enhancer_calls.append(kwargs)
        return _FakeEnhancer()

    class _ArrayModel(BaseVisionModel):
        def load_model(self) -> None:
            self.loaded = True

        def detect(self, image: np.ndarray) -> VisionResult:
            return VisionResult(detected=True, confidence=[float(np.mean(image))])

    enh_model = _ArrayModel(
        model_path=None,
        config=VisionConfig(lighting_correction=True),
        enhancer_factory=_fake_enhancer_factory,
    )
    assert len(enhancer_calls) == 1
    enh_res = enh_model.process(np.zeros((4, 4, 3), dtype=np.uint8))
    assert enh_res.detected is True
    assert enh_res.confidence == [1.0]
    enh_model.close()

    enhanced_frame = Frame(image=np.zeros((4, 4, 3), dtype=np.uint8)).enhanced(
        enhancer_factory=_fake_enhancer_factory,
    )
    assert int(enhanced_frame.image[0, 0, 0]) == 1
    assert len(enhancer_calls) == 2

    # 4. BaseInput lifecycle (Camera, Video, Image + custom BaseInput subclass).
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    class _CountingInput(BaseInput):
        def __init__(self) -> None:
            super().__init__()
            self.stop_calls = 0

        def start(self) -> _CountingInput:
            self._closed = False
            return self

        def stop(self) -> None:
            self.stop_calls += 1

        def run(self, process_fn: Any = None, **kwargs: Any) -> None:
            _ = (process_fn, kwargs)

    custom_input = _CountingInput()
    with custom_input as src:
        assert src is custom_input
    custom_input.close()
    assert custom_input.stop_calls == 1

    for input_obj in (Camera(camera_id=0), Video("nonexistent.mp4"), Image("nonexistent.png")):
        with input_obj as entered_input:
            assert entered_input is input_obj
        input_obj.close()
        assert input_obj._closed is True

    # Global singletons must remain completely untouched.
    assert BaseVisionModel.get_registry() is baseline_registry
    assert get_enhancer_factory() is baseline_enhancer
    assert model_registry.get_factory("hand") is baseline_hand_factory


# ---------------------------------------------------------------------------
# R5-5: Deduplication Enforcement (AST + Runtime Identity & Equivalence)
# ---------------------------------------------------------------------------


def _defined_functions(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    return {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }


def _class_method_names(tree: ast.Module, class_name: str) -> set[str]:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                stmt.name
                for stmt in node.body
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    return set()


def _imported_names_from(tree: ast.Module, module_name: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == module_name:
            for alias in node.names:
                names.add(alias.name)
    return names


def test_deduplication_delegation_enforcement():
    modules = _discover_modules()

    forbidden_duplicate_defs = {"_calculate_bbox", "_extract_landmarks", "_angle_at", "_apply_bgra"}
    for mod_name, info in modules.items():
        fn_names = set(_defined_functions(info.tree).keys())
        overlap = fn_names & forbidden_duplicate_defs
        assert not overlap, f"Duplicate helper(s) {sorted(overlap)} found in {mod_name}"
        if "_get_landmark" in fn_names:
            assert mod_name == "gestures.core.geometry", f"Unexpected _get_landmark def in {mod_name}"
        if "calculate_bbox" in fn_names:
            assert mod_name in {
                "gestures.core.geometry",
                "gestures.hand.hand_utils",
                "gestures.face.face_utils",
                "gestures.pose.pose_utils",
            }, f"Unexpected calculate_bbox def in {mod_name}"
        if "extract_landmarks" in fn_names:
            assert mod_name in {
                "gestures.core.geometry",
                "gestures.hand.hand_landmarks",
                "gestures.face.face_landmarks",
                "gestures.pose.pose_landmarks",
            }, f"Unexpected extract_landmarks def in {mod_name}"
        if "apply_preserving_alpha" in fn_names:
            assert mod_name == "gestures.preprocessing._utils", f"Unexpected apply_preserving_alpha def in {mod_name}"

    # Thin wrappers must import & delegate to core.geometry.
    for mod_name in ("gestures.hand.hand_utils", "gestures.face.face_utils", "gestures.pose.pose_utils"):
        tree = modules[mod_name].tree
        assert "calculate_bbox" in _imported_names_from(tree, "gestures.core.geometry")
    for mod_name in ("gestures.hand.hand_landmarks", "gestures.face.face_landmarks", "gestures.pose.pose_landmarks"):
        tree = modules[mod_name].tree
        assert "extract_landmarks" in _imported_names_from(tree, "gestures.core.geometry")
        assert "BaseLandmarks" in _imported_names_from(tree, "gestures.core.geometry")

    assert {"angle_2d", "distance_2d", "distance_3d"} <= _imported_names_from(
        modules["gestures.hand.hand_geometry"].tree,
        "gestures.core.geometry",
    )
    assert "angle_2d" in _imported_names_from(
        modules["gestures.gesture.feature_extractor"].tree,
        "gestures.core.geometry",
    )

    # Drawing modules must share drawing.common and drawing.colors.
    for drawer_mod in ("gestures.drawing.hand_drawer", "gestures.drawing.face_drawer", "gestures.drawing.pose_drawer"):
        imported = _imported_names_from(modules[drawer_mod].tree, "gestures.drawing.common")
        assert {
            "BaseResultRenderer",
            "prepare_canvas",
            "landmarks_to_pixels",
            "draw_bboxes",
            "draw_label",
            "draw_landmark_points",
            "landmark_anchor",
        } <= imported
    for color_consumer in ("gestures.drawing.style", "gestures.drawing.overlay_drawer"):
        assert "resolve_color" in _imported_names_from(modules[color_consumer].tree, "gestures.drawing.colors")

    # Preprocessing lighting/noise must share apply_preserving_alpha.
    for prep_mod in ("gestures.preprocessing.lighting", "gestures.preprocessing.noise"):
        assert "apply_preserving_alpha" in _imported_names_from(modules[prep_mod].tree, "gestures.preprocessing._utils")

    # MediaPipe detectors inherit MediaPipeLandmarkerDetector without duplicating detect/close/__enter__/__exit__.
    for det_mod, cls_name in (
        ("gestures.hand.hand_detector", "MediaPipeHandDetector"),
        ("gestures.face.face_detector", "MediaPipeFaceDetector"),
        ("gestures.pose.pose_detector", "MediaPipePoseDetector"),
    ):
        methods = _class_method_names(modules[det_mod].tree, cls_name)
        assert not (methods & {"detect", "close", "__enter__", "__exit__"}), (
            f"{cls_name} must inherit lifecycle/detect from MediaPipeLandmarkerDetector"
        )

    # Domain models use shared GestureEventTracker.
    for model_mod in ("gestures.hand.hand_model", "gestures.face.face_model", "gestures.pose.pose_model"):
        assert "GestureEventTracker" in _imported_names_from(modules[model_mod].tree, "gestures.core.events")

    # Runtime delegation checks: packs -> hand_gesture canonical predicates, and wrapper functional equivalence.
    from gestures.face.face_landmarks import FaceLandmarks, extract_landmarks as face_extract_landmarks
    from gestures.face.face_utils import calculate_bbox as face_calculate_bbox
    from gestures.hand import hand_gesture
    from gestures.hand.hand_landmarks import HandLandmarks, extract_landmarks as hand_extract_landmarks
    from gestures.hand.hand_utils import calculate_bbox as hand_calculate_bbox
    from gestures.packs.hand import numbers, static
    from gestures.packs.hand.alphabets import asl
    from gestures.packs.hand.mudras import basic as mudras_basic
    from gestures.pose.pose_landmarks import PoseLandmarks, extract_landmarks as pose_extract_landmarks
    from gestures.pose.pose_utils import calculate_bbox as pose_calculate_bbox

    assert issubclass(HandLandmarks, BaseLandmarks)
    assert issubclass(FaceLandmarks, BaseLandmarks)
    assert issubclass(PoseLandmarks, BaseLandmarks)

    static_expected = {
        "THUMBS_UP": hand_gesture.is_thumbs_up,
        "THUMBS_DOWN": hand_gesture.is_thumbs_down,
        "OPEN_HAND": hand_gesture.is_open_hand,
        "CLOSED_FIST": hand_gesture.is_closed_fist,
        "PEACE_SIGN": hand_gesture.is_peace_sign,
        "POINTING": hand_gesture.is_pointing,
        "LOVE_YOU": hand_gesture.is_love_you,
        "ROCK_ON": hand_gesture.is_rock_on,
        "CALL_ME": hand_gesture.is_call_me,
        "OK_SIGN": hand_gesture.is_ok_sign,
        "PINCH": hand_gesture.is_pinch,
        "MIDDLE_FINGER": hand_gesture.is_middle_finger,
        "THREE": hand_gesture.is_three,
        "FOUR": hand_gesture.is_four,
        "POINTING_UP": hand_gesture.is_pointing_up,
        "POINTING_DOWN": hand_gesture.is_pointing_down,
        "POINTING_LEFT": hand_gesture.is_pointing_left,
        "POINTING_RIGHT": hand_gesture.is_pointing_right,
    }
    assert len(static.pack) == 18
    for attr_name, canonical_fn in static_expected.items():
        assert getattr(static, attr_name).detect is canonical_fn

    numbers_expected = {
        "ZERO": hand_gesture.is_closed_fist,
        "ONE": hand_gesture.is_pointing,
        "TWO": hand_gesture.is_peace_sign,
        "THREE": hand_gesture.is_three,
        "FOUR": hand_gesture.is_four,
        "FIVE": hand_gesture.is_open_hand,
        "SIX": hand_gesture.is_call_me,
        "NINE": hand_gesture.is_pinch,
    }
    for attr_name, canonical_fn in numbers_expected.items():
        assert getattr(numbers, attr_name).detect is canonical_fn

    asl_expected = {
        "B": hand_gesture.is_four,
        "F": hand_gesture.is_ok_sign,
        "W": hand_gesture.is_three,
        "Y": hand_gesture.is_call_me,
    }
    for attr_name, canonical_fn in asl_expected.items():
        assert getattr(asl, attr_name).detect is canonical_fn

    mudras_expected = {
        "MUSHTI": hand_gesture.is_closed_fist,
        "SIKHARA": hand_gesture.is_thumbs_up,
        "KAPITTHA": hand_gesture.is_pinch,
        "SIMHAMUKHA": hand_gesture.is_love_you,
    }
    for attr_name, canonical_fn in mudras_expected.items():
        assert getattr(mudras_basic, attr_name).detect is canonical_fn

    sample = [Landmark(0.1, 0.2, 0.3), Landmark(0.8, 0.6, -0.1), Landmark(0.4, 0.9, 0.0)]
    expected_bbox = core_calculate_bbox(sample)
    expected_tuples = core_extract_landmarks(sample)
    assert hand_calculate_bbox(sample) == expected_bbox
    assert face_calculate_bbox(sample) == expected_bbox
    assert pose_calculate_bbox(sample) == expected_bbox
    assert hand_extract_landmarks(sample) == expected_tuples
    assert face_extract_landmarks(sample) == expected_tuples
    assert pose_extract_landmarks(sample) == expected_tuples

