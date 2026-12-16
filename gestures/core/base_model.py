"""Abstract base class for all vision models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
import inspect
from pathlib import Path
from typing import Any, TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from gestures.core.backend import BackendProtocol
from gestures.core.capabilities import ModelCapabilities
from gestures.core.enums import BackendType
from gestures.core.frame import Frame
from gestures.core.processors import (
    EnhancerFactory,
    Processor,
    apply_processors,
    get_enhancer_factory,
)
from gestures.core.result import VisionResult

if TYPE_CHECKING:
    from gestures.core.config import VisionConfig


@runtime_checkable
class ModelRegistryProtocol(Protocol):
    """Structural protocol for model registries consumed by :meth:`BaseVisionModel.load`."""

    def create(self, name: str, /, *args: Any, **kwargs: Any) -> Any: ...


class BaseVisionModel(ABC):
    """Abstract base class for all vision models in the library.

    Subclasses must implement ``load_model`` and ``detect``.  Optional
    capability methods (``get_bbox``, ``get_gesture``, ``draw``) are
    called automatically by ``process`` when present.
    """

    task_name = "vision"
    backend_name = "custom"
    supports_landmarks = False
    supports_tracking = False
    supports_gestures = False
    supports_temporal = False
    supports_multi_object = False
    supports_annotation = False
    _default_registry: ModelRegistryProtocol | None = None
    _backend_model_factory: Callable[..., BaseVisionModel] | None = None
    preprocessors: Sequence[Any] = ()
    postprocessors: Sequence[Any] = ()
    config: Any = None
    detector: Any = None
    model: Any = None
    tracker: Any = None
    _closed: bool = False

    def __init__(
        self,
        model_path: str | Path | None,
        config: VisionConfig,
        preprocessors: Sequence[Processor[Any, Any] | Callable[[Any], Any]] | None = None,
        postprocessors: Sequence[Processor[Any, Any] | Callable[[Any], Any]] | None = None,
        *,
        enhancer_factory: EnhancerFactory | None = None,
        **kwargs: Any,
    ) -> None:
        self.model_path: Path | None = Path(model_path) if model_path else None
        self.config = config

        configured_preprocessors = list(preprocessors or ())
        enhance_lighting = getattr(config, "lighting_correction", False) or getattr(config, "enhance_image", False)
        enhance_noise = getattr(config, "noise_reduction", False) or getattr(config, "enhance_image", False)
        if enhance_lighting or enhance_noise:
            factory = enhancer_factory if enhancer_factory is not None else get_enhancer_factory()
            if factory is None:
                raise RuntimeError(
                    "No default enhancer factory is registered. Import 'gestures.preprocessing', "
                    "pass 'enhancer_factory=...', or call register_enhancer_factory(...)."
                )
            enhancer = factory(
                denoise=enhance_noise,
                lighting=enhance_lighting,
                denoise_method=getattr(config, "denoise_method", "bilateral"),
                clip_limit=getattr(config, "clahe_clip_limit", 2.0),
                auto_gamma=getattr(config, "auto_gamma", False),
            )
            configured_preprocessors.insert(0, enhancer)

        self.preprocessors = tuple(configured_preprocessors)
        self.postprocessors = tuple(postprocessors or ())
        self.kwargs = kwargs
        self.model = None
        self._closed = False
        self.load_model()

    @classmethod
    def register_registry(cls, registry: ModelRegistryProtocol | None) -> None:
        """Register (or clear with ``None``) the default registry used by ``Model.load``."""
        cls._default_registry = registry

    @classmethod
    def get_registry(cls) -> ModelRegistryProtocol | None:
        """Return the registered default model registry, if any."""
        return cls._default_registry

    @classmethod
    def register_backend_model_factory(
        cls,
        factory: Callable[..., BaseVisionModel] | None,
    ) -> None:
        """Register (or clear with ``None``) the model adapter factory for backend instances."""
        cls._backend_model_factory = factory

    @classmethod
    def get_backend_model_factory(cls) -> Callable[..., BaseVisionModel] | None:
        """Return the registered model adapter factory for backend instances, if any."""
        return cls._backend_model_factory

    @classmethod
    def load(
        cls,
        task: str,
        *,
        model_path: str | Path | None = None,
        config: VisionConfig | None = None,
        registry: ModelRegistryProtocol | None = None,
        backend: str | BackendType | BackendProtocol | None = None,
        **kwargs: Any,
    ) -> BaseVisionModel:
        """Create a registered vision task model or backend-adapted model."""
        from gestures.core.config import VisionConfig as DefaultVisionConfig

        resolved_config = config or DefaultVisionConfig()
        effective_backend = (
            backend if backend is not None else getattr(resolved_config, "backend", None)
        )

        if isinstance(effective_backend, BackendProtocol):
            factory = cls._backend_model_factory
            if factory is None:
                raise RuntimeError(
                    "No backend model factory is registered. Import 'gestures.core.custom_model' "
                    "or call BaseVisionModel.register_backend_model_factory(...)."
                )
            model = factory(
                model_path=model_path,
                config=resolved_config,
                task=task,
                backend=effective_backend,
                **kwargs,
            )
        else:
            active_registry = registry if registry is not None else cls._default_registry
            if active_registry is None:
                raise RuntimeError(
                    "No model registry is registered. Pass 'registry=...', "
                    "import 'gestures.registry', or call BaseVisionModel.register_registry(...)."
                )

            if effective_backend is None:
                model = active_registry.create(
                    task,
                    config=resolved_config,
                    model_path=model_path,
                    **kwargs,
                )
            else:
                model = active_registry.create(
                    task,
                    config=resolved_config,
                    model_path=model_path,
                    backend=effective_backend,
                    **kwargs,
                )

        if not isinstance(model, cls):
            raise TypeError(
                f"Factory registered for '{task}' must return a {cls.__name__} instance."
            )
        return model

    @property
    def task(self) -> str:
        """Semantic task name of this model."""
        return self.task_name

    @property
    def backend(self) -> str:
        """Inference backend identifier."""
        return self.backend_name

    @property
    def raw(self) -> Any:
        """Underlying backend object for advanced integrations."""
        detector = getattr(self, "detector", None)
        if detector is None:
            return getattr(self, "model", None)
        if hasattr(detector, "raw"):
            return detector.raw
        return getattr(detector, "detector", detector)

    @property
    def capabilities(self) -> ModelCapabilities:
        """Describe supported features; config controls whether they are enabled."""
        return ModelCapabilities(
            task=self.task,
            landmarks=self.supports_landmarks,
            tracking=self.supports_tracking,
            gestures=self.supports_gestures,
            temporal=self.supports_temporal,
            multi_object=self.supports_multi_object,
            annotation=self.supports_annotation,
        )

    @abstractmethod
    def load_model(self) -> None:
        pass

    @abstractmethod
    def detect(self, image: np.ndarray) -> VisionResult:
        pass

    def preprocess(self, image: np.ndarray) -> Any:
        """Prepare an image for inference.

        Subclasses can override this hook; users can also supply a sequence of
        composable preprocessors when constructing a model.
        """
        preprocessors = getattr(self, "preprocessors", ()) or ()
        return apply_processors(image, preprocessors)

    def _infer_backend(self, prepared: Any, **kwargs: Any) -> VisionResult:
        """Run backend inference while preserving existing ``detect`` APIs."""
        if not kwargs:
            return self.detect(prepared)
        try:
            sig = inspect.signature(self.detect)
        except (ValueError, TypeError):
            return self.detect(prepared)

        params = sig.parameters
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return self.detect(prepared, **kwargs)

        accepted_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key in params
            and params[key].kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }
        if accepted_kwargs:
            return self.detect(prepared, **accepted_kwargs)
        return self.detect(prepared)

    def postprocess(self, raw_result: VisionResult) -> VisionResult:
        """Normalize or enrich inference output before capabilities run."""
        postprocessors = getattr(self, "postprocessors", ()) or ()
        result = apply_processors(raw_result, postprocessors)
        if not isinstance(result, VisionResult):
            raise TypeError("Postprocessors must return a VisionResult.")
        return result

    @property
    def is_closed(self) -> bool:
        """Whether this model has been closed."""
        return bool(getattr(self, "_closed", False))

    def infer_without_draw(self, image: Any, **kwargs: Any) -> tuple[VisionResult, np.ndarray]:
        """Run preprocessing, inference, and enabled capabilities without calling ``draw()``."""
        if getattr(self, "_closed", False):
            raise RuntimeError("Cannot infer with a closed vision model.")
        image_array = image.image if isinstance(image, Frame) else image
        prepared = self.preprocess(image_array)
        result = self.postprocess(self._infer_backend(prepared, **kwargs))
        if result.task is None:
            result.task = self.task

        config = getattr(self, "config", None)

        bbox_calculator = getattr(self, "get_bbox", None)
        if getattr(config, "bbox", False) and callable(bbox_calculator):
            bbox = bbox_calculator(result)
            if bbox is not None and not isinstance(bbox, list):
                raise TypeError("A model's get_bbox method must return a list or None.")
            result.bbox = bbox

        gesture_classifier = getattr(self, "get_gesture", None)
        if getattr(config, "gesture", False) and callable(gesture_classifier):
            gestures = gesture_classifier(result)
            if gestures is not None and not isinstance(gestures, list):
                raise TypeError("A model's get_gesture method must return a list or None.")
            result.gesture = gestures

        draw_target = (
            prepared
            if config is not None
            and getattr(config, "draw_on_enhanced", False)
            and isinstance(prepared, np.ndarray)
            else image_array
        )
        return result, draw_target

    def process(self, image: Any, **kwargs: Any) -> VisionResult:
        """Run detection, compute optional features, and draw annotations.

        ``detect()`` is expected to always populate ``result.landmarks``
        with normalized data so that downstream methods (bbox, gesture)
        can operate on it.  Config flags control which downstream features
        are computed and which visual elements are drawn.
        """
        result, draw_target = self.infer_without_draw(image, **kwargs)

        # Each visual feature (landmark, bbox, annotations) controls itself independently inside draw().
        draw = getattr(self, "draw", None)
        if callable(draw):
            result.image = draw(draw_target, result)

        return result

    def infer(self, frame: Frame | np.ndarray, **kwargs: Any) -> VisionResult:
        """Run the full configured inference pipeline for one frame."""
        return self.process(frame, **kwargs)

    def annotate(self, image: np.ndarray, result: VisionResult) -> np.ndarray:
        """Render a result using this model's drawing implementation."""
        if getattr(self, "_closed", False):
            raise RuntimeError("Cannot annotate with a closed vision model.")
        draw = getattr(self, "draw", None)
        if not callable(draw):
            return image
        annotated = draw(image, result)
        if not isinstance(annotated, np.ndarray):
            raise TypeError("A model's draw method must return a NumPy image.")
        return annotated

    def close(self) -> None:
        """Release backend resources and runtime state deterministically."""
        if getattr(self, "_closed", False):
            return
        self._closed = True

        detector = getattr(self, "detector", None)
        backend_object = getattr(self, "model", None) if detector is None else self.raw

        self.detector = None
        self.model = None

        try:
            if detector is not None and detector is not self:
                detector_close = getattr(detector, "close", None)
                if callable(detector_close):
                    detector_close()
                else:
                    inner = getattr(detector, "detector", None)
                    inner_close = getattr(inner, "close", None)
                    if inner is not None and inner is not self and callable(inner_close):
                        inner_close()
            elif backend_object is not None and backend_object is not self:
                backend_close = getattr(backend_object, "close", None)
                if callable(backend_close):
                    backend_close()
        finally:
            self._cleanup_runtime_state()

    def _cleanup_runtime_state(self) -> None:
        """Clear mutable runtime state without failing on partial test shells."""
        tracker = getattr(self, "tracker", None)
        tracker_reset = getattr(tracker, "reset", None)
        if callable(tracker_reset):
            tracker_reset()

        temporal_engine = getattr(self, "temporal_engine", None)
        if temporal_engine is not None:
            cleanup = getattr(temporal_engine, "cleanup", None)
            if callable(cleanup):
                cleanup(set())
            else:
                buffers = getattr(temporal_engine, "buffers", None)
                clear_buffers = getattr(buffers, "clear", None)
                if callable(clear_buffers):
                    clear_buffers()

        for attr in (
            "feature_extractors",
            "_active_gestures",
            "_active_expressions",
            "_active_actions",
            "_generated_gestures",
        ):
            container = getattr(self, attr, None)
            clear_fn = getattr(container, "clear", None)
            if callable(clear_fn):
                clear_fn()

        self._on_close()

    def _on_close(self) -> None:
        """Optional subclass hook invoked during :meth:`close` cleanup."""
        return None

    def __enter__(self) -> BaseVisionModel:
        if getattr(self, "_closed", False):
            raise RuntimeError("Cannot enter a closed vision model.")
        return self

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None:
        _ = (_exc_type, _exc_value, _traceback)
        self.close()

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Convenience wrapper for the Camera module. 
        Processes the frame and returns the drawn image (if available) or the raw frame.
        """
        result = self.process(frame)
        annotated = getattr(result, "image", None)
        if annotated is not None:
            if not isinstance(annotated, np.ndarray):
                raise TypeError("A model's draw method must return a NumPy image.")
            return annotated
        return frame


Model = BaseVisionModel

__all__ = ["BaseVisionModel", "Model", "ModelRegistryProtocol"]
