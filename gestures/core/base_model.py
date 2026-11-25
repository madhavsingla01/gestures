"""Abstract base class for all vision models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Any, TYPE_CHECKING

import numpy as np

from gestures.core.capabilities import ModelCapabilities
from gestures.core.frame import Frame
from gestures.core.processors import Processor, apply_processors
from gestures.core.result import VisionResult

if TYPE_CHECKING:
    from gestures.core.config import VisionConfig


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

    def __init__(
        self,
        model_path: str | Path | None,
        config: VisionConfig,
        preprocessors: Sequence[Processor[Any, Any] | Callable[[Any], Any]] | None = None,
        postprocessors: Sequence[Processor[Any, Any] | Callable[[Any], Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        self.model_path: Path | None = Path(model_path) if model_path else None
        self.config = config

        configured_preprocessors = list(preprocessors or ())
        enhance_lighting = getattr(config, "lighting_correction", False) or getattr(config, "enhance_image", False)
        enhance_noise = getattr(config, "noise_reduction", False) or getattr(config, "enhance_image", False)
        if enhance_lighting or enhance_noise:
            from gestures.preprocessing.enhancer import ImageEnhancer
            enhancer = ImageEnhancer(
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
    def load(
        cls,
        task: str,
        *,
        model_path: str | Path | None = None,
        config: VisionConfig | None = None,
        **kwargs: Any,
    ) -> BaseVisionModel:
        """Create a registered vision task model.

        Task selection is explicit. This factory supports the task backends
        registered by ``gestures``; it does not infer a task from a filename
        or load arbitrary ONNX or remote models.
        """
        from gestures.core.config import VisionConfig as DefaultVisionConfig
        from gestures.registry import model_registry

        model = model_registry.create(
            task,
            config=config or DefaultVisionConfig(),
            model_path=model_path,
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
            return self.model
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
        return apply_processors(image, self.preprocessors)

    def _infer_backend(self, prepared: Any, **kwargs: Any) -> VisionResult:
        """Run backend inference while preserving existing ``detect`` APIs."""
        try:
            return self.detect(prepared, **kwargs)
        except TypeError:
            return self.detect(prepared)

    def postprocess(self, raw_result: VisionResult) -> VisionResult:
        """Normalize or enrich inference output before capabilities run."""
        result = apply_processors(raw_result, self.postprocessors)
        if not isinstance(result, VisionResult):
            raise TypeError("Postprocessors must return a VisionResult.")
        return result

    def process(self, image: Any, **kwargs: Any) -> VisionResult:
        """Run detection, compute optional features, and draw annotations.

        ``detect()`` is expected to always populate ``result.landmarks``
        with normalized data so that downstream methods (bbox, gesture)
        can operate on it.  Config flags control which downstream features
        are computed and which visual elements are drawn.
        """
        if self._closed:
            raise RuntimeError("Cannot infer with a closed vision model.")
        image_array = image.image if isinstance(image, Frame) else image
        prepared = self.preprocess(image_array)
        result = self.postprocess(self._infer_backend(prepared, **kwargs))
        if result.task is None:
            result.task = self.task

        bbox_calculator = getattr(self, "get_bbox", None)
        if self.config.bbox and callable(bbox_calculator):
            bbox = bbox_calculator(result)
            if bbox is not None and not isinstance(bbox, list):
                raise TypeError("A model's get_bbox method must return a list or None.")
            result.bbox = bbox

        gesture_classifier = getattr(self, "get_gesture", None)
        if self.config.gesture and callable(gesture_classifier):
            gestures = gesture_classifier(result)
            if gestures is not None and not isinstance(gestures, list):
                raise TypeError("A model's get_gesture method must return a list or None.")
            result.gesture = gestures

        # Each visual feature (landmark, bbox, annotations) controls itself independently inside draw().
        draw = getattr(self, "draw", None)
        if callable(draw):
            draw_target = (
                prepared
                if getattr(self.config, 'draw_on_enhanced', False) and isinstance(prepared, np.ndarray)
                else image_array
            )
            result.image = draw(draw_target, result)

        return result

    def infer(self, frame: Frame | np.ndarray, **kwargs: Any) -> VisionResult:
        """Run the full configured inference pipeline for one frame."""
        return self.process(frame, **kwargs)

    def annotate(self, image: np.ndarray, result: VisionResult) -> np.ndarray:
        """Render a result using this model's drawing implementation."""
        draw = getattr(self, "draw", None)
        if not callable(draw):
            return image
        annotated = draw(image, result)
        if not isinstance(annotated, np.ndarray):
            raise TypeError("A model's draw method must return a NumPy image.")
        return annotated

    def close(self) -> None:
        """Release backend resources when the backend exposes ``close``."""
        if self._closed:
            return
        detector = getattr(self, "detector", None)
        backend_object = self.raw
        close = getattr(backend_object, "close", None)
        if not callable(close):
            close = getattr(detector, "close", None)
        if callable(close):
            close()
        self._closed = True

    def __enter__(self) -> BaseVisionModel:
        if self._closed:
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
