"""Abstract base class for all vision models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Any, TYPE_CHECKING

from gestures.core.processors import Processor, apply_processors
from gestures.core.result import VisionResult

if TYPE_CHECKING:
    import numpy as np
    from gestures.core.config import VisionConfig


class BaseVisionModel(ABC):
    """Abstract base class for all vision models in the library.

    Subclasses must implement ``load_model`` and ``detect``.  Optional
    capability methods (``get_bbox``, ``get_gesture``, ``draw``) are
    called automatically by ``process`` when present.
    """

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
        self.load_model()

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

    def infer(self, prepared: Any) -> VisionResult:
        """Run backend inference. The default keeps existing ``detect`` APIs."""
        return self.detect(prepared)

    def postprocess(self, raw_result: VisionResult) -> VisionResult:
        """Normalize or enrich inference output before capabilities run."""
        result = apply_processors(raw_result, self.postprocessors)
        if not isinstance(result, VisionResult):
            raise TypeError("Postprocessors must return a VisionResult.")
        return result

    def process(self, image: np.ndarray) -> VisionResult:
        """Run detection, compute optional features, and draw annotations.

        ``detect()`` is expected to always populate ``result.landmarks``
        with normalized data so that downstream methods (bbox, gesture)
        can operate on it.  Config flags control which downstream features
        are computed and which visual elements are drawn.
        """
        prepared = self.preprocess(image)
        result = self.postprocess(self.infer(prepared))

        if self.config.bbox and hasattr(self, 'get_bbox'):
            result.bbox = self.get_bbox(result)

        if self.config.gesture and hasattr(self, 'get_gesture'):
            result.gesture = self.get_gesture(result)

        # Each visual feature (landmark, bbox, annotations) controls itself independently inside draw().
        if hasattr(self, 'draw'):
            draw_target = (
                prepared
                if getattr(self.config, 'draw_on_enhanced', False) and isinstance(prepared, np.ndarray)
                else image
            )
            result.image = self.draw(draw_target, result)

        return result

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Convenience wrapper for the Camera module. 
        Processes the frame and returns the drawn image (if available) or the raw frame.
        """
        result = self.process(frame)
        if getattr(result, 'image', None) is not None:
            return result.image
        return frame
