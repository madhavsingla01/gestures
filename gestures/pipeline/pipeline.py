from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Union

if TYPE_CHECKING:
    import numpy as np
    from gestures.core.base_model import BaseVisionModel
    from gestures.core.result import VisionResult


from gestures.core.logger import get_logger
from gestures.core.frame import Frame
from gestures.core.frame_buffer import FrameBuffer
from gestures.core.processors import apply_processors, Processor

logger = get_logger(__name__)


class VisionPipeline:
    """Orchestrates multiple vision models over a single frame.

    Each model independently detects, processes, and draws its
    annotations. The pipeline chains them sequentially so that
    multiple model outputs can be overlaid on the same image.
    
    Automatically maintains a FrameBuffer for temporal gesture support.
    Supports global preprocessing (lighting correction, noise reduction).
    """

    def __init__(
        self,
        models: dict[str, BaseVisionModel] | None = None,
        buffer_size: int = 60,
        preprocessors: Sequence[Processor[Any, Any] | Callable[[Any], Any]] | None = None,
        enhance_image: bool = False,
        lighting: bool = False,
        denoise: bool = False,
    ) -> None:
        """
        Args:
            models: A dictionary of initialized VisionModel objects.
                    Example: ``{"hand": hand_model, "face": face_model}``
            buffer_size: Max frames to keep in the buffer (default 60 = ~2s at 30fps).
            preprocessors: Optional sequence of frame-level preprocessors.
            enhance_image: Shortcut to enable both lighting and noise preprocessing pipeline-wide.
            lighting: Whether to apply CLAHE/lighting enhancement pipeline-wide.
            denoise: Whether to apply edge-preserving noise reduction pipeline-wide.
        """
        self.models: dict[str, BaseVisionModel] = models if models else {}
        self.buffer = FrameBuffer(max_size=buffer_size)
        self._frame_count = 0

        active_preprocessors = list(preprocessors or ())
        if enhance_image or lighting or denoise:
            from gestures.preprocessing.enhancer import ImageEnhancer

            active_preprocessors.insert(
                0,
                ImageEnhancer(
                    denoise=denoise or enhance_image,
                    lighting=lighting or enhance_image,
                ),
            )
        self.preprocessors = tuple(active_preprocessors)
        logger.info(f"VisionPipeline initialized with models: {list(self.models.keys())}")

    def _to_frame(self, image_or_frame: Union[np.ndarray, Frame]) -> Frame:
        """Convert raw numpy array to Frame if needed (backwards compatible)."""
        if isinstance(image_or_frame, Frame):
            return image_or_frame
        return Frame.from_image(image_or_frame, source="pipeline", frame_id=self._frame_count)

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        """Apply pipeline-level preprocessors if configured."""
        if not self.preprocessors:
            return image
        return apply_processors(image, self.preprocessors)

    def process(self, image_or_frame: Union[np.ndarray, Frame]) -> dict[str, VisionResult]:
        """Returns the raw VisionResult objects for data processing.
        
        Accepts either a raw numpy array (backwards compatible) or a Frame object.
        """
        frame = self._to_frame(image_or_frame)
        self._frame_count += 1
        self.buffer.push(frame)
        
        input_image = self._prepare_image(frame.image)
        mp_img = None
        # Precompute MediaPipe Image once when running multiple models to avoid redundant BGR->RGB conversions
        if len(self.models) > 1 and isinstance(input_image, np.ndarray):
            try:
                import cv2
                import mediapipe as mp
                rgb = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            except Exception:
                mp_img = None

        results: dict[str, VisionResult] = {}
        for name, model in self.models.items():
            if mp_img is not None:
                try:
                    results[name] = model.process(input_image, mp_image=mp_img)
                except TypeError:
                    results[name] = model.process(input_image)
            else:
                results[name] = model.process(input_image)
        return results

    def process_frame(self, image_or_frame: Union[np.ndarray, Frame]) -> np.ndarray:
        """
        Passes the frame through all models in the pipeline.
        Inference is performed cleanly across all models on the pristine input,
        and annotations are drawn sequentially without contaminating detector inputs.
        Designed to be passed directly to Camera.run().
        """
        frame = self._to_frame(image_or_frame)
        results = self.process(frame)
        output = self._prepare_image(frame.image).copy()
        return self.draw(output, results, copy=False)

    def draw(self, frame: np.ndarray, results: dict[str, VisionResult], copy: bool = False) -> np.ndarray:
        """Draws the results from all models onto the frame.
        
        Args:
            frame: Target canvas for drawings.
            results: Dictionary of VisionResult by model name.
            copy: If True, operates on a copy; if False, draws in-place for performance.
        """
        canvas = frame.copy() if copy else frame
        for name, model in self.models.items():
            if name in results:
                try:
                    canvas = model.draw(canvas, results[name], copy=False)
                except TypeError:
                    canvas = model.draw(canvas, results[name])
        return canvas


