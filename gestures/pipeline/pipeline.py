"""Multi-model vision processing pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    import numpy as np
    from gestures.core.base_model import BaseVisionModel
    from gestures.core.result import VisionResult


from gestures.core.logger import get_logger
from gestures.core.frame import Frame
from gestures.core.frame_buffer import FrameBuffer

logger = get_logger(__name__)


class VisionPipeline:
    """Orchestrates multiple vision models over a single frame.

    Each model independently detects, processes, and draws its
    annotations.  The pipeline chains them sequentially so that
    multiple model outputs can be overlaid on the same image.
    
    Automatically maintains a FrameBuffer for temporal gesture support.
    """

    def __init__(self, models: dict[str, BaseVisionModel] | None = None, buffer_size: int = 60) -> None:
        """
        Args:
            models: A dictionary of initialized VisionModel objects.
                    Example: ``{"hand": hand_model, "face": face_model}``
            buffer_size: Max frames to keep in the buffer (default 60 = ~2s at 30fps).
        """
        self.models: dict[str, BaseVisionModel] = models if models else {}
        self.buffer = FrameBuffer(max_size=buffer_size)
        self._frame_count = 0
        logger.info(f"VisionPipeline initialized with models: {list(self.models.keys())}")

    def _to_frame(self, image_or_frame: Union[np.ndarray, Frame]) -> Frame:
        """Convert raw numpy array to Frame if needed (backwards compatible)."""
        if isinstance(image_or_frame, Frame):
            return image_or_frame
        return Frame.from_image(image_or_frame, source="pipeline", frame_id=self._frame_count)

    def process(self, image_or_frame: Union[np.ndarray, Frame]) -> dict[str, VisionResult]:
        """Returns the raw VisionResult objects for data processing.
        
        Accepts either a raw numpy array (backwards compatible) or a Frame object.
        """
        frame = self._to_frame(image_or_frame)
        self._frame_count += 1
        self.buffer.push(frame)
        
        results: dict[str, VisionResult] = {}
        for name, model in self.models.items():
            results[name] = model.process(frame.image)
        return results

    def process_frame(self, image_or_frame: Union[np.ndarray, Frame]) -> np.ndarray:
        """
        Passes the frame sequentially through all models in the pipeline.
        Each model analyzes the frame and draws its annotations on top.
        Designed to be passed directly to Camera.run()
        """
        frame = self._to_frame(image_or_frame)
        self._frame_count += 1
        self.buffer.push(frame)
        
        output = frame.image
        for name, model in self.models.items():
            output = model.process_frame(output)
        return output

    def draw(self, frame: np.ndarray, results: dict[str, VisionResult]) -> np.ndarray:
        """Draws the results from all models onto the frame."""
        for name, model in self.models.items():
            if name in results:
                frame = model.draw(frame, results[name])
        return frame

