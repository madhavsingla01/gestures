"""Standardized frame object for source-agnostic pipeline processing."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class Frame:
    """Represents one standardized frame regardless of source (Camera, Video, Image).
    
    Every input source (Camera, Video, Image) produces Frame objects,
    giving the pipeline a unified interface with rich metadata.
    
    Attributes:
        image: The raw BGR numpy array (OpenCV format).
        frame_id: Sequential frame number from the source.
        timestamp: Time the frame was captured (seconds since epoch).
        width: Frame width in pixels.
        height: Frame height in pixels.
        fps: Frames per second of the source (0 for static images).
        source: Name of the input source (e.g. "camera", "video", "image").
    """
    
    image: np.ndarray
    frame_id: int = 0
    timestamp: float = field(default_factory=time.time)
    width: int = 0
    height: int = 0
    fps: float = 0.0
    source: str = "unknown"
    
    def __post_init__(self):
        if self.width == 0 or self.height == 0:
            if self.image is not None and len(self.image.shape) >= 2:
                self.height, self.width = self.image.shape[:2]

    @property
    def dt(self) -> float:
        """Time delta since epoch — useful for velocity calculations."""
        return self.timestamp

    @staticmethod
    def from_image(image: np.ndarray, source: str = "unknown", frame_id: int = 0, fps: float = 0.0) -> Frame:
        """Create a Frame from a raw numpy array."""
        return Frame(
            image=image,
            frame_id=frame_id,
            source=source,
            fps=fps,
        )

    def enhanced(
        self,
        lighting: bool = True,
        denoise: bool = True,
        **kwargs: Any,
    ) -> Frame:
        """Return a new Frame with lighting correction and noise reduction applied."""
        from gestures.preprocessing.enhancer import ImageEnhancer

        enhancer = ImageEnhancer(lighting=lighting, denoise=denoise, **kwargs)
        enhanced_image = enhancer.process(self.image)
        return Frame(
            image=enhanced_image,
            frame_id=self.frame_id,
            timestamp=self.timestamp,
            width=self.width,
            height=self.height,
            fps=self.fps,
            source=self.source,
        )
