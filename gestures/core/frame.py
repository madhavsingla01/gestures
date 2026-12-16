"""Standardized frame object for source-agnostic pipeline processing."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any
import numpy as np

from gestures.core.processors import EnhancerFactory, get_enhancer_factory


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

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the underlying image array."""
        return self.image.shape if self.image is not None else (0, 0, 0)

    @property
    def dtype(self) -> Any:
        """Data type of the underlying image array."""
        return self.image.dtype if self.image is not None else None

    def copy(self) -> Frame:
        """Return a copy of this frame, copying the underlying image array."""
        return Frame(
            image=self.image.copy() if self.image is not None else None,
            frame_id=self.frame_id,
            timestamp=self.timestamp,
            width=self.width,
            height=self.height,
            fps=self.fps,
            source=self.source,
        )

    def to_image(self) -> np.ndarray:
        """Return the underlying OpenCV BGR image array."""
        return self.image

    def __array__(self, dtype=None) -> np.ndarray:
        """Support numpy array conversion protocol (e.g. np.asarray(frame))."""
        return np.asarray(self.image, dtype=dtype)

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
        *,
        enhancer_factory: EnhancerFactory | None = None,
        **kwargs: Any,
    ) -> Frame:
        """Return a new Frame with lighting correction and noise reduction applied."""
        factory = enhancer_factory if enhancer_factory is not None else get_enhancer_factory()
        if factory is None:
            raise RuntimeError(
                "No default enhancer factory is registered. Import 'gestures.preprocessing', "
                "pass 'enhancer_factory=...', or call register_enhancer_factory(...)."
            )

        enhancer = factory(lighting=lighting, denoise=denoise, **kwargs)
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


__all__ = ["Frame"]
