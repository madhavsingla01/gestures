"""Capability mixin interfaces for vision models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from gestures.core.result import VisionResult


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    """Features a vision task model supports, independent of config settings."""

    task: str
    landmarks: bool
    tracking: bool
    gestures: bool
    temporal: bool
    multi_object: bool
    annotation: bool


class LandmarkCapability:
    """Mixin for models that can extract landmarks."""

    def get_landmarks(self, result: VisionResult) -> Any:
        raise NotImplementedError


class BBoxCapability:
    """Mixin for models that can compute bounding boxes."""

    def get_bbox(self, result: VisionResult) -> Any:
        raise NotImplementedError


class GestureCapability:
    """Mixin for models that can classify gestures."""

    def get_gesture(self, result: VisionResult) -> Any:
        raise NotImplementedError


class DrawingCapability:
    """Mixin for models that can draw annotations."""

    def draw(self, image: np.ndarray, result: VisionResult) -> np.ndarray:
        raise NotImplementedError
