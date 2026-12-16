"""Capability mixin interfaces for vision models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from gestures.core.protocols import (
    DetectorProtocol,
    EnhancerProtocol,
    EventBusProtocol,
    EventSinkProtocol,
    FeatureExtractorProtocol,
    FusionStrategyProtocol,
    GestureClassifierProtocol,
    GesturePackProtocol,
    InputSourceProtocol,
    OrchestratedEventBusProtocol,
    RendererProtocol,
    ResultRenderer,
    TemporalClassifierProtocol,
    TemporalTrackerProtocol,
    TrackerProtocol,
    VectorRendererProtocol,
)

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


class LandmarkCapability(ABC):
    """Mixin for models that can extract landmarks."""

    @abstractmethod
    def get_landmarks(self, result: VisionResult) -> Any:
        raise NotImplementedError


class BBoxCapability(ABC):
    """Mixin for models that can compute bounding boxes."""

    @abstractmethod
    def get_bbox(self, result: VisionResult) -> Any:
        raise NotImplementedError


class GestureCapability(ABC):
    """Mixin for models that can classify gestures."""

    @abstractmethod
    def get_gesture(self, result: VisionResult) -> Any:
        raise NotImplementedError


class ExpressionCapability(ABC):
    """Mixin for models that can classify facial expressions."""

    @abstractmethod
    def get_expression(self, result: VisionResult) -> Any:
        raise NotImplementedError


class ActionCapability(ABC):
    """Mixin for models that can classify body pose actions."""

    @abstractmethod
    def get_action(self, result: VisionResult) -> Any:
        raise NotImplementedError


class DrawingCapability(ABC):
    """Mixin for models that can draw annotations."""

    @abstractmethod
    def draw(self, image: np.ndarray, result: VisionResult) -> np.ndarray:
        raise NotImplementedError


__all__ = [
    "ModelCapabilities",
    "LandmarkCapability",
    "BBoxCapability",
    "GestureCapability",
    "ExpressionCapability",
    "ActionCapability",
    "DrawingCapability",
    "DetectorProtocol",
    "TrackerProtocol",
    "TemporalTrackerProtocol",
    "RendererProtocol",
    "ResultRenderer",
    "VectorRendererProtocol",
    "EventBusProtocol",
    "OrchestratedEventBusProtocol",
    "EventSinkProtocol",
    "TemporalClassifierProtocol",
    "FeatureExtractorProtocol",
    "GestureClassifierProtocol",
    "GesturePackProtocol",
    "FusionStrategyProtocol",
    "InputSourceProtocol",
    "EnhancerProtocol",
]
