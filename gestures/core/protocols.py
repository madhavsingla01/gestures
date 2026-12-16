"""Runtime-checkable structural protocols for core library components."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol, TYPE_CHECKING, runtime_checkable

if TYPE_CHECKING:
    import numpy as np
    from gestures.core.events import GestureEvent, GestureState
    from gestures.core.result import VisionResult


@runtime_checkable
class DetectorProtocol(Protocol):
    """Backend detection adapter contract with deterministic resource cleanup."""

    def detect(self, image: Any, mp_image: Any = None) -> Any:
        """Run detection on an image or pre-converted backend image."""
        ...

    def close(self) -> None:
        """Release underlying detector resources."""
        ...

    def __enter__(self) -> DetectorProtocol:
        ...

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        ...


@runtime_checkable
class TrackerProtocol(Protocol):
    """Object tracker contract for assigning persistent IDs across frames."""

    objects: dict[int, tuple[float, float, float]]

    def update(self, current_centroids: Sequence[tuple[float, float, float]]) -> list[int]:
        """Match ``current_centroids`` to tracked IDs and return assigned IDs."""
        ...

    def reset(self) -> None:
        """Clear all tracked objects and reset internal ID state."""
        ...


@runtime_checkable
class RendererProtocol(Protocol):
    """Contract for rendering vision results onto an image array."""

    def draw(
        self,
        image: np.ndarray,
        result: VisionResult,
        style: Any = None,
        copy: bool = True,
    ) -> np.ndarray:
        """Render ``result`` onto ``image`` and return the annotated array."""
        ...


ResultRenderer = RendererProtocol


@runtime_checkable
class EventBusProtocol(Protocol):
    """Event subscription and dispatch contract for gesture lifecycle events."""

    def on(
        self,
        gesture_name: str,
        state: GestureState,
        callback: Callable[[GestureEvent], None],
    ) -> None:
        """Register a listener for a specific gesture name and state."""
        ...

    def on_any(
        self,
        state: GestureState,
        callback: Callable[[GestureEvent], None],
    ) -> None:
        """Register a listener for a state transition across any gesture."""
        ...

    def emit(self, event: GestureEvent) -> None:
        """Dispatch ``event`` to matching subscribers."""
        ...

    def fire(self, event: GestureEvent) -> None:
        """Alias for :meth:`emit`."""
        ...


@runtime_checkable
class TemporalClassifierProtocol(Protocol):
    """Contract for sequence-based temporal gesture classifiers."""

    min_frames: int

    def classify_sequence(self, sequence: Sequence[Any]) -> Any:
        """Classify an oldest-to-newest sequence of feature frames."""
        ...


@runtime_checkable
class FeatureExtractorProtocol(Protocol):
    """Contract for transforming landmark sets into feature representations."""

    def extract(self, landmarks: Any, timestamp: float | None = None) -> Any:
        """Extract features from a single frame's landmarks."""
        ...


@runtime_checkable
class GestureClassifierProtocol(Protocol):
    """Contract for single-frame feature classifiers."""

    def classify(self, features: Any) -> Any:
        """Classify extracted ``features`` into a gesture label/result."""
        ...


@runtime_checkable
class EnhancerProtocol(Protocol):
    """Contract for image enhancement preprocessors."""

    def process(self, image: np.ndarray) -> np.ndarray:
        """Enhance ``image`` and return the processed array."""
        ...


@runtime_checkable
class TemporalTrackerProtocol(Protocol):
    """Extended tracker contract supporting timestamped track lifecycles."""

    objects: dict[int, tuple[float, float, float]]

    def update(self, current_centroids: Sequence[tuple[float, float, float]]) -> list[int]:
        """Match ``current_centroids`` to tracked IDs and return assigned IDs."""
        ...

    def update_tracks(self, detections: Any, *, timestamp: float | None = None) -> list[Any]:
        """Update rich tracked objects with optional timestamps."""
        ...

    def reset(self) -> None:
        """Clear all tracked objects and reset internal ID state."""
        ...


@runtime_checkable
class InputSourceProtocol(Protocol):
    """Contract for pull-based frame input sources with lifecycle cleanup."""

    def start(self) -> Any:
        """Open and initialize the input source."""
        ...

    def read_frame(self) -> Any:
        """Read the next frame or return ``None`` when exhausted."""
        ...

    def stop(self) -> None:
        """Stop reading and release active capture handles."""
        ...

    def close(self) -> None:
        """Idempotently release all input resources."""
        ...


@runtime_checkable
class GesturePackProtocol(Protocol):
    """Contract for composable gesture definition collections."""

    name: str

    @property
    def gesture_names(self) -> list[str]:
        """Return ordered machine-readable gesture identifiers."""
        ...

    def get(self, name: str) -> Any:
        """Look up a gesture definition by name."""
        ...

    def __iter__(self) -> Any:
        ...

    def __len__(self) -> int:
        ...


@runtime_checkable
class FusionStrategyProtocol(Protocol):
    """Contract for fusing multi-modality observations into composite results."""

    def fuse(
        self,
        observations: Sequence[Any],
        *,
        reference_timestamp: float | None = None,
    ) -> Any:
        """Align and fuse timestamped modality observations."""
        ...


@runtime_checkable
class OrchestratedEventBusProtocol(Protocol):
    """Contract for bounded/async orchestrated event buses."""

    def subscribe(self, callback: Callable[[Any], None], *, asynchronous: bool = False) -> None:
        """Subscribe a listener to published events."""
        ...

    def publish(self, event: Any) -> None:
        """Publish an event to subscribers."""
        ...

    def close(self) -> None:
        """Flush and release bus resources."""
        ...


@runtime_checkable
class EventSinkProtocol(Protocol):
    """Contract for external event output sinks (webhooks, MQTT, ROS, logs)."""

    def emit(self, event: Any) -> Any:
        """Deliver a single gesture event to the sink."""
        ...


@runtime_checkable
class VectorRendererProtocol(Protocol):
    """Contract for non-raster vector/structured renderers (SVG, JSON, canvas)."""

    def render(
        self,
        result: Any,
        *,
        width: int = 0,
        height: int = 0,
        style: Any = None,
    ) -> Any:
        """Render ``result`` into a vector or structured representation."""
        ...


__all__ = [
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
