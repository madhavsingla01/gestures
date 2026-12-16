"""Composable preprocessing and postprocessing primitives for vision models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Protocol, TypeVar, runtime_checkable

if TYPE_CHECKING:
    from gestures.core.protocols import EnhancerProtocol


InputT = TypeVar("InputT", contravariant=True)
OutputT = TypeVar("OutputT", covariant=True)


@runtime_checkable
class Processor(Protocol[InputT, OutputT]):
    """A reusable transformation with a single ``process`` method."""

    def process(self, value: InputT) -> OutputT:
        """Transform and return ``value``."""


class BasePreprocessor(ABC):
    """Base class for image/frame transformations performed before inference."""

    @abstractmethod
    def process(self, image: Any) -> Any:
        """Return the model-ready representation of an image or frame."""


class BasePostprocessor(ABC):
    """Base class for transformations performed after model inference."""

    @abstractmethod
    def process(self, result: Any) -> Any:
        """Return a normalized or enriched model result."""


class CallablePreprocessor(BasePreprocessor):
    """Adapt a plain callable into a :class:`BasePreprocessor`."""

    def __init__(self, function: Callable[[Any], Any]) -> None:
        self.function = function

    def process(self, image: Any) -> Any:
        return self.function(image)


class CallablePostprocessor(BasePostprocessor):
    """Adapt a plain callable into a :class:`BasePostprocessor`."""

    def __init__(self, function: Callable[[Any], Any]) -> None:
        self.function = function

    def process(self, result: Any) -> Any:
        return self.function(result)


def apply_processors(value: Any, processors: tuple[Processor[Any, Any] | Callable[[Any], Any], ...]) -> Any:
    """Apply processor objects or callables in declaration order."""
    for processor in processors:
        process = getattr(processor, "process", processor)
        if not callable(process):
            raise TypeError("Processors must be callables or expose a callable .process() method.")
        value = process(value)
    return value


EnhancerFactory = Callable[..., "EnhancerProtocol"]
_default_enhancer_factory: EnhancerFactory | None = None


def register_enhancer_factory(factory: EnhancerFactory | None) -> None:
    """Register (or clear with ``None``) the default image enhancer factory."""
    global _default_enhancer_factory
    if factory is not None and not callable(factory):
        raise TypeError("Enhancer factory must be callable or None.")
    _default_enhancer_factory = factory


def get_enhancer_factory() -> EnhancerFactory | None:
    """Return the registered default image enhancer factory, if any."""
    return _default_enhancer_factory


__all__ = [
    "Processor",
    "BasePreprocessor",
    "BasePostprocessor",
    "CallablePreprocessor",
    "CallablePostprocessor",
    "apply_processors",
    "EnhancerFactory",
    "register_enhancer_factory",
    "get_enhancer_factory",
]
