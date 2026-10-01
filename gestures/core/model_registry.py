"""Factory registry for built-in and user-defined vision models."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


ModelFactory = Callable[..., Any]


class ModelRegistry:
    """Map stable model names to factories without sharing loaded instances.

    A registry stores constructors, not model objects. Each ``create`` call
    therefore receives an independent detector and its own model resources.
    """

    def __init__(self) -> None:
        self._factories: dict[str, ModelFactory] = {}

    @staticmethod
    def _normalize(name: str) -> str:
        normalized = name.strip().lower()
        if not normalized:
            raise ValueError("Model names cannot be empty.")
        return normalized

    def register(self, name: str, factory: ModelFactory, *, overwrite: bool = False) -> None:
        """Register a model constructor under ``name``."""
        if not callable(factory):
            raise TypeError("A model factory must be callable.")
        key = self._normalize(name)
        if key in self._factories and not overwrite:
            raise ValueError(f"A model named '{key}' is already registered.")
        self._factories[key] = factory

    def unregister(self, name: str) -> None:
        """Remove a previously registered factory."""
        del self._factories[self._normalize(name)]

    def create(self, name: str, /, *args: Any, **kwargs: Any) -> Any:
        """Create a fresh model instance from a registered factory."""
        key = self._normalize(name)
        try:
            factory = self._factories[key]
        except KeyError as error:
            available = ", ".join(self.available) or "none"
            raise KeyError(f"Unknown model '{name}'. Registered models: {available}.") from error
        return factory(*args, **kwargs)

    def get_factory(self, name: str) -> ModelFactory:
        """Return the factory for advanced integrations."""
        return self._factories[self._normalize(name)]

    @property
    def available(self) -> tuple[str, ...]:
        """Registered model names in deterministic order."""
        return tuple(sorted(self._factories))

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name.strip().lower() in self._factories
