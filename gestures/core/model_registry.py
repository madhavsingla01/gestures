"""Factory and descriptor registry for built-in, custom, and extensible vision models."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from gestures.core.backend import (
    CUSTOM_BACKEND,
    BackendFactory,
    BackendProtocol,
    BackendRegistry,
    ModelSpec,
    create_default_backend_registry,
    normalize_backend_name,
)
from gestures.core.base_model import BaseVisionModel
from gestures.core.capabilities import ModelCapabilities
from gestures.core.custom_model import CustomModel
from gestures.core.enums import BackendType
from gestures.core.exceptions import BackendError, UnsupportedBackendError
from gestures.core.result import VisionResult

ModelFactory = Callable[..., Any]

_MODEL_WRAPPER_KWARGS: frozenset[str] = frozenset(
    {
        "model_path",
        "config",
        "preprocessors",
        "postprocessors",
        "capabilities",
        "get_bbox_fn",
        "get_gesture_fn",
        "draw_fn",
        "renderer",
        "enhancer_factory",
    }
)


class ModelRegistry:
    """Map stable model names and backends to factories without sharing instances.

    A registry stores constructors and descriptors, not loaded model instances.
    Each :meth:`create` call therefore receives independent resources.
    """

    def __init__(self, *, backend_registry: BackendRegistry | None = None) -> None:
        self._factories: dict[str, ModelFactory] = {}
        self._specs: dict[str, dict[str, ModelSpec]] = {}
        self._default_backend: dict[str, str] = {}
        self._implicit_overwrites: set[tuple[str, str]] = set()
        self._backend_registry: BackendRegistry = (
            backend_registry
            if backend_registry is not None
            else create_default_backend_registry()
        )

    @staticmethod
    def _normalize(name: str) -> str:
        normalized = name.strip().lower()
        if not normalized:
            raise ValueError("Model names cannot be empty.")
        return normalized

    def _resolve_backend_key(self, backend: str | BackendType) -> str:
        if backend in self._backend_registry:
            return self._backend_registry.resolve_name(backend)
        return normalize_backend_name(backend)

    @property
    def backends(self) -> BackendRegistry:
        """Composed backend adapter registry."""
        return self._backend_registry

    @property
    def available_backends(self) -> tuple[str, ...]:
        """All registered canonical backend names."""
        return self._backend_registry.available

    def register_backend(
        self,
        name: str | BackendType,
        factory: BackendFactory,
        **kwargs: Any,
    ) -> None:
        """Register a backend adapter or factory on this registry's backend registry."""
        self._backend_registry.register(name, factory, **kwargs)

    def unregister_backend(self, name: str | BackendType) -> None:
        """Remove a registered backend adapter from this registry's backend registry."""
        self._backend_registry.unregister(name)

    def register(
        self,
        name: str,
        factory: ModelFactory,
        *,
        overwrite: bool = False,
        backend: str | BackendType | None = None,
        spec: ModelSpec | None = None,
        task: str | None = None,
        capabilities: ModelCapabilities | None = None,
        default: bool | None = None,
        description: str = "",
        version: str = "",
        tags: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Register a model constructor under ``name`` (and optional ``backend``)."""
        if not callable(factory):
            raise TypeError("A model factory must be callable.")
        key = self._normalize(name)
        explicit_backend = backend is not None or spec is not None

        if spec is not None:
            backend_key = self._resolve_backend_key(spec.backend)
        elif backend is not None:
            backend_key = self._resolve_backend_key(backend)
        else:
            inferred = getattr(factory, "backend_name", None)
            if isinstance(inferred, str) and inferred.strip():
                backend_key = self._resolve_backend_key(inferred)
            elif key in self._default_backend and self._factories.get(key) is factory:
                backend_key = self._default_backend[key]
            else:
                matched_backend = next(
                    (
                        b_key
                        for b_key, b_spec in self._specs.get(key, {}).items()
                        if b_spec.factory is factory
                    ),
                    None,
                )
                backend_key = matched_backend if matched_backend is not None else CUSTOM_BACKEND

        if not explicit_backend:
            if key in self._factories and not overwrite:
                raise ValueError(f"A model named '{key}' is already registered.")
        else:
            existing_backends = self._specs.get(key, {})
            if backend_key in existing_backends and not overwrite:
                raise ValueError(
                    f"A model named '{key}' for backend '{backend_key}' is already registered."
                )

        was_registered = key in self._factories
        existed_for_backend = backend_key in self._specs.get(key, {})

        if explicit_backend:
            self._implicit_overwrites.discard((key, backend_key))
        elif overwrite:
            stale_backends = [
                b_key
                for (m_key, b_key) in self._implicit_overwrites
                if m_key == key and b_key != backend_key
            ]
            for stale_backend in stale_backends:
                self._implicit_overwrites.discard((key, stale_backend))
                if key in self._specs:
                    self._specs[key].pop(stale_backend, None)
            if was_registered and not existed_for_backend:
                self._implicit_overwrites.add((key, backend_key))

        existing_same_backend = self._specs.get(key, {}).get(backend_key)
        preserve_existing_meta = (
            overwrite
            and spec is None
            and existing_same_backend is not None
            and existing_same_backend.factory is factory
        )

        if spec is not None:
            resolved_spec = ModelSpec(
                name=key,
                backend=backend_key,
                factory=factory,
                task=spec.task,
                model_path=spec.model_path,
                capabilities=spec.capabilities,
                description=spec.description,
                version=spec.version,
                tags=spec.tags,
                metadata=spec.metadata,
                is_default=spec.is_default if default is None else bool(default),
            )
        elif preserve_existing_meta and existing_same_backend is not None:
            resolved_spec = ModelSpec(
                name=key,
                backend=backend_key,
                factory=factory,
                task=task or existing_same_backend.task,
                model_path=existing_same_backend.model_path,
                capabilities=capabilities or existing_same_backend.capabilities,
                description=description or existing_same_backend.description,
                version=version or existing_same_backend.version,
                tags=tuple(tags) if tags else existing_same_backend.tags,
                metadata=metadata if metadata is not None else existing_same_backend.metadata,
                is_default=bool(default) if default is not None else existing_same_backend.is_default,
            )
        else:
            resolved_spec = ModelSpec(
                name=key,
                backend=backend_key,
                factory=factory,
                task=task or getattr(factory, "task_name", None) or key,
                capabilities=capabilities,
                description=description,
                version=version,
                tags=tuple(tags),
                metadata=metadata or {},
                is_default=bool(default) if default is not None else (not explicit_backend or key not in self._factories),
            )

        self._specs.setdefault(key, {})[backend_key] = resolved_spec

        should_set_default = (
            (default is True)
            or (key not in self._factories)
            or (not explicit_backend and default is not False)
        )
        if should_set_default:
            self._factories[key] = factory
            self._default_backend[key] = backend_key

    def register_spec(self, spec: ModelSpec, *, overwrite: bool = False) -> None:
        """Register a model using a pre-constructed :class:`ModelSpec`."""
        self.register(
            spec.name,
            spec.factory,
            overwrite=overwrite,
            spec=spec,
            default=True if spec.is_default else None,
        )

    def register_custom(
        self,
        name: str,
        *,
        model: Any = None,
        loader: Callable[..., Any] | None = None,
        infer_fn: Callable[..., Any] | None = None,
        predict_fn: Callable[..., Any] | None = None,
        normalizer: Callable[[Any], VisionResult] | None = None,
        output_adapter: Callable[[Any], VisionResult] | None = None,
        close_fn: Callable[..., Any] | None = None,
        get_bbox_fn: Callable[..., Any] | None = None,
        get_gesture_fn: Callable[..., Any] | None = None,
        draw_fn: Callable[..., Any] | None = None,
        renderer: Any = None,
        capabilities: ModelCapabilities | Mapping[str, Any] | None = None,
        model_path: str | Path | None = None,
        validate_model_path: bool = False,
        preprocessors: Sequence[Any] | None = None,
        postprocessors: Sequence[Any] | None = None,
        overwrite: bool = False,
        default: bool | None = None,
        description: str = "",
        version: str = "",
        tags: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
        **factory_defaults: Any,
    ) -> None:
        """Register a user-defined custom model (``BaseVisionModel`` subclass or callable/adapter)."""
        key = self._normalize(name)
        if isinstance(model, type) and issubclass(model, BaseVisionModel):
            self.register(
                key,
                model,
                overwrite=overwrite,
                backend=CUSTOM_BACKEND,
                task=getattr(model, "task_name", key),
                capabilities=capabilities if isinstance(capabilities, ModelCapabilities) else None,
                default=default,
                description=description,
                version=version,
                tags=tags,
                metadata=metadata,
            )
            return

        if model is None and loader is None and infer_fn is None and predict_fn is None:
            raise BackendError(
                f"register_custom('{name}') requires at least one of 'model', 'loader', 'infer_fn', or 'predict_fn'."
            )

        backend_registry = self._backend_registry

        def _custom_factory(
            config: Any = None,
            model_path: str | Path | None = model_path,
            **call_kwargs: Any,
        ) -> CustomModel:
            merged_kwargs = dict(factory_defaults)
            merged_kwargs.update(call_kwargs)
            return CustomModel(
                model_path=model_path,
                config=config,
                preprocessors=merged_kwargs.pop("preprocessors", preprocessors),
                postprocessors=merged_kwargs.pop("postprocessors", postprocessors),
                task=merged_kwargs.pop("task", key),
                backend=merged_kwargs.pop("backend", CUSTOM_BACKEND),
                backend_registry=backend_registry,
                model=merged_kwargs.pop("model", model),
                loader=merged_kwargs.pop("loader", loader),
                infer_fn=merged_kwargs.pop("infer_fn", infer_fn),
                predict_fn=merged_kwargs.pop("predict_fn", predict_fn),
                normalizer=merged_kwargs.pop("normalizer", normalizer),
                output_adapter=merged_kwargs.pop("output_adapter", output_adapter),
                close_fn=merged_kwargs.pop("close_fn", close_fn),
                capabilities=merged_kwargs.pop("capabilities", capabilities),
                get_bbox_fn=merged_kwargs.pop("get_bbox_fn", get_bbox_fn),
                get_gesture_fn=merged_kwargs.pop("get_gesture_fn", get_gesture_fn),
                draw_fn=merged_kwargs.pop("draw_fn", draw_fn),
                renderer=merged_kwargs.pop("renderer", renderer),
                validate_model_path=merged_kwargs.pop(
                    "validate_model_path", validate_model_path
                ),
                **merged_kwargs,
            )

        resolved_caps = capabilities if isinstance(capabilities, ModelCapabilities) else None
        self.register(
            key,
            _custom_factory,
            overwrite=overwrite,
            backend=CUSTOM_BACKEND,
            task=key,
            capabilities=resolved_caps,
            default=default,
            description=description,
            version=version,
            tags=tags,
            metadata=metadata,
        )

    def unregister(
        self,
        name: str,
        *,
        backend: str | BackendType | None = None,
    ) -> None:
        """Remove a previously registered factory (all backends or a specific backend)."""
        key = self._normalize(name)
        if backend is None:
            if key not in self._factories and key not in self._specs:
                raise KeyError(name)
            self._factories.pop(key, None)
            self._specs.pop(key, None)
            self._default_backend.pop(key, None)
            self._implicit_overwrites = {
                pair for pair in self._implicit_overwrites if pair[0] != key
            }
            return

        backend_key = self._resolve_backend_key(backend)
        specs = self._specs.get(key)
        if not specs or backend_key not in specs:
            raise KeyError((name, backend_key))
        del specs[backend_key]
        self._implicit_overwrites.discard((key, backend_key))
        if not specs:
            self._specs.pop(key, None)
            self._factories.pop(key, None)
            self._default_backend.pop(key, None)
        elif self._default_backend.get(key) == backend_key:
            next_backend = next(iter(specs))
            self._default_backend[key] = next_backend
            self._factories[key] = specs[next_backend].factory

    def create(
        self,
        name: str,
        /,
        *args: Any,
        backend: str | BackendType | BackendProtocol | None = None,
        **kwargs: Any,
    ) -> Any:
        """Create a fresh model instance from a registered factory or backend."""
        key = self._normalize(name)

        if backend is None:
            try:
                factory = self._factories[key]
            except KeyError as error:
                available = ", ".join(self.available) or "none"
                raise KeyError(
                    f"Unknown model '{name}'. Registered models: {available}."
                ) from error
            return factory(*args, **kwargs)

        if isinstance(backend, BackendProtocol):
            return CustomModel(
                *args,
                task=key,
                backend=backend,
                backend_registry=self._backend_registry,
                **kwargs,
            )

        backend_key = self._resolve_backend_key(backend)
        specs = self._specs.get(key, {})
        if backend_key in specs:
            return specs[backend_key].factory(*args, **kwargs)

        if backend_key in self._backend_registry:
            wrapper_kwargs = {
                k: v for k, v in kwargs.items() if k in _MODEL_WRAPPER_KWARGS
            }
            backend_kwargs = {
                k: v for k, v in kwargs.items() if k not in _MODEL_WRAPPER_KWARGS
            }
            backend_instance = self._backend_registry.create(
                backend_key,
                model_path=wrapper_kwargs.get("model_path"),
                config=wrapper_kwargs.get("config"),
                task=key,
                **backend_kwargs,
            )
            if isinstance(backend_instance, BaseVisionModel):
                return backend_instance
            return CustomModel(
                model_path=wrapper_kwargs.get("model_path"),
                config=wrapper_kwargs.get("config"),
                preprocessors=wrapper_kwargs.get("preprocessors"),
                postprocessors=wrapper_kwargs.get("postprocessors"),
                task=key,
                backend=backend_instance,
                backend_registry=self._backend_registry,
                capabilities=wrapper_kwargs.get("capabilities"),
                get_bbox_fn=wrapper_kwargs.get("get_bbox_fn"),
                get_gesture_fn=wrapper_kwargs.get("get_gesture_fn"),
                draw_fn=wrapper_kwargs.get("draw_fn"),
                renderer=wrapper_kwargs.get("renderer"),
                enhancer_factory=wrapper_kwargs.get("enhancer_factory"),
            )

        raw_backend = backend.value if isinstance(backend, BackendType) else str(backend)
        raise UnsupportedBackendError(
            raw_backend,
            available_backends=self.available_backends,
        )

    def get_factory(
        self,
        name: str,
        *,
        backend: str | BackendType | None = None,
    ) -> ModelFactory:
        """Return the factory for advanced integrations."""
        key = self._normalize(name)
        if backend is None:
            return self._factories[key]
        backend_key = self._resolve_backend_key(backend)
        return self._specs[key][backend_key].factory

    def get_spec(
        self,
        name: str,
        *,
        backend: str | BackendType | None = None,
    ) -> ModelSpec:
        """Return the :class:`ModelSpec` descriptor for ``name`` (and optional ``backend``)."""
        key = self._normalize(name)
        specs = self._specs.get(key)
        if not specs:
            raise KeyError(name)
        if backend is None:
            default_key = self._default_backend.get(key)
            if default_key is not None and default_key in specs:
                return specs[default_key]
            return next(iter(specs.values()))
        backend_key = self._resolve_backend_key(backend)
        return specs[backend_key]

    def backends_for(self, name: str) -> tuple[str, ...]:
        """Return registered backend names for ``name`` in deterministic order."""
        key = self._normalize(name)
        specs = self._specs.get(key, {})
        return tuple(sorted(specs))

    def supports_backend(self, name: str, backend: str | BackendType) -> bool:
        """Return ``True`` if ``name`` has an explicit factory registered for ``backend``."""
        key = self._normalize(name)
        backend_key = self._resolve_backend_key(backend)
        return backend_key in self._specs.get(key, {})

    def list_specs(
        self,
        *,
        task: str | None = None,
        backend: str | BackendType | None = None,
    ) -> tuple[ModelSpec, ...]:
        """Return registered :class:`ModelSpec` descriptors filtered by ``task``/``backend``."""
        task_filter = task.strip().lower() if isinstance(task, str) and task.strip() else None
        backend_filter = (
            self._resolve_backend_key(backend) if backend is not None else None
        )
        matched: list[ModelSpec] = []
        for model_name in sorted(self._specs):
            for backend_name in sorted(self._specs[model_name]):
                spec = self._specs[model_name][backend_name]
                if task_filter is not None and spec.task != task_filter:
                    continue
                if backend_filter is not None and spec.backend != backend_filter:
                    continue
                matched.append(spec)
        return tuple(matched)

    def list_models(
        self,
        *,
        task: str | None = None,
        backend: str | BackendType | None = None,
    ) -> tuple[ModelSpec, ...]:
        """Alias for :meth:`list_specs`."""
        return self.list_specs(task=task, backend=backend)

    @property
    def available(self) -> tuple[str, ...]:
        """Registered model names in deterministic order."""
        return tuple(sorted(self._factories))

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name.strip().lower() in self._factories


__all__ = ["ModelFactory", "ModelRegistry", "ModelSpec"]
