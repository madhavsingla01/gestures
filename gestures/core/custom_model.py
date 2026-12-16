"""Universal CustomModel adapter wrapping user-defined and extensible backends."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import inspect
from pathlib import Path
from typing import Any

import numpy as np

from gestures.core.backend import (
    BackendProtocol,
    BackendRegistry,
    BaseBackend,
    CustomBackend,
    normalize_backend_name,
)
from gestures.core.base_model import BaseVisionModel
from gestures.core.capabilities import ModelCapabilities
from gestures.core.config import VisionConfig
from gestures.core.enums import BackendType
from gestures.core.exceptions import UnsupportedBackendError
from gestures.core.geometry import calculate_bbox
from gestures.core.processors import EnhancerFactory, Processor
from gestures.core.protocols import RendererProtocol
from gestures.core.result import VisionResult
from gestures.core.types import BBox


def _coerce_capabilities(
    task: str,
    capabilities: ModelCapabilities | Mapping[str, Any] | None,
    *,
    has_gesture_fn: bool,
    has_draw_fn: bool,
) -> ModelCapabilities:
    if isinstance(capabilities, ModelCapabilities):
        return capabilities
    if isinstance(capabilities, Mapping):
        raw_task = capabilities.get("task")
        cap_task = (
            str(raw_task).strip()
            if raw_task is not None and str(raw_task).strip()
            else task
        )
        return ModelCapabilities(
            task=cap_task,
            landmarks=bool(capabilities.get("landmarks", False)),
            tracking=bool(capabilities.get("tracking", False)),
            gestures=bool(capabilities.get("gestures", has_gesture_fn)),
            temporal=bool(capabilities.get("temporal", False)),
            multi_object=bool(capabilities.get("multi_object", False)),
            annotation=bool(capabilities.get("annotation", has_draw_fn)),
        )
    return ModelCapabilities(
        task=task,
        landmarks=False,
        tracking=False,
        gestures=has_gesture_fn,
        temporal=False,
        multi_object=False,
        annotation=has_draw_fn,
    )


class CustomModel(BaseVisionModel):
    """Universal :class:`BaseVisionModel` adapter for custom and extensible backends.

    Supports:
    - Direct Python callables (`infer_fn=` / `predict_fn=`)
    - Predictor objects implementing `.detect()`, `.predict()`, `.infer()`, or `__call__()`
    - File/resource loaders (`loader=`) paired with optional `model_path` validation and `close_fn`
    - Any :class:`BaseBackend` / :class:`BackendProtocol` instance or registered backend name
    """

    task_name = "custom"
    backend_name = BackendType.CUSTOM.value

    def __init__(
        self,
        model_path: str | Path | VisionConfig | None = None,
        config: VisionConfig | None = None,
        preprocessors: Sequence[Processor[Any, Any] | Callable[[Any], Any]] | None = None,
        postprocessors: Sequence[Processor[Any, Any] | Callable[[Any], Any]] | None = None,
        *,
        task: str = "custom",
        backend: str | BackendType | BackendProtocol | None = None,
        backend_registry: BackendRegistry | None = None,
        model: Any = None,
        loader: Callable[..., Any] | None = None,
        infer_fn: Callable[..., Any] | None = None,
        predict_fn: Callable[..., Any] | None = None,
        normalizer: Callable[[Any], VisionResult] | None = None,
        output_adapter: Callable[[Any], VisionResult] | None = None,
        close_fn: Callable[..., Any] | None = None,
        capabilities: ModelCapabilities | Mapping[str, Any] | None = None,
        get_bbox_fn: Callable[[VisionResult], list[BBox] | None] | None = None,
        get_gesture_fn: Callable[[VisionResult], list[Any] | None] | None = None,
        draw_fn: Callable[..., np.ndarray] | None = None,
        renderer: RendererProtocol | Callable[..., np.ndarray] | None = None,
        validate_model_path: bool = False,
        enhancer_factory: EnhancerFactory | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(model_path, VisionConfig):
            resolved_config = config if config is not None else model_path
            resolved_model_path: str | Path | None = None
        else:
            resolved_config = config if config is not None else VisionConfig()
            resolved_model_path = model_path

        resolved_task = task.strip() if isinstance(task, str) and task.strip() else "custom"
        self.task_name = resolved_task

        caps = _coerce_capabilities(
            resolved_task,
            capabilities,
            has_gesture_fn=get_gesture_fn is not None,
            has_draw_fn=draw_fn is not None or renderer is not None,
        )
        self.supports_landmarks = caps.landmarks
        self.supports_tracking = caps.tracking
        self.supports_gestures = caps.gestures
        self.supports_temporal = caps.temporal
        self.supports_multi_object = caps.multi_object
        self.supports_annotation = caps.annotation
        has_explicit_mapping_task = (
            isinstance(capabilities, Mapping)
            and "task" in capabilities
            and capabilities["task"] is not None
            and bool(str(capabilities["task"]).strip())
        )
        self._explicit_capabilities = (
            caps
            if isinstance(capabilities, ModelCapabilities) or has_explicit_mapping_task
            else None
        )

        self._backend_arg = backend
        self._backend_registry = backend_registry
        self._custom_backend_kwargs: dict[str, Any] = {
            "model": model,
            "loader": loader,
            "infer_fn": infer_fn,
            "predict_fn": predict_fn,
            "normalizer": normalizer,
            "output_adapter": output_adapter,
            "close_fn": close_fn,
            "validate_model_path": validate_model_path,
            **kwargs,
        }
        self._get_bbox_fn = get_bbox_fn
        self._get_gesture_fn = get_gesture_fn
        self._draw_fn = draw_fn
        self.renderer = renderer

        super().__init__(
            model_path=resolved_model_path,
            config=resolved_config,
            preprocessors=preprocessors,
            postprocessors=postprocessors,
            enhancer_factory=enhancer_factory,
            **kwargs,
        )

    @property
    def capabilities(self) -> ModelCapabilities:
        """Return explicit or inferred capabilities for this custom model."""
        if self._explicit_capabilities is not None:
            return self._explicit_capabilities
        return super().capabilities

    def load_model(self) -> None:
        """Instantiate and load the configured backend adapter."""
        backend_arg = self._backend_arg
        if isinstance(backend_arg, BackendProtocol) or isinstance(backend_arg, BaseBackend):
            backend_instance: Any = backend_arg
        elif backend_arg is not None:
            backend_name = normalize_backend_name(backend_arg)
            if self._backend_registry is not None and backend_name in self._backend_registry:
                canonical_name = self._backend_registry.resolve_name(backend_name)
                backend_init_kwargs = (
                    dict(self._custom_backend_kwargs)
                    if canonical_name == BackendType.CUSTOM.value
                    else dict(self.kwargs)
                )
                backend_instance = self._backend_registry.create(
                    canonical_name,
                    model_path=self.model_path,
                    config=self.config,
                    task=self.task_name,
                    **backend_init_kwargs,
                )
            elif backend_name == BackendType.CUSTOM.value:
                backend_instance = CustomBackend(
                    model_path=self.model_path,
                    config=self.config,
                    task=self.task_name,
                    **self._custom_backend_kwargs,
                )
            else:
                available = (
                    self._backend_registry.available
                    if self._backend_registry is not None
                    else (BackendType.CUSTOM.value,)
                )
                raise UnsupportedBackendError(
                    backend_name,
                    available_backends=available,
                )
        elif (
            self._backend_registry is not None
            and BackendType.CUSTOM.value in self._backend_registry
        ):
            backend_instance = self._backend_registry.create(
                BackendType.CUSTOM.value,
                model_path=self.model_path,
                config=self.config,
                task=self.task_name,
                **self._custom_backend_kwargs,
            )
        else:
            backend_instance = CustomBackend(
                model_path=self.model_path,
                config=self.config,
                task=self.task_name,
                **self._custom_backend_kwargs,
            )

        if hasattr(backend_instance, "load") and callable(backend_instance.load):
            backend_instance.load()

        self.detector = backend_instance
        self.backend_name = str(
            getattr(backend_instance, "backend_name", BackendType.CUSTOM.value)
        )

    def detect(self, image: np.ndarray, **kwargs: Any) -> VisionResult:
        """Run inference through the underlying backend and return a :class:`VisionResult`."""
        if getattr(self, "_closed", False) or self.detector is None:
            raise RuntimeError("Cannot detect with a closed vision model.")

        detect_fn = getattr(self.detector, "detect", None)
        if callable(detect_fn):
            result = detect_fn(image, **kwargs) if kwargs else detect_fn(image)
        else:
            infer_fn = getattr(self.detector, "infer", None)
            if not callable(infer_fn):
                raise TypeError(
                    f"Backend '{type(self.detector).__name__}' must implement detect() or infer()."
                )
            result = infer_fn(image, **kwargs) if kwargs else infer_fn(image)

        if not isinstance(result, VisionResult):
            raise TypeError(
                f"Backend '{self.backend_name}' must return a VisionResult, got {type(result).__name__}."
            )
        if result.task is None:
            result.task = self.task
        return result

    def get_bbox(self, result: VisionResult) -> list[BBox] | None:
        """Compute or return bounding boxes for detected items."""
        if self._get_bbox_fn is not None:
            return self._get_bbox_fn(result)
        if result.bbox is not None:
            return list(result.bbox)
        if result.landmarks:
            boxes: list[BBox] = []
            for item in result.landmarks:
                if item:
                    boxes.append(calculate_bbox(item))
            return boxes or None
        return None

    def get_gesture(self, result: VisionResult) -> list[Any] | None:
        """Classify or pass through gesture labels for detected items."""
        if self._get_gesture_fn is not None:
            return self._get_gesture_fn(result)
        return result.gesture

    @staticmethod
    def _invoke_draw_fn(
        target_fn: Callable[..., np.ndarray],
        canvas: np.ndarray,
        result: VisionResult,
    ) -> np.ndarray:
        try:
            sig = inspect.signature(target_fn)
        except (ValueError, TypeError):
            return target_fn(canvas, result)
        params = sig.parameters
        copy_param = params.get("copy")
        accepts_copy = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        ) or (
            copy_param is not None
            and copy_param.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        )
        if accepts_copy:
            return target_fn(canvas, result, copy=False)
        return target_fn(canvas, result)

    def draw(
        self,
        image: np.ndarray,
        result: VisionResult,
        copy: bool = True,
    ) -> np.ndarray:
        """Render optional annotations via ``renderer`` or ``draw_fn``."""
        canvas = image.copy() if copy else image
        if self.renderer is not None:
            draw_method = getattr(self.renderer, "draw", None)
            render_method = getattr(self.renderer, "render", None)
            target_fn: Any = (
                draw_method
                if callable(draw_method)
                else (render_method if callable(render_method) else self.renderer)
            )
            if callable(target_fn):
                return self._invoke_draw_fn(target_fn, canvas, result)
        if self._draw_fn is not None:
            return self._invoke_draw_fn(self._draw_fn, canvas, result)
        return canvas


CustomVisionModel = CustomModel

if BaseVisionModel.get_backend_model_factory() is None:
    BaseVisionModel.register_backend_model_factory(CustomModel)


__all__ = ["CustomModel", "CustomVisionModel"]
