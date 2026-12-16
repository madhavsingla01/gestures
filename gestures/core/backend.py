"""Universal inference backend contracts, registries, and extensible base classes."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Protocol, runtime_checkable

from gestures.core.capabilities import ModelCapabilities
from gestures.core.enums import BackendType
from gestures.core.exceptions import (
    BackendError,
    GesturesError,
    ModelLoadError,
    UnsupportedBackendError,
)
from gestures.core.result import VisionResult

MEDIAPIPE_BACKEND = BackendType.MEDIAPIPE.value
CUSTOM_BACKEND = BackendType.CUSTOM.value
ONNX_BACKEND = BackendType.ONNX.value
PYTORCH_BACKEND = BackendType.PYTORCH.value
TFLITE_BACKEND = BackendType.TFLITE.value
OPENVINO_BACKEND = BackendType.OPENVINO.value
REMOTE_BACKEND = BackendType.REMOTE.value

BackendFactory = Callable[..., Any]

_VISION_RESULT_FIELDS: frozenset[str] = frozenset(f.name for f in fields(VisionResult))
_HANDLE_PARAM_NAMES: frozenset[str] = frozenset(
    {"model", "handle", "session", "net", "detector", "weights", "backend"}
)


def normalize_backend_name(backend: str | BackendType) -> str:
    """Normalize a backend identifier or :class:`BackendType` enum value."""
    if isinstance(backend, BackendType):
        return backend.value
    if isinstance(backend, str):
        normalized = backend.strip().lower()
        if not normalized:
            raise ValueError("Backend names cannot be empty.")
        return normalized
    raise TypeError(
        f"Backend identifier must be a str or BackendType, got {type(backend).__name__}."
    )


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """Descriptor and capability metadata for a registered inference backend."""

    name: str
    available: bool = True
    implemented: bool = True
    is_placeholder: bool = False
    supports_custom_models: bool = False
    supports_local_files: bool = True
    supports_remote: bool = False
    supports_batch: bool = False
    requires_model_path: bool = False
    supported_tasks: tuple[str, ...] = ()
    supported_formats: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    description: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", normalize_backend_name(self.name))
        object.__setattr__(self, "supported_tasks", tuple(self.supported_tasks))
        object.__setattr__(self, "supported_formats", tuple(self.supported_formats))
        object.__setattr__(
            self,
            "aliases",
            tuple(normalize_backend_name(alias) for alias in self.aliases),
        )
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


BackendInfo = BackendCapabilities


@runtime_checkable
class BackendProtocol(Protocol):
    """Structural protocol satisfied by universal inference backends."""

    backend_name: str

    @property
    def is_loaded(self) -> bool: ...

    @property
    def is_closed(self) -> bool: ...

    @property
    def raw(self) -> Any: ...

    def load(self) -> None: ...

    def detect(self, image: Any, **kwargs: Any) -> VisionResult: ...

    def close(self) -> None: ...

    def __enter__(self) -> BackendProtocol: ...

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None: ...


class BaseBackend(ABC):
    """Abstract base class for lifecycle-managed inference backends."""

    backend_name: str = CUSTOM_BACKEND
    backend_info: ClassVar[BackendCapabilities] = BackendCapabilities(
        name=CUSTOM_BACKEND,
        available=True,
        implemented=True,
        is_placeholder=False,
        supports_custom_models=True,
        supports_local_files=True,
        description="Base lifecycle-managed inference backend.",
    )

    def __init__(
        self,
        model_path: str | Path | None = None,
        config: Any = None,
        *,
        task: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.config = config
        self.task = task
        self.kwargs: dict[str, Any] = dict(kwargs)
        self._handle: Any = None
        self._loaded: bool = False
        self._closed: bool = False

    @property
    def is_loaded(self) -> bool:
        """Whether backend resources have been loaded and remain active."""
        return self._loaded and not self._closed

    @property
    def is_closed(self) -> bool:
        """Whether :meth:`close` has been called on this backend."""
        return self._closed

    @property
    def raw(self) -> Any:
        """Underlying backend handle/session, or ``None`` if unloaded or closed."""
        if self._closed:
            return None
        return self._handle

    @property
    def info(self) -> BackendCapabilities:
        """Return static descriptor metadata for this backend."""
        return self.backend_info

    def load(self) -> None:
        """Initialize backend resources idempotently."""
        if self._closed:
            raise RuntimeError(f"Cannot load a closed backend '{self.backend_name}'.")
        if self._loaded:
            return
        handle = self._load_backend()
        if handle is not None:
            self._handle = handle
        self._loaded = True

    def ensure_loaded(self) -> None:
        """Load the backend if it has not yet been loaded."""
        self.load()

    def detect(self, image: Any, **kwargs: Any) -> VisionResult:
        """Run inference on ``image``, lazily loading if needed, returning ``VisionResult``."""
        if self._closed:
            raise RuntimeError(
                f"Cannot run inference on a closed backend '{self.backend_name}'."
            )
        if not self._loaded:
            self.load()
        return self._infer_backend(image, **kwargs)

    def infer(self, image: Any, **kwargs: Any) -> VisionResult:
        """Alias for :meth:`detect`."""
        return self.detect(image, **kwargs)

    def close(self) -> None:
        """Release backend resources deterministically and idempotently."""
        if self._closed:
            return
        self._closed = True
        self._loaded = False
        handle = self._handle
        self._handle = None
        self._close_backend(handle)

    def __enter__(self) -> BaseBackend:
        if self._closed:
            raise RuntimeError(f"Cannot enter a closed backend '{self.backend_name}'.")
        self.ensure_loaded()
        return self

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None:
        _ = (_exc_type, _exc_value, _traceback)
        self.close()

    @abstractmethod
    def _load_backend(self) -> Any:
        """Load and return the underlying backend handle/session."""

    @abstractmethod
    def _infer_backend(self, image: Any, **kwargs: Any) -> VisionResult:
        """Execute backend inference and return a normalized :class:`VisionResult`."""

    def _close_backend(self, handle: Any) -> None:
        """Optional hook to release ``handle`` during :meth:`close`."""
        if handle is not None and handle is not self:
            close_fn = getattr(handle, "close", None)
            if callable(close_fn):
                close_fn()


class PlaceholderBackend(BaseBackend):
    """Extensible placeholder for unimplemented future inference backends."""

    backend_info: ClassVar[BackendCapabilities] = BackendCapabilities(
        name="placeholder",
        available=False,
        implemented=False,
        is_placeholder=True,
        description="Placeholder descriptor for an extensible future inference backend.",
    )

    def __init__(
        self,
        model_path: str | Path | None = None,
        config: Any = None,
        *,
        backend_name: str = "placeholder",
        task: str | None = None,
        reason: str | None = None,
        available_backends: tuple[str, ...] = (),
        **kwargs: Any,
    ) -> None:
        super().__init__(model_path=model_path, config=config, task=task, **kwargs)
        self.backend_name = normalize_backend_name(backend_name)
        self._reason = reason
        self._available_backends = tuple(available_backends)

    def _load_backend(self) -> Any:
        raise UnsupportedBackendError(
            self.backend_name,
            reason=self._reason,
            available_backends=self._available_backends,
        )

    def _infer_backend(self, image: Any, **kwargs: Any) -> VisionResult:
        _ = (image, kwargs)
        raise UnsupportedBackendError(
            self.backend_name,
            reason=self._reason,
            available_backends=self._available_backends,
        )


class BaseONNXBackend(BaseBackend, ABC):
    """Standardized abstract base class for future ONNX Runtime backends.

    Subclasses should implement :meth:`_load_backend` and :meth:`_infer_backend`
    (and optionally :meth:`_close_backend`) using ``onnxruntime``.
    """

    backend_name: str = ONNX_BACKEND
    backend_info: ClassVar[BackendCapabilities] = BackendCapabilities(
        name=ONNX_BACKEND,
        available=False,
        implemented=False,
        is_placeholder=False,
        supports_custom_models=True,
        supports_local_files=True,
        supports_batch=True,
        requires_model_path=True,
        supported_formats=(".onnx",),
        aliases=("onnxruntime", "ort"),
        description="Abstract base class for ONNX Runtime inference backends.",
    )

    def __init__(
        self,
        model_path: str | Path | None = None,
        config: Any = None,
        *,
        task: str | None = None,
        providers: Sequence[str] | None = None,
        session_options: Any = None,
        input_name: str | None = None,
        output_names: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_path=model_path, config=config, task=task, **kwargs)
        # TODO(onnx): Validate provider availability and configure onnxruntime.SessionOptions defaults.
        self.providers: tuple[str, ...] = tuple(providers or ("CPUExecutionProvider",))
        self.session_options = session_options
        self.input_name = input_name
        self.output_names: tuple[str, ...] | None = (
            tuple(output_names) if output_names is not None else None
        )

    def prepare_inputs(self, image: Any, **kwargs: Any) -> dict[str, Any]:
        """Convert input frames into ONNX tensor feed dicts."""
        # TODO(onnx): Implement NCHW/NHWC normalization, dtype conversion, and dynamic input name binding.
        _ = (image, kwargs)
        raise NotImplementedError(
            "TODO(onnx): Subclasses must implement ONNX input tensor preparation."
        )

    def parse_outputs(self, raw_outputs: Any, **kwargs: Any) -> VisionResult:
        """Convert ONNX Runtime output tensors into a normalized :class:`VisionResult`."""
        # TODO(onnx): Implement task-specific postprocessing for ONNX output tensors.
        _ = (raw_outputs, kwargs)
        raise NotImplementedError(
            "TODO(onnx): Subclasses must implement ONNX output tensor decoding."
        )


class BasePyTorchBackend(BaseBackend, ABC):
    """Standardized abstract base class for future PyTorch inference backends."""

    backend_name: str = PYTORCH_BACKEND
    backend_info: ClassVar[BackendCapabilities] = BackendCapabilities(
        name=PYTORCH_BACKEND,
        available=False,
        implemented=False,
        is_placeholder=False,
        supports_custom_models=True,
        supports_local_files=True,
        supports_batch=True,
        requires_model_path=True,
        supported_formats=(".pt", ".pth", ".torchscript"),
        aliases=("torch", "pt"),
        description="Abstract base class for PyTorch inference backends.",
    )

    def __init__(
        self,
        model_path: str | Path | None = None,
        config: Any = None,
        *,
        task: str | None = None,
        device: str = "cpu",
        dtype: str | None = None,
        eval_mode: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_path=model_path, config=config, task=task, **kwargs)
        # TODO(pytorch): Add safe torch.jit.load / weights_only loading, device auto-selection, and amp dtype handling.
        self.device = device
        self.dtype = dtype
        self.eval_mode = eval_mode

    def prepare_tensor(self, image: Any, **kwargs: Any) -> Any:
        """Convert an image into a device-placed PyTorch tensor."""
        # TODO(pytorch): Implement image-to-tensor normalization and device/dtype transfer under torch.no_grad().
        _ = (image, kwargs)
        raise NotImplementedError(
            "TODO(pytorch): Subclasses must implement PyTorch tensor preprocessing."
        )

    def parse_outputs(self, raw_outputs: Any, **kwargs: Any) -> VisionResult:
        """Convert PyTorch forward-pass outputs into a normalized :class:`VisionResult`."""
        # TODO(pytorch): Implement tensor-to-VisionResult decoding across detection/landmark/classification outputs.
        _ = (raw_outputs, kwargs)
        raise NotImplementedError(
            "TODO(pytorch): Subclasses must implement PyTorch output decoding."
        )


class BaseTFLiteBackend(BaseBackend, ABC):
    """Standardized abstract base class for future TensorFlow Lite backends."""

    backend_name: str = TFLITE_BACKEND
    backend_info: ClassVar[BackendCapabilities] = BackendCapabilities(
        name=TFLITE_BACKEND,
        available=False,
        implemented=False,
        is_placeholder=False,
        supports_custom_models=True,
        supports_local_files=True,
        supports_batch=False,
        requires_model_path=True,
        supported_formats=(".tflite",),
        aliases=("tensorflow_lite", "tf_lite"),
        description="Abstract base class for TensorFlow Lite inference backends.",
    )

    def __init__(
        self,
        model_path: str | Path | None = None,
        config: Any = None,
        *,
        task: str | None = None,
        num_threads: int | None = None,
        delegates: Sequence[Any] = (),
        **kwargs: Any,
    ) -> None:
        super().__init__(model_path=model_path, config=config, task=task, **kwargs)
        # TODO(tflite): Implement Interpreter allocation, delegate loading (NNAPI/GPU/XNNPACK), and quantized tensor scaling.
        self.num_threads = num_threads
        self.delegates = tuple(delegates)


class BaseOpenVINOBackend(BaseBackend, ABC):
    """Standardized abstract base class for future OpenVINO inference backends."""

    backend_name: str = OPENVINO_BACKEND
    backend_info: ClassVar[BackendCapabilities] = BackendCapabilities(
        name=OPENVINO_BACKEND,
        available=False,
        implemented=False,
        is_placeholder=False,
        supports_custom_models=True,
        supports_local_files=True,
        supports_batch=True,
        requires_model_path=True,
        supported_formats=(".xml", ".bin"),
        aliases=("ov",),
        description="Abstract base class for OpenVINO inference backends.",
    )

    def __init__(
        self,
        model_path: str | Path | None = None,
        config: Any = None,
        *,
        task: str | None = None,
        device: str = "CPU",
        performance_mode: str | None = None,
        ov_config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_path=model_path, config=config, task=task, **kwargs)
        # TODO(openvino): Implement openvino.Core().compile_model() and InferRequest pooling/async execution.
        self.device = device
        self.performance_mode = performance_mode
        self.ov_config: dict[str, Any] = dict(ov_config or {})


class BaseRemoteBackend(BaseBackend, ABC):
    """Standardized abstract base class for future remote inference backends."""

    backend_name: str = REMOTE_BACKEND
    backend_info: ClassVar[BackendCapabilities] = BackendCapabilities(
        name=REMOTE_BACKEND,
        available=False,
        implemented=False,
        is_placeholder=False,
        supports_custom_models=True,
        supports_local_files=False,
        supports_remote=True,
        supports_batch=True,
        requires_model_path=False,
        aliases=("http", "grpc", "api"),
        description="Abstract base class for remote HTTP/gRPC inference backends.",
    )

    def __init__(
        self,
        model_path: str | Path | None = None,
        config: Any = None,
        *,
        task: str | None = None,
        endpoint: str | None = None,
        timeout: float = 10.0,
        headers: Mapping[str, str] | None = None,
        verify_ssl: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_path=model_path, config=config, task=task, **kwargs)
        # TODO(remote): Implement transport client setup, image serialization, authentication, retries/backoff, and payload decoding.
        self.endpoint = endpoint
        self.timeout = float(timeout)
        self.headers: dict[str, str] = dict(headers or {})
        self.verify_ssl = verify_ssl


def _filter_accepted_kwargs(fn: Callable[..., Any], candidates: Mapping[str, Any]) -> dict[str, Any]:
    """Return the subset of ``candidates`` accepted by ``fn``."""
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return {}
    params = sig.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    accepted: dict[str, Any] = {}
    for key, value in candidates.items():
        param = params.get(key)
        if param is not None and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            accepted[key] = value
    return accepted


class CustomBackend(BaseBackend):
    """Inference backend adapter for user-defined Python models, loaders, and callables."""

    backend_name: str = CUSTOM_BACKEND
    backend_info: ClassVar[BackendCapabilities] = BackendCapabilities(
        name=CUSTOM_BACKEND,
        available=True,
        implemented=True,
        is_placeholder=False,
        supports_custom_models=True,
        supports_local_files=True,
        supports_remote=False,
        supports_batch=False,
        requires_model_path=False,
        aliases=("user", "callable"),
        description="User-defined Python callable, predictor object, or loader-backed backend.",
    )

    def __init__(
        self,
        model_path: str | Path | None = None,
        config: Any = None,
        *,
        task: str | None = None,
        model: Any = None,
        loader: Callable[..., Any] | None = None,
        infer_fn: Callable[..., Any] | None = None,
        predict_fn: Callable[..., Any] | None = None,
        normalizer: Callable[[Any], VisionResult] | None = None,
        output_adapter: Callable[[Any], VisionResult] | None = None,
        close_fn: Callable[..., Any] | None = None,
        validate_model_path: bool = False,
        validate_path: bool | None = None,
        **kwargs: Any,
    ) -> None:
        if infer_fn is not None and predict_fn is not None:
            raise ValueError("Pass either 'infer_fn' or 'predict_fn', not both.")
        if normalizer is not None and output_adapter is not None:
            raise ValueError("Pass either 'normalizer' or 'output_adapter', not both.")

        resolved_infer = infer_fn if infer_fn is not None else predict_fn
        resolved_normalizer = normalizer if normalizer is not None else output_adapter

        if loader is not None and not callable(loader):
            raise TypeError("CustomBackend 'loader' must be callable.")
        if resolved_infer is not None and not callable(resolved_infer):
            raise TypeError("CustomBackend 'infer_fn'/'predict_fn' must be callable.")
        if resolved_normalizer is not None and not callable(resolved_normalizer):
            raise TypeError("CustomBackend 'normalizer'/'output_adapter' must be callable.")
        if close_fn is not None and not callable(close_fn):
            raise TypeError("CustomBackend 'close_fn' must be callable.")
        if model is None and loader is None and resolved_infer is None:
            raise BackendError(
                "CustomBackend requires at least one of 'model', 'loader', 'infer_fn', or 'predict_fn'.",
                solution=(
                    "Pass a callable (infer_fn=...), a predictor object (model=...), "
                    "or a loader callable (loader=...)."
                ),
            )

        super().__init__(model_path=model_path, config=config, task=task, **kwargs)
        self._provided_model = model
        self._loader = loader
        self._infer_fn = resolved_infer
        self._normalizer = resolved_normalizer
        self._close_fn = close_fn
        self._validate_model_path = (
            bool(validate_path) if validate_path is not None else bool(validate_model_path)
        )
        self._predictor_fn: Callable[..., Any] | None = None
        self._pass_handle_to_infer: bool = False

    def _invoke_loader(self, loader: Callable[..., Any]) -> Any:
        candidate_kwargs = {
            "model_path": self.model_path,
            "config": self.config,
            **self.kwargs,
        }
        try:
            sig = inspect.signature(loader)
        except (ValueError, TypeError):
            return loader(self.model_path)

        params = list(sig.parameters.values())
        if not params:
            return loader()

        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
        positional_params = [
            p
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]

        if has_var_kw:
            pos_only = [p for p in params if p.kind is inspect.Parameter.POSITIONAL_ONLY]
            if pos_only:
                if len(pos_only) >= 2:
                    return loader(self.model_path, self.config, **candidate_kwargs)
                return loader(self.model_path, **candidate_kwargs)
            return loader(**candidate_kwargs)

        accepted_kw = _filter_accepted_kwargs(loader, candidate_kwargs)
        unsatisfied_indices = [
            idx
            for idx, p in enumerate(positional_params)
            if p.name not in accepted_kw and p.default is inspect.Parameter.empty
        ]
        pos_only_count = sum(
            1 for p in positional_params if p.kind is inspect.Parameter.POSITIONAL_ONLY
        )
        if pos_only_count > 0 or unsatisfied_indices:
            needed_pos = max(
                pos_only_count,
                (max(unsatisfied_indices) + 1) if unsatisfied_indices else 0,
            )
            available_pos: tuple[Any, ...] = (self.model_path, self.config)
            pos_args = available_pos[: min(needed_pos, len(available_pos))]
            consumed_names = {p.name for p in positional_params[: len(pos_args)]}
            remaining_kw = {
                k: v for k, v in accepted_kw.items() if k not in consumed_names
            }
            return loader(*pos_args, **remaining_kw)

        return loader(**accepted_kw)

    def _resolve_predictor(self, handle: Any) -> tuple[Callable[..., Any], bool]:
        if self._infer_fn is not None:
            if handle is not None and handle is not self._infer_fn:
                try:
                    sig = inspect.signature(self._infer_fn)
                    params = [
                        p
                        for p in sig.parameters.values()
                        if p.kind
                        in (
                            inspect.Parameter.POSITIONAL_ONLY,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        )
                    ]
                except (ValueError, TypeError):
                    params = []
                required_pos = [p for p in params if p.default is inspect.Parameter.empty]
                first_is_handle = bool(params and params[0].name in _HANDLE_PARAM_NAMES)
                if len(required_pos) >= 2 or (len(params) >= 2 and first_is_handle):
                    return self._infer_fn, True
            return self._infer_fn, False

        for attr_name in ("detect", "predict", "infer"):
            candidate = getattr(handle, attr_name, None)
            if callable(candidate):
                return candidate, False
        if callable(handle):
            return handle, False

        raise BackendError(
            f"Custom model handle of type '{type(handle).__name__}' is not callable "
            "and does not define detect(), predict(), or infer().",
            solution=(
                "Provide an infer_fn/predict_fn callable, a callable object, or an object "
                "implementing detect(image), predict(image), or infer(image)."
            ),
        )

    def _load_backend(self) -> Any:
        if self._validate_model_path:
            if self.model_path is None:
                raise ModelLoadError(
                    "",
                    reason="model_path is required when validate_model_path=True.",
                )
            if not self.model_path.exists():
                raise ModelLoadError(
                    str(self.model_path),
                    reason="Custom model path not found",
                )

        if self._loader is not None:
            try:
                handle = self._invoke_loader(self._loader)
            except GesturesError:
                raise
            except Exception as error:
                raise ModelLoadError(
                    str(self.model_path or "<custom>"),
                    reason=f"Custom loader failed: {error}",
                ) from error
        else:
            handle = (
                self._provided_model
                if self._provided_model is not None
                else self._infer_fn
            )

        predictor_fn, pass_handle = self._resolve_predictor(handle)
        self._predictor_fn = predictor_fn
        self._pass_handle_to_infer = pass_handle
        return handle

    def _normalize_output(self, raw_output: Any) -> VisionResult:
        if self._normalizer is not None:
            normalized = self._normalizer(raw_output)
            if not isinstance(normalized, VisionResult):
                raise TypeError(
                    f"Custom backend normalizer must return a VisionResult, got {type(normalized).__name__}."
                )
            if normalized.task is None and self.task is not None:
                normalized.task = self.task
            return normalized

        if isinstance(raw_output, VisionResult):
            if raw_output.task is None and self.task is not None:
                raw_output.task = self.task
            return raw_output

        if raw_output is None:
            return VisionResult(detected=False, task=self.task)

        if isinstance(raw_output, Mapping):
            unknown_keys = set(raw_output.keys()) - _VISION_RESULT_FIELDS
            if unknown_keys:
                unknown_text = ", ".join(sorted(unknown_keys))
                raise TypeError(
                    f"Custom model dict output contains unsupported VisionResult keys: {unknown_text}. "
                    "Provide a 'normalizer' callable to adapt custom dictionary schemas."
                )
            payload = dict(raw_output)
            if "detected" not in payload:
                payload["detected"] = bool(
                    payload.get("landmarks")
                    or payload.get("bbox")
                    or payload.get("gesture")
                    or payload.get("confidence")
                )
            if payload.get("task") is None and self.task is not None:
                payload["task"] = self.task
            return VisionResult(**payload)

        raise TypeError(
            f"Custom model output of type '{type(raw_output).__name__}' cannot be converted to VisionResult. "
            "Return a VisionResult, a dict of VisionResult fields, None, or provide a 'normalizer' callable."
        )

    def _infer_backend(self, image: Any, **kwargs: Any) -> VisionResult:
        if self._predictor_fn is None:
            self._predictor_fn, self._pass_handle_to_infer = self._resolve_predictor(
                self._handle
            )
        accepted_kw = _filter_accepted_kwargs(self._predictor_fn, kwargs) if kwargs else {}
        if self._pass_handle_to_infer:
            raw_output = self._predictor_fn(self._handle, image, **accepted_kw)
        else:
            raw_output = self._predictor_fn(image, **accepted_kw)
        return self._normalize_output(raw_output)

    def _close_backend(self, handle: Any) -> None:
        self._predictor_fn = None
        if self._close_fn is not None:
            try:
                sig = inspect.signature(self._close_fn)
                pos_params = [
                    p
                    for p in sig.parameters.values()
                    if p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                ]
            except (ValueError, TypeError):
                pos_params = []
            if not pos_params:
                self._close_fn()
            else:
                self._close_fn(handle)
            return

        if handle is not None and handle is not self:
            close_fn = getattr(handle, "close", None)
            if callable(close_fn):
                close_fn()


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Descriptor binding a model name, task, backend, factory, and capabilities."""

    name: str
    backend: str
    factory: Callable[..., Any]
    task: str | None = None
    model_path: str | Path | None = None
    capabilities: ModelCapabilities | None = None
    description: str = ""
    version: str = ""
    tags: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    is_default: bool = False

    def __post_init__(self) -> None:
        normalized_name = self.name.strip().lower()
        if not normalized_name:
            raise ValueError("Model names cannot be empty.")
        normalized_backend = normalize_backend_name(self.backend)
        resolved_task = (
            self.task.strip().lower()
            if isinstance(self.task, str) and self.task.strip()
            else normalized_name
        )
        object.__setattr__(self, "name", normalized_name)
        object.__setattr__(self, "backend", normalized_backend)
        object.__setattr__(self, "task", resolved_task)
        object.__setattr__(self, "tags", tuple(str(tag) for tag in self.tags))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(slots=True)
class _BackendEntry:
    name: str
    factory: BackendFactory
    info: BackendCapabilities
    aliases: tuple[str, ...]


class BackendRegistry:
    """Registry of inference backend adapters and extensible backend placeholders."""

    def __init__(self) -> None:
        self._entries: dict[str, _BackendEntry] = {}
        self._aliases: dict[str, str] = {}

    @staticmethod
    def _normalize(name: str | BackendType) -> str:
        return normalize_backend_name(name)

    def resolve_name(self, name: str | BackendType) -> str:
        """Normalize a backend name and resolve any registered alias."""
        key = self._normalize(name)
        return self._aliases.get(key, key)

    def register(
        self,
        name: str | BackendType,
        factory: BackendFactory,
        *,
        info: BackendCapabilities | None = None,
        capabilities: BackendCapabilities | None = None,
        aliases: Sequence[str] | None = None,
        overwrite: bool = False,
        implemented: bool | None = None,
        is_placeholder: bool | None = None,
        available: bool | None = None,
        description: str | None = None,
        supported_tasks: Sequence[str] = (),
        supported_formats: Sequence[str] = (),
        supports_custom_models: bool | None = None,
        supports_local_files: bool | None = None,
        supports_remote: bool | None = None,
        supports_batch: bool | None = None,
        requires_model_path: bool | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Register a backend adapter or factory under ``name``."""
        if not callable(factory):
            raise TypeError("A backend factory must be callable.")

        key = self._normalize(name)
        existing = self._entries.get(key)
        is_replacing_placeholder = (
            existing is not None
            and existing.info.is_placeholder
            and not existing.info.implemented
        )
        if existing is not None and not overwrite and not is_replacing_placeholder:
            raise ValueError(f"A backend named '{key}' is already registered.")

        explicit_info = info if info is not None else capabilities
        factory_info = getattr(factory, "backend_info", None)
        base_info = explicit_info if explicit_info is not None else factory_info

        is_placeholder_factory = factory is PlaceholderBackend or (
            isinstance(factory, type) and issubclass(factory, PlaceholderBackend)
        )
        resolved_is_placeholder = (
            is_placeholder
            if is_placeholder is not None
            else (
                explicit_info.is_placeholder
                if explicit_info is not None
                else is_placeholder_factory
            )
        )
        is_concrete_factory = (
            not inspect.isabstract(factory) and not resolved_is_placeholder
        )
        inherits_abstract_or_foreign_info = (
            explicit_info is None
            and factory_info is not None
            and (
                factory_info.name != key
                or (isinstance(factory, type) and "backend_info" not in factory.__dict__)
            )
        )

        if implemented is not None:
            resolved_implemented = implemented
        elif resolved_is_placeholder:
            resolved_implemented = False
        elif explicit_info is not None:
            resolved_implemented = explicit_info.implemented
        elif is_replacing_placeholder or (
            is_concrete_factory and inherits_abstract_or_foreign_info
        ):
            resolved_implemented = True
        elif base_info is not None:
            resolved_implemented = base_info.implemented
        else:
            resolved_implemented = True

        if (
            is_replacing_placeholder
            and explicit_info is None
            and not is_placeholder_factory
            and implemented is None
            and is_placeholder is None
        ):
            resolved_implemented = True
            resolved_is_placeholder = False

        if available is not None:
            resolved_available = available
        elif explicit_info is not None:
            resolved_available = explicit_info.available
        elif is_replacing_placeholder or (
            is_concrete_factory and inherits_abstract_or_foreign_info
        ):
            resolved_available = resolved_implemented
        elif base_info is not None:
            resolved_available = base_info.available
        else:
            resolved_available = resolved_implemented

        if aliases is not None:
            raw_aliases: Sequence[str] = tuple(aliases)
        elif base_info is not None and base_info.name == key and base_info.aliases:
            raw_aliases = base_info.aliases
        elif existing is not None and explicit_info is None:
            raw_aliases = existing.aliases
        else:
            raw_aliases = ()
        normalized_aliases = tuple(
            dict.fromkeys(
                self._normalize(alias)
                for alias in raw_aliases
                if self._normalize(alias) != key
            )
        )

        # Remove stale aliases if overwriting.
        if existing is not None:
            for old_alias in existing.aliases:
                if self._aliases.get(old_alias) == key:
                    del self._aliases[old_alias]

        for alias in normalized_aliases:
            owner = self._aliases.get(alias)
            if owner is not None and owner != key and not overwrite:
                raise ValueError(
                    f"Backend alias '{alias}' is already assigned to '{owner}'."
                )

        merged_info = BackendCapabilities(
            name=key,
            available=resolved_available,
            implemented=resolved_implemented,
            is_placeholder=resolved_is_placeholder,
            supports_custom_models=(
                supports_custom_models
                if supports_custom_models is not None
                else (base_info.supports_custom_models if base_info is not None else False)
            ),
            supports_local_files=(
                supports_local_files
                if supports_local_files is not None
                else (base_info.supports_local_files if base_info is not None else True)
            ),
            supports_remote=(
                supports_remote
                if supports_remote is not None
                else (base_info.supports_remote if base_info is not None else False)
            ),
            supports_batch=(
                supports_batch
                if supports_batch is not None
                else (base_info.supports_batch if base_info is not None else False)
            ),
            requires_model_path=(
                requires_model_path
                if requires_model_path is not None
                else (base_info.requires_model_path if base_info is not None else False)
            ),
            supported_tasks=(
                tuple(supported_tasks)
                if supported_tasks
                else (base_info.supported_tasks if base_info is not None else ())
            ),
            supported_formats=(
                tuple(supported_formats)
                if supported_formats
                else (base_info.supported_formats if base_info is not None else ())
            ),
            aliases=normalized_aliases,
            description=(
                description
                if description is not None
                else (base_info.description if base_info is not None else "")
            ),
            metadata=(
                metadata
                if metadata is not None
                else (base_info.metadata if base_info is not None else {})
            ),
        )

        self._entries[key] = _BackendEntry(
            name=key,
            factory=factory,
            info=merged_info,
            aliases=normalized_aliases,
        )
        for alias in normalized_aliases:
            self._aliases[alias] = key

    def unregister(self, name: str | BackendType) -> None:
        """Remove a registered backend and its aliases."""
        key = self.resolve_name(name)
        entry = self._entries.pop(key)
        for alias in entry.aliases:
            if self._aliases.get(alias) == key:
                del self._aliases[alias]

    def get_factory(self, name: str | BackendType) -> BackendFactory:
        """Return the registered factory for ``name`` (or alias)."""
        key = self.resolve_name(name)
        return self._entries[key].factory

    def get_info(self, name: str | BackendType) -> BackendCapabilities:
        """Return descriptor metadata for ``name`` (or alias)."""
        key = self.resolve_name(name)
        return self._entries[key].info

    def get_capabilities(self, name: str | BackendType) -> BackendCapabilities:
        """Alias for :meth:`get_info`."""
        return self.get_info(name)

    def info(self, name: str | BackendType) -> BackendCapabilities:
        """Alias for :meth:`get_info`."""
        return self.get_info(name)

    def create(self, name: str | BackendType, /, *args: Any, **kwargs: Any) -> Any:
        """Instantiate a backend adapter registered under ``name`` (or alias)."""
        key = self.resolve_name(name)
        entry = self._entries.get(key)
        if entry is None:
            raise UnsupportedBackendError(
                str(name.value if isinstance(name, BackendType) else name),
                available_backends=self.available,
            )
        return entry.factory(*args, **kwargs)

    def has(self, name: object) -> bool:
        """Return ``True`` if ``name`` (or an alias) is registered."""
        return name in self

    @property
    def available(self) -> tuple[str, ...]:
        """All registered canonical backend names in deterministic order."""
        return tuple(sorted(self._entries))

    @property
    def implemented(self) -> tuple[str, ...]:
        """Canonical names of implemented (non-placeholder) backends."""
        return tuple(
            sorted(
                name
                for name, entry in self._entries.items()
                if entry.info.implemented and not entry.info.is_placeholder
            )
        )

    def list_backends(
        self, *, implemented_only: bool = False
    ) -> tuple[BackendCapabilities, ...]:
        """Return backend descriptors in deterministic order."""
        items = [
            entry.info
            for _name, entry in sorted(self._entries.items())
            if not implemented_only or (entry.info.implemented and not entry.info.is_placeholder)
        ]
        return tuple(items)

    def __contains__(self, name: object) -> bool:
        if isinstance(name, BackendType):
            key = name.value
        elif isinstance(name, str):
            key = name.strip().lower()
        else:
            return False
        if not key:
            return False
        return key in self._entries or key in self._aliases


def _make_placeholder_factory(
    registry: BackendRegistry,
    backend_name: str,
    description: str,
) -> BackendFactory:
    def _factory(
        model_path: str | Path | None = None,
        config: Any = None,
        *,
        task: str | None = None,
        **kwargs: Any,
    ) -> PlaceholderBackend:
        return PlaceholderBackend(
            model_path=model_path,
            config=config,
            backend_name=backend_name,
            task=task,
            reason=f"{description} Register an adapter via backend_registry.register('{backend_name}', ...).",
            available_backends=registry.implemented or registry.available,
            **kwargs,
        )

    return _factory


def create_default_backend_registry() -> BackendRegistry:
    """Create a :class:`BackendRegistry` populated with Custom and extensible future backend entries."""
    registry = BackendRegistry()
    registry.register(
        CUSTOM_BACKEND,
        CustomBackend,
        info=CustomBackend.backend_info,
    )

    placeholders: tuple[tuple[str, BackendCapabilities], ...] = (
        (
            ONNX_BACKEND,
            BackendCapabilities(
                name=ONNX_BACKEND,
                available=False,
                implemented=False,
                is_placeholder=True,
                supports_custom_models=True,
                supports_local_files=True,
                supports_batch=True,
                requires_model_path=True,
                supported_formats=(".onnx",),
                aliases=("onnxruntime", "ort"),
                description="Extensible ONNX Runtime backend placeholder (inherit BaseONNXBackend).",
            ),
        ),
        (
            PYTORCH_BACKEND,
            BackendCapabilities(
                name=PYTORCH_BACKEND,
                available=False,
                implemented=False,
                is_placeholder=True,
                supports_custom_models=True,
                supports_local_files=True,
                supports_batch=True,
                requires_model_path=True,
                supported_formats=(".pt", ".pth", ".torchscript"),
                aliases=("torch", "pt"),
                description="Extensible PyTorch backend placeholder (inherit BasePyTorchBackend).",
            ),
        ),
        (
            TFLITE_BACKEND,
            BackendCapabilities(
                name=TFLITE_BACKEND,
                available=False,
                implemented=False,
                is_placeholder=True,
                supports_custom_models=True,
                supports_local_files=True,
                requires_model_path=True,
                supported_formats=(".tflite",),
                aliases=("tensorflow_lite", "tf_lite"),
                description="Extensible TensorFlow Lite backend placeholder (inherit BaseTFLiteBackend).",
            ),
        ),
        (
            OPENVINO_BACKEND,
            BackendCapabilities(
                name=OPENVINO_BACKEND,
                available=False,
                implemented=False,
                is_placeholder=True,
                supports_custom_models=True,
                supports_local_files=True,
                supports_batch=True,
                requires_model_path=True,
                supported_formats=(".xml", ".bin"),
                aliases=("ov",),
                description="Extensible OpenVINO backend placeholder (inherit BaseOpenVINOBackend).",
            ),
        ),
        (
            REMOTE_BACKEND,
            BackendCapabilities(
                name=REMOTE_BACKEND,
                available=False,
                implemented=False,
                is_placeholder=True,
                supports_custom_models=True,
                supports_local_files=False,
                supports_remote=True,
                supports_batch=True,
                requires_model_path=False,
                aliases=("http", "grpc", "api"),
                description="Extensible remote inference backend placeholder (inherit BaseRemoteBackend).",
            ),
        ),
    )
    for backend_name, info in placeholders:
        registry.register(
            backend_name,
            _make_placeholder_factory(registry, backend_name, info.description),
            info=info,
            is_placeholder=True,
            implemented=False,
            available=False,
        )
    return registry


__all__ = [
    "CUSTOM_BACKEND",
    "MEDIAPIPE_BACKEND",
    "ONNX_BACKEND",
    "OPENVINO_BACKEND",
    "PYTORCH_BACKEND",
    "REMOTE_BACKEND",
    "TFLITE_BACKEND",
    "BackendCapabilities",
    "BackendFactory",
    "BackendInfo",
    "BackendProtocol",
    "BackendRegistry",
    "BaseBackend",
    "BaseONNXBackend",
    "BaseOpenVINOBackend",
    "BasePyTorchBackend",
    "BaseRemoteBackend",
    "BaseTFLiteBackend",
    "CustomBackend",
    "ModelSpec",
    "PlaceholderBackend",
    "create_default_backend_registry",
    "normalize_backend_name",
]
