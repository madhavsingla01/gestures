"""Reference ONNX Runtime backend subclassing ``BaseONNXBackend``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from gestures.core.backend import BackendCapabilities, BaseONNXBackend
from gestures.core.exceptions import UnsupportedBackendError
from gestures.core.result import VisionResult
from gestures.plugins import PluginManifest

SessionFactory = Callable[[str, Sequence[str], Any], Any]


class ONNXReferenceBackend(BaseONNXBackend):
    """Concrete reference implementation of :class:`BaseONNXBackend`.

    Accepts an injectable ``session_factory`` for deterministic offline testing.
    When omitted, imports ``onnxruntime`` lazily during :meth:`load`.
    """

    backend_name: str = "onnx_reference"
    backend_info: ClassVar[BackendCapabilities] = BackendCapabilities(
        name="onnx_reference",
        available=True,
        implemented=True,
        is_placeholder=False,
        supports_custom_models=True,
        supports_local_files=True,
        supports_batch=True,
        requires_model_path=True,
        supported_formats=(".onnx",),
        aliases=("onnx_ref",),
        description="Reference ONNX Runtime backend plugin with injectable session factory.",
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
        session_factory: SessionFactory | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model_path=model_path,
            config=config,
            task=task,
            providers=providers,
            session_options=session_options,
            input_name=input_name,
            output_names=output_names,
            **kwargs,
        )
        self._session_factory = session_factory
        self._session: Any = None

    def _load_backend(self) -> Any:
        if not self.model_path:
            raise ValueError("ONNXReferenceBackend requires model_path to be set.")
        if self._session_factory is not None:
            session = self._session_factory(str(self.model_path), self.providers, self.session_options)
        else:
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]
            except ImportError as exc:
                raise UnsupportedBackendError(
                    "onnx_reference",
                    reason="Install optional dependency 'onnxruntime>=1.16' to run live ONNX models.",
                ) from exc
            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=self.session_options,
                providers=list(self.providers),
            )
        self._session = session
        if self.input_name is None and hasattr(session, "get_inputs"):
            inputs = session.get_inputs()
            if inputs:
                self.input_name = str(inputs[0].name)
        return session

    def prepare_inputs(self, image: Any, **kwargs: Any) -> dict[str, Any]:
        _ = kwargs
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 3:
            # HWC uint8/float -> NCHW float32 in [0, 1]
            arr = arr.transpose(2, 0, 1)[None, ...]
        if arr.max(initial=0.0) > 1.0:
            arr = arr / 255.0
        key = self.input_name or "input"
        return {key: arr}

    def parse_outputs(self, raw_outputs: Any, **kwargs: Any) -> VisionResult:
        _ = kwargs
        if not raw_outputs:
            return VisionResult(detected=False, task=self.task)
        scores = np.asarray(raw_outputs[0], dtype=np.float64).reshape(-1)
        if scores.size == 0:
            return VisionResult(detected=False, task=self.task)
        best_conf = float(scores.max())
        return VisionResult(
            detected=best_conf > 0.0,
            confidence=[best_conf],
            task=self.task,
        )

    def _infer_backend(self, image: Any, **kwargs: Any) -> VisionResult:
        if self._session is None:
            raise RuntimeError("ONNXReferenceBackend session is not loaded.")
        feed = self.prepare_inputs(image, **kwargs)
        raw_outputs = self._session.run(list(self.output_names) if self.output_names else None, feed)
        return self.parse_outputs(raw_outputs, **kwargs)

    def _close_backend(self, handle: Any) -> None:
        _ = handle
        self._session = None


PLUGIN_MANIFEST = PluginManifest(
    name="onnx_reference",
    version="0.1.0",
    extension_point="backend",
    min_gestures_version="0.1.0",
    license="MIT",
    author="Gestures Contributors",
    capabilities=("onnx", "custom_models"),
    trusted_in_process=True,
    description="Reference ONNX Runtime backend subclassing BaseONNXBackend.",
)


def create_plugin() -> tuple[PluginManifest, Callable[[], ONNXReferenceBackend]]:
    """Entry-point hook registered under ``[project.entry-points."gestures.plugins"]``."""
    return PLUGIN_MANIFEST, ONNXReferenceBackend


__all__ = ["ONNXReferenceBackend", "PLUGIN_MANIFEST", "SessionFactory", "create_plugin"]
