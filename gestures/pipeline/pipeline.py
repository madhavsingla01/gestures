"""Multi-model vision processing pipeline."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Union

import numpy as np

from gestures.core.base_model import BaseVisionModel, ModelRegistryProtocol
from gestures.core.config import VisionConfig
from gestures.core.frame import Frame
from gestures.core.frame_buffer import FrameBuffer
from gestures.core.logger import get_logger
from gestures.core.processors import Processor, apply_processors
from gestures.core.result import VisionResult

logger = get_logger(__name__)


def _infer_model_without_draw(
    model: Any,
    input_image: np.ndarray,
) -> tuple[VisionResult, np.ndarray]:
    """Run model inference once without invoking ``model.draw()`` when safe."""
    model_cls = type(model)
    instance_dict = getattr(model, "__dict__", {})
    is_standard_base_model = (
        isinstance(model, BaseVisionModel)
        and model_cls.process is BaseVisionModel.process
        and model_cls.infer is BaseVisionModel.infer
        and "process" not in instance_dict
        and "infer" not in instance_dict
    )
    if is_standard_base_model:
        return model.infer_without_draw(input_image)

    process_fn = getattr(model, "process", None)
    infer_fn = getattr(model, "infer", None)
    if (
        isinstance(model, BaseVisionModel)
        and (model_cls.infer is not BaseVisionModel.infer or "infer" in instance_dict)
        and callable(infer_fn)
    ):
        return infer_fn(input_image), input_image
    if callable(process_fn):
        return process_fn(input_image), input_image
    if callable(infer_fn):
        return infer_fn(input_image), input_image
    raise TypeError(f"Model {model!r} must implement process() or infer().")


class VisionPipeline:
    """Orchestrates multiple vision models over a single frame.

    Each model independently detects, processes, and draws its
    annotations. The pipeline chains them sequentially so that
    multiple model outputs can be overlaid on the same image.

    Automatically maintains a FrameBuffer for temporal gesture support.
    Supports global preprocessing (lighting correction, noise reduction).
    """

    def __init__(
        self,
        models: dict[str, Any] | None = None,
        buffer_size: int = 60,
        preprocessors: Sequence[Processor[Any, Any] | Callable[[Any], Any]] | None = None,
        enhance_image: bool = False,
        lighting: bool = False,
        denoise: bool = False,
        *,
        buffer: FrameBuffer | None = None,
    ) -> None:
        """
        Args:
            models: A dictionary of initialized VisionModel objects.
                    Example: ``{"hand": hand_model, "face": face_model}``
            buffer_size: Max frames to keep in the buffer (default 60 = ~2s at 30fps).
            preprocessors: Optional sequence of frame-level preprocessors.
            enhance_image: Shortcut to enable both lighting and noise preprocessing pipeline-wide.
            lighting: Whether to apply CLAHE/lighting enhancement pipeline-wide.
            denoise: Whether to apply edge-preserving noise reduction pipeline-wide.
            buffer: Optional pre-constructed :class:`FrameBuffer` instance.
        """
        self.models: dict[str, Any] = models if models is not None else {}
        self.buffer = buffer if buffer is not None else FrameBuffer(max_size=buffer_size)
        self._frame_count = 0
        self._closed = False

        active_preprocessors = list(preprocessors or ())
        if enhance_image or lighting or denoise:
            from gestures.preprocessing.enhancer import ImageEnhancer

            active_preprocessors.insert(
                0,
                ImageEnhancer(
                    denoise=denoise or enhance_image,
                    lighting=lighting or enhance_image,
                ),
            )
        self.preprocessors = tuple(active_preprocessors)
        logger.info(f"VisionPipeline initialized with models: {list(self.models.keys())}")

    @classmethod
    def from_registry(
        cls,
        tasks: Sequence[str] | Mapping[str, Any],
        *,
        config: VisionConfig | None = None,
        registry: ModelRegistryProtocol | None = None,
        backend: Any = None,
        buffer_size: int = 60,
        preprocessors: Sequence[Processor[Any, Any] | Callable[[Any], Any]] | None = None,
        enhance_image: bool = False,
        lighting: bool = False,
        denoise: bool = False,
        **model_kwargs: Any,
    ) -> VisionPipeline:
        """Construct a :class:`VisionPipeline` by loading registered tasks/backends."""
        resolved_config = config if config is not None else VisionConfig()
        task_backends: list[tuple[str, Any]]
        if isinstance(tasks, Mapping):
            task_backends = [(str(task), task_backend) for task, task_backend in tasks.items()]
        else:
            task_backends = [(str(task), backend) for task in tasks]

        models: dict[str, Any] = {}
        try:
            for task_name, task_backend in task_backends:
                models[task_name] = BaseVisionModel.load(
                    task_name,
                    config=resolved_config,
                    registry=registry,
                    backend=task_backend,
                    **model_kwargs,
                )
        except Exception:
            for loaded in models.values():
                close_fn = getattr(loaded, "close", None)
                if callable(close_fn):
                    close_fn()
            raise

        return cls(
            models=models,
            buffer_size=buffer_size,
            preprocessors=preprocessors,
            enhance_image=enhance_image,
            lighting=lighting,
            denoise=denoise,
        )

    def _to_frame(self, image_or_frame: Union[np.ndarray, Frame]) -> Frame:
        """Convert raw numpy array to Frame if needed (backwards compatible)."""
        if isinstance(image_or_frame, Frame):
            return image_or_frame
        return Frame.from_image(image_or_frame, source="pipeline", frame_id=self._frame_count)

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        """Apply pipeline-level preprocessors if configured."""
        if not self.preprocessors:
            return image
        return apply_processors(image, self.preprocessors)

    def process(self, image_or_frame: Union[np.ndarray, Frame]) -> dict[str, VisionResult]:
        """Returns the raw VisionResult objects for data processing.

        Accepts either a raw numpy array (backwards compatible) or a Frame object.
        """
        if getattr(self, "_closed", False):
            raise RuntimeError("Cannot process with a closed vision pipeline.")

        frame = self._to_frame(image_or_frame)
        self._frame_count += 1
        self.buffer.push(frame)

        input_image = self._prepare_image(frame.image)
        results: dict[str, VisionResult] = {}
        for name, model in self.models.items():
            process_fn = getattr(model, "process", None)
            if callable(process_fn):
                results[name] = process_fn(input_image)
            else:
                infer_fn = getattr(model, "infer", None)
                if not callable(infer_fn):
                    raise TypeError(f"Model {model!r} must implement process() or infer().")
                results[name] = infer_fn(input_image)
        return results

    def process_frame(self, image_or_frame: Union[np.ndarray, Frame]) -> np.ndarray:
        """
        Passes the frame through all models in the pipeline.
        Inference is performed cleanly across all models on the pristine input,
        and annotations are drawn sequentially without contaminating detector inputs.
        Designed to be passed directly to Camera.run().
        """
        if getattr(self, "_closed", False):
            raise RuntimeError("Cannot process with a closed vision pipeline.")

        frame = self._to_frame(image_or_frame)
        self._frame_count += 1
        self.buffer.push(frame)

        input_image = self._prepare_image(frame.image)
        results: dict[str, VisionResult] = {}
        draw_targets: list[np.ndarray] = []
        for name, model in self.models.items():
            result, draw_target = _infer_model_without_draw(model, input_image)
            results[name] = result
            draw_targets.append(draw_target)

        base_canvas = draw_targets[0] if len(draw_targets) == 1 else input_image
        output = base_canvas.copy() if hasattr(base_canvas, "copy") else np.copy(base_canvas)
        return self.draw(output, results, copy=False)

    def draw(self, frame: np.ndarray, results: dict[str, VisionResult], copy: bool = False) -> np.ndarray:
        """Draws the results from all models onto the frame.

        Args:
            frame: Target canvas for drawings.
            results: Dictionary of VisionResult by model name.
            copy: If True, operates on a copy; if False, draws in-place for performance.
        """
        canvas = frame.copy() if copy else frame
        for name, model in self.models.items():
            if name in results:
                draw_fn = getattr(model, "draw", None)
                if not callable(draw_fn):
                    continue
                try:
                    canvas = draw_fn(canvas, results[name], copy=False)
                except TypeError:
                    canvas = draw_fn(canvas, results[name])
        return canvas

    def close(self) -> None:
        """Close all pipeline models and clear buffered frames idempotently."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        seen_ids: set[int] = set()
        first_error: Exception | None = None
        try:
            for model in self.models.values():
                model_id = id(model)
                if model_id in seen_ids:
                    continue
                seen_ids.add(model_id)
                close_fn = getattr(model, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception as exc:
                        if first_error is None:
                            first_error = exc
        finally:
            clear_fn = getattr(self.buffer, "clear", None)
            if callable(clear_fn):
                clear_fn()
        if first_error is not None:
            raise first_error

    def __enter__(self) -> VisionPipeline:
        if getattr(self, "_closed", False):
            raise RuntimeError("Cannot enter a closed vision pipeline.")
        return self

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None:
        _ = (_exc_type, _exc_value, _traceback)
        self.close()


__all__ = ["VisionPipeline"]
