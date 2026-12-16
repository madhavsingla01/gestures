"""High-level, low-ceremony API for the common single-model workflow."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import cv2
import numpy as np

from gestures.core.backend import BackendProtocol
from gestures.core.base_model import BaseVisionModel
from gestures.core.config import VisionConfig
from gestures.core.custom_model import CustomModel
from gestures.core.enums import BackendType
from gestures.core.events import GestureState
from gestures.core.frame import Frame
from gestures.input import (
    AsyncFrameCapture,
    BaseInput,
    BatchVideoProcessor,
    Camera,
    FrameReplay,
    HTTPStream,
    IPCamera,
    Image,
    ImageDirectory,
    MultiCamera,
    NetworkStream,
    RTSPStream,
    ScreenCapture,
    SyncedFrameBundle,
    SyntheticInput,
    Video,
)
from gestures.pipeline.pipeline import VisionPipeline
from gestures.registry import model_registry

if TYPE_CHECKING:
    from gestures.core.model_registry import ModelRegistry


def _build_vision_config(
    *,
    config: VisionConfig | None,
    landmarks: bool,
    gesture: bool,
    annotations: bool,
    tracking: bool | None,
    lighting_correction: bool | None,
    noise_reduction: bool | None,
    enhance_image: bool | None,
) -> VisionConfig:
    """Create or clone a :class:`VisionConfig` with facade overrides applied."""
    if config is None:
        return VisionConfig(
            landmark=landmarks,
            gesture=gesture,
            annotations=annotations,
            tracking=True if tracking is None else tracking,
            lighting_correction=bool(lighting_correction or enhance_image),
            noise_reduction=bool(noise_reduction or enhance_image),
            enhance_image=bool(enhance_image),
        )

    updates: dict[str, Any] = {}
    if tracking is not None:
        updates["tracking"] = tracking
    if lighting_correction is not None:
        updates["lighting_correction"] = lighting_correction
    if noise_reduction is not None:
        updates["noise_reduction"] = noise_reduction
    if enhance_image is not None:
        updates["enhance_image"] = enhance_image
        if enhance_image:
            updates["lighting_correction"] = True
            updates["noise_reduction"] = True
    return replace(config, **updates)


class _VisionRunner:
    """Binds a source to a Vision instance without hiding the source object."""

    def __init__(self, source: BaseInput, vision: Vision) -> None:
        self.source = source
        self.vision = vision

    @staticmethod
    def _to_bgr_image(image: Any) -> np.ndarray | None:
        if not isinstance(image, np.ndarray):
            return None
        if (
            image.ndim < 2
            or image.size == 0
            or image.shape[0] <= 0
            or image.shape[1] <= 0
        ):
            return None
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3:
            channels = image.shape[2]
            if channels == 3:
                return image
            if channels == 1:
                return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if channels == 4:
                return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return None

    def _process_multi_camera_payload(self, payload: Any) -> np.ndarray | None:
        frames_map: Any = (
            payload.frames if isinstance(payload, SyncedFrameBundle) else payload
        )
        if not isinstance(frames_map, Mapping):
            output = self.vision.process_frame(payload)
            return output.image if isinstance(output, Frame) else output

        processed_images: list[np.ndarray] = []
        for name in sorted(frames_map.keys()):
            item = frames_map[name]
            if item is None:
                continue
            raw_img = item.image if isinstance(item, Frame) else item
            if (
                not isinstance(raw_img, np.ndarray)
                or raw_img.ndim < 2
                or raw_img.size == 0
                or raw_img.shape[0] <= 0
                or raw_img.shape[1] <= 0
            ):
                continue
            processed = self.vision.process_frame(item)
            out_img = processed.image if isinstance(processed, Frame) else processed
            bgr_img = self._to_bgr_image(out_img)
            if bgr_img is not None:
                processed_images.append(bgr_img)

        if not processed_images:
            return None
        if len(processed_images) == 1:
            return processed_images[0]

        target_h = processed_images[0].shape[0]
        resized: list[np.ndarray] = []
        for img in processed_images:
            h, w = img.shape[:2]
            if h != target_h and h > 0:
                new_w = max(1, int(round(w * (target_h / h))))
                resized.append(cv2.resize(img, (new_w, target_h)))
            else:
                resized.append(img)
        return np.hstack(resized)

    def run(self, **kwargs: Any) -> None:
        """Run the source through this vision pipeline."""
        if isinstance(self.source, MultiCamera):
            self.source.run(process_fn=self._process_multi_camera_payload, **kwargs)
            return
        self.source.run(process_fn=self.vision.process_frame, **kwargs)


class Vision:
    """Convenient facade over models, pipelines, event handlers, and inputs.

    Advanced applications may still instantiate and compose ``HandModel`` and
    ``VisionPipeline`` directly. This class deliberately exposes its pipeline
    and models for that escape hatch.
    """

    def __init__(self, models: dict[str, Any] | None = None, *, buffer_size: int = 60) -> None:
        self.pipeline = VisionPipeline(models=models, buffer_size=buffer_size)
        self._closed = False

    @classmethod
    def _from_task(
        cls,
        task: str,
        *,
        registry: ModelRegistry | None = None,
        config: VisionConfig,
        backend: str | BackendType | BackendProtocol | None = None,
        **kwargs: Any,
    ) -> Vision:
        active_registry = registry if registry is not None else model_registry
        effective_backend = (
            backend if backend is not None else getattr(config, "backend", None)
        )
        if isinstance(effective_backend, BackendProtocol):
            model: Any = CustomModel(
                task=task,
                backend=effective_backend,
                backend_registry=getattr(active_registry, "backends", None),
                config=config,
                **kwargs,
            )
        elif effective_backend is None:
            model = active_registry.create(task, config=config, **kwargs)
        else:
            model = active_registry.create(
                task,
                config=config,
                backend=effective_backend,
                **kwargs,
            )
        return cls({task: model})

    @classmethod
    def load(
        cls,
        task: str,
        *,
        backend: str | BackendType | BackendProtocol | None = None,
        config: VisionConfig | None = None,
        model_path: str | Path | None = None,
        registry: ModelRegistry | None = None,
        **kwargs: Any,
    ) -> Vision:
        """Create a :class:`Vision` facade for any registered task or backend."""
        active_registry = registry if registry is not None else model_registry
        resolved_config = config if config is not None else VisionConfig()
        model = BaseVisionModel.load(
            task,
            model_path=model_path,
            config=resolved_config,
            registry=active_registry,
            backend=backend,
            **kwargs,
        )
        return cls({task: model})

    @classmethod
    def custom(
        cls,
        *,
        task: str = "custom",
        config: VisionConfig | None = None,
        model_path: str | Path | None = None,
        backend: str | BackendType | BackendProtocol | None = None,
        registry: ModelRegistry | None = None,
        model: Any = None,
        loader: Callable[..., Any] | None = None,
        infer_fn: Callable[..., Any] | None = None,
        predict_fn: Callable[..., Any] | None = None,
        normalizer: Callable[[Any], Any] | None = None,
        output_adapter: Callable[[Any], Any] | None = None,
        close_fn: Callable[..., Any] | None = None,
        capabilities: Any = None,
        get_bbox_fn: Callable[..., Any] | None = None,
        get_gesture_fn: Callable[..., Any] | None = None,
        draw_fn: Callable[..., Any] | None = None,
        renderer: Any = None,
        validate_model_path: bool = False,
        **kwargs: Any,
    ) -> Vision:
        """Create a :class:`Vision` facade wrapping a user-defined model or custom backend."""
        resolved_config = config if config is not None else VisionConfig()
        active_registry = registry if registry is not None else model_registry

        if isinstance(model, BaseVisionModel):
            return cls({task: model})
        if isinstance(model, type) and issubclass(model, BaseVisionModel):
            instance = model(model_path=model_path, config=resolved_config, **kwargs)
            return cls({task: instance})

        custom_model = CustomModel(
            model_path=model_path,
            config=resolved_config,
            task=task,
            backend=backend if backend is not None else getattr(resolved_config, "backend", None),
            backend_registry=getattr(active_registry, "backends", None),
            model=model,
            loader=loader,
            infer_fn=infer_fn,
            predict_fn=predict_fn,
            normalizer=normalizer,
            output_adapter=output_adapter,
            close_fn=close_fn,
            capabilities=capabilities,
            get_bbox_fn=get_bbox_fn,
            get_gesture_fn=get_gesture_fn,
            draw_fn=draw_fn,
            renderer=renderer,
            validate_model_path=validate_model_path,
            **kwargs,
        )
        return cls({task: custom_model})

    @classmethod
    def hand(
        cls,
        *,
        packs: Any = None,
        gesture_pack: Any = None,
        classifier: Any = None,
        temporal_classifier: Any = None,
        config: VisionConfig | None = None,
        tracking: bool | None = None,
        lighting_correction: bool | None = None,
        noise_reduction: bool | None = None,
        enhance_image: bool | None = None,
        landmarks: bool = True,
        annotations: bool = True,
        registry: ModelRegistry | None = None,
        backend: str | BackendType | BackendProtocol | None = None,
        **model_kwargs: Any,
    ) -> Vision:
        """Create a ready-to-run hand pipeline with useful interactive defaults."""
        if packs is not None and gesture_pack is not None:
            raise ValueError("Pass either packs or gesture_pack, not both.")
        selected_pack = gesture_pack if gesture_pack is not None else packs
        resolved_config = _build_vision_config(
            config=config,
            landmarks=landmarks,
            gesture=selected_pack is not None or classifier is not None or temporal_classifier is not None,
            annotations=annotations,
            tracking=tracking,
            lighting_correction=lighting_correction,
            noise_reduction=noise_reduction,
            enhance_image=enhance_image,
        )
        return cls._from_task(
            "hand",
            registry=registry,
            config=resolved_config,
            backend=backend,
            gesture_pack=selected_pack,
            classifier=classifier,
            temporal_classifier=temporal_classifier,
            **model_kwargs,
        )

    @classmethod
    def face(
        cls,
        *,
        config: VisionConfig | None = None,
        expressions: bool = True,
        tracking: bool | None = None,
        lighting_correction: bool | None = None,
        noise_reduction: bool | None = None,
        enhance_image: bool | None = None,
        landmarks: bool = True,
        annotations: bool = True,
        enabled_expressions: Any = None,
        registry: ModelRegistry | None = None,
        backend: str | BackendType | BackendProtocol | None = None,
        **model_kwargs: Any,
    ) -> Vision:
        """Create a ready-to-run face pipeline with useful interactive defaults."""
        resolved_config = _build_vision_config(
            config=config,
            landmarks=landmarks,
            gesture=expressions,
            annotations=annotations,
            tracking=tracking,
            lighting_correction=lighting_correction,
            noise_reduction=noise_reduction,
            enhance_image=enhance_image,
        )
        return cls._from_task(
            "face",
            registry=registry,
            config=resolved_config,
            backend=backend,
            enabled_expressions=enabled_expressions,
            **model_kwargs,
        )

    @classmethod
    def pose(
        cls,
        *,
        config: VisionConfig | None = None,
        actions: bool = True,
        tracking: bool | None = None,
        lighting_correction: bool | None = None,
        noise_reduction: bool | None = None,
        enhance_image: bool | None = None,
        landmarks: bool = True,
        annotations: bool = True,
        enabled_actions: Any = None,
        registry: ModelRegistry | None = None,
        backend: str | BackendType | BackendProtocol | None = None,
        **model_kwargs: Any,
    ) -> Vision:
        """Create a ready-to-run pose pipeline with useful interactive defaults."""
        resolved_config = _build_vision_config(
            config=config,
            landmarks=landmarks,
            gesture=actions,
            annotations=annotations,
            tracking=tracking,
            lighting_correction=lighting_correction,
            noise_reduction=noise_reduction,
            enhance_image=enhance_image,
        )
        return cls._from_task(
            "pose",
            registry=registry,
            config=resolved_config,
            backend=backend,
            enabled_actions=enabled_actions,
            **model_kwargs,
        )

    @property
    def models(self) -> dict[str, Any]:
        """The pipeline's named model instances."""
        return self.pipeline.models

    def model(self, name: str | None = None) -> Any:
        """Return a configured model for advanced customization."""
        if name is None:
            if "hand" in self.models:
                name = "hand"
            elif "face" in self.models:
                name = "face"
            elif "pose" in self.models:
                name = "pose"
            elif self.models:
                name = next(iter(self.models))
            else:
                name = "hand"
        return self.models[name]

    def on(
        self,
        gesture_name: Any,
        state: GestureState,
        callback: Callable[[Any], None],
        *,
        model: str | None = None,
    ) -> Vision:
        """Subscribe to a gesture/expression lifecycle transition and return ``self``."""
        target_model = self.model(model)
        event_source = getattr(target_model, "events", None)
        if event_source is None:
            raise TypeError("Model does not expose gesture events.")
        name_str = gesture_name.name if hasattr(gesture_name, "name") else str(gesture_name)
        event_source.on(name_str, state, callback)
        return self

    def on_any(
        self,
        state: GestureState,
        callback: Callable[[Any], None],
        *,
        model: str | None = None,
    ) -> Vision:
        """Subscribe to a lifecycle transition for every gesture/expression."""
        target_model = self.model(model)
        event_source = getattr(target_model, "events", None)
        if event_source is None:
            raise TypeError("Model does not expose gesture events.")
        event_source.on_any(state, callback)
        return self

    def process(self, image_or_frame: Any) -> dict[str, Any]:
        """Return normalized results for a frame."""
        if getattr(self, "_closed", False):
            raise RuntimeError("Cannot process with a closed Vision facade.")
        return self.pipeline.process(image_or_frame)

    def process_frame(self, image_or_frame: Any) -> Any:
        """Return an annotated image for a frame."""
        if getattr(self, "_closed", False):
            raise RuntimeError("Cannot process with a closed Vision facade.")
        return self.pipeline.process_frame(image_or_frame)

    def close(self) -> None:
        """Close the underlying pipeline and release model resources idempotently."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        close_fn = getattr(self.pipeline, "close", None)
        if callable(close_fn):
            close_fn()

    def __enter__(self) -> Vision:
        if getattr(self, "_closed", False):
            raise RuntimeError("Cannot enter a closed Vision facade.")
        return self

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None:
        _ = (_exc_type, _exc_value, _traceback)
        self.close()

    def camera(self, **kwargs: Any) -> _VisionRunner:
        """Create a camera runner bound to this pipeline."""
        return _VisionRunner(Camera(**kwargs), self)

    def multi_camera(self, cameras: Any = None, **kwargs: Any) -> _VisionRunner:
        """Create a multi-camera runner bound to this pipeline."""
        return _VisionRunner(MultiCamera(cameras, **kwargs), self)

    def stream(self, url: str, **kwargs: Any) -> _VisionRunner:
        """Create a network video stream runner (RTSP/IP/HTTP) bound to this pipeline."""
        return _VisionRunner(NetworkStream(url, **kwargs), self)

    def rtsp(self, url: str, **kwargs: Any) -> _VisionRunner:
        """Create an RTSP stream runner bound to this pipeline."""
        return _VisionRunner(RTSPStream(url, **kwargs), self)

    def http_stream(self, url: str, **kwargs: Any) -> _VisionRunner:
        """Create an HTTP video stream runner bound to this pipeline."""
        return _VisionRunner(HTTPStream(url, **kwargs), self)

    def ip_camera(self, url: str, **kwargs: Any) -> _VisionRunner:
        """Create an IP camera runner bound to this pipeline."""
        return _VisionRunner(IPCamera(url, **kwargs), self)

    def screen(self, region: tuple[int, int, int, int] | None = None, **kwargs: Any) -> _VisionRunner:
        """Create a screen capture runner bound to this pipeline."""
        return _VisionRunner(ScreenCapture(region=region, **kwargs), self)

    def image_directory(self, directory: str | Path, **kwargs: Any) -> _VisionRunner:
        """Create an image-directory batch runner bound to this pipeline."""
        return _VisionRunner(ImageDirectory(directory, **kwargs), self)

    def batch_videos(self, sources: Any, **kwargs: Any) -> _VisionRunner:
        """Create a multi-video batch runner bound to this pipeline."""
        return _VisionRunner(BatchVideoProcessor(sources, **kwargs), self)

    def replay(self, input_path: str | Path, **kwargs: Any) -> _VisionRunner:
        """Create a recorded-frame replay runner bound to this pipeline."""
        return _VisionRunner(FrameReplay(input_path, **kwargs), self)

    def synthetic(self, **kwargs: Any) -> _VisionRunner:
        """Create a synthetic frame generator runner bound to this pipeline."""
        return _VisionRunner(SyntheticInput(**kwargs), self)

    def async_capture(self, input_source: BaseInput, **kwargs: Any) -> _VisionRunner:
        """Create an asynchronous capture runner wrapping ``input_source``."""
        if not isinstance(input_source, BaseInput):
            raise TypeError("input_source must be an instance of BaseInput.")
        return _VisionRunner(AsyncFrameCapture(input_source, **kwargs), self)

    def source(self, input_source: BaseInput) -> _VisionRunner:
        """Bind any custom or pre-configured :class:`BaseInput` to this pipeline."""
        if not isinstance(input_source, BaseInput):
            raise TypeError("input_source must be an instance of BaseInput.")
        return _VisionRunner(input_source, self)

    def video(self, filepath: str | os.PathLike[str], **kwargs: Any) -> _VisionRunner:
        """Create a video-file runner bound to this pipeline."""
        return _VisionRunner(Video(filepath, **kwargs), self)

    def image(self, filepath: str | os.PathLike[str]) -> _VisionRunner:
        """Create an image runner bound to this pipeline."""
        return _VisionRunner(Image(filepath), self)


__all__ = ["Vision"]
