"""High-level, low-ceremony API for the common single-model workflow."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

from gestures.core.config import VisionConfig
from gestures.core.events import GestureState
from gestures.input.camera import Camera
from gestures.input.image import Image
from gestures.input.video import Video
from gestures.pipeline.pipeline import VisionPipeline
from gestures.registry import model_registry


class _VisionRunner:
    """Binds a source to a Vision instance without hiding the source object."""

    def __init__(self, source: Camera | Video | Image, vision: Vision) -> None:
        self.source = source
        self.vision = vision

    def run(self, **kwargs: Any) -> None:
        """Run the source through this vision pipeline."""
        self.source.run(process_fn=self.vision.process_frame, **kwargs)


class Vision:
    """Convenient facade over models, pipelines, event handlers, and inputs.

    Advanced applications may still instantiate and compose ``HandModel`` and
    ``VisionPipeline`` directly. This class deliberately exposes its pipeline
    and models for that escape hatch.
    """

    def __init__(self, models: dict[str, Any] | None = None, *, buffer_size: int = 60) -> None:
        self.pipeline = VisionPipeline(models=models, buffer_size=buffer_size)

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
        **model_kwargs: Any,
    ) -> Vision:
        """Create a ready-to-run hand pipeline with useful interactive defaults."""
        if packs is not None and gesture_pack is not None:
            raise ValueError("Pass either packs or gesture_pack, not both.")
        selected_pack = gesture_pack if gesture_pack is not None else packs
        if config is None:
            config = VisionConfig(
                landmark=landmarks,
                gesture=selected_pack is not None or classifier is not None or temporal_classifier is not None,
                annotations=annotations,
                tracking=True if tracking is None else tracking,
                lighting_correction=bool(lighting_correction or enhance_image),
                noise_reduction=bool(noise_reduction or enhance_image),
                enhance_image=bool(enhance_image),
            )
        else:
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
            if updates:
                config = replace(config, **updates)

        hand_model = model_registry.create(
            "hand",
            config=config,
            gesture_pack=selected_pack,
            classifier=classifier,
            temporal_classifier=temporal_classifier,
            **model_kwargs,
        )
        return cls({"hand": hand_model})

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
        **model_kwargs: Any,
    ) -> Vision:
        """Create a ready-to-run face pipeline with useful interactive defaults."""
        if config is None:
            config = VisionConfig(
                landmark=landmarks,
                gesture=expressions,
                annotations=annotations,
                tracking=True if tracking is None else tracking,
                lighting_correction=bool(lighting_correction or enhance_image),
                noise_reduction=bool(noise_reduction or enhance_image),
                enhance_image=bool(enhance_image),
            )
        else:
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
            if updates:
                config = replace(config, **updates)

        face_model = model_registry.create(
            "face",
            config=config,
            enabled_expressions=enabled_expressions,
            **model_kwargs,
        )
        return cls({"face": face_model})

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
        **model_kwargs: Any,
    ) -> Vision:
        """Create a ready-to-run pose pipeline with useful interactive defaults."""
        if config is None:
            config = VisionConfig(
                landmark=landmarks,
                gesture=actions,
                annotations=annotations,
                tracking=True if tracking is None else tracking,
                lighting_correction=bool(lighting_correction or enhance_image),
                noise_reduction=bool(noise_reduction or enhance_image),
                enhance_image=bool(enhance_image),
            )
        else:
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
            if updates:
                config = replace(config, **updates)

        pose_model = model_registry.create(
            "pose",
            config=config,
            enabled_actions=enabled_actions,
            **model_kwargs,
        )
        return cls({"pose": pose_model})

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
        return self.pipeline.process(image_or_frame)

    def process_frame(self, image_or_frame: Any) -> Any:
        """Return an annotated image for a frame."""
        return self.pipeline.process_frame(image_or_frame)

    def camera(self, **kwargs: Any) -> _VisionRunner:
        """Create a camera runner bound to this pipeline."""
        return _VisionRunner(Camera(**kwargs), self)

    def video(self, filepath: str, **kwargs: Any) -> _VisionRunner:
        """Create a video-file runner bound to this pipeline."""
        return _VisionRunner(Video(filepath, **kwargs), self)

    def image(self, filepath: str) -> _VisionRunner:
        """Create an image runner bound to this pipeline."""
        return _VisionRunner(Image(filepath), self)


__all__ = ["Vision"]
