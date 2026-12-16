"""MediaPipe backend implementation for the universal backend registry."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import mediapipe as mp  # type: ignore[import-untyped]

from gestures.core.backend import (
    MEDIAPIPE_BACKEND,
    BackendCapabilities,
    BaseBackend,
)
from gestures.core.exceptions import ModelLoadError
from gestures.core.protocols import DetectorProtocol
from gestures.core.result import VisionResult
from gestures.core.types import Landmark
from gestures.models.loader import ModelAsset, ModelLoader
from gestures.models.mediapipe_detector import MediaPipeLandmarkerDetector

_DEFAULT_ASSET_LOADER = ModelLoader(
    Path(__file__).parent,
    assets=(
        ModelAsset("hand", "hand_landmarker.task"),
        ModelAsset("face", "face_landmarker.task"),
        ModelAsset("pose", "pose_landmarker.task"),
    ),
)


def _to_landmarks(raw_groups: Any) -> list[list[Landmark]]:
    groups: list[list[Landmark]] = []
    for group in raw_groups or ():
        groups.append(
            [
                Landmark(
                    x=float(getattr(lm, "x", 0.0)),
                    y=float(getattr(lm, "y", 0.0)),
                    z=float(getattr(lm, "z", 0.0)),
                )
                for lm in group
            ]
        )
    return groups


class MediaPipeBackend(BaseBackend):
    """Universal backend adapter wrapping MediaPipe Tasks vision landmarkers."""

    backend_name: str = MEDIAPIPE_BACKEND
    backend_info: ClassVar[BackendCapabilities] = BackendCapabilities(
        name=MEDIAPIPE_BACKEND,
        available=True,
        implemented=True,
        is_placeholder=False,
        supports_custom_models=False,
        supports_local_files=True,
        supports_remote=False,
        supports_batch=False,
        requires_model_path=False,
        supported_tasks=("hand", "face", "pose"),
        supported_formats=(".task",),
        aliases=("mp",),
        description="Default MediaPipe Tasks landmark detection backend.",
    )

    def __init__(
        self,
        model_path: str | Path | None = None,
        config: Any = None,
        *,
        task: str | None = "hand",
        detector: DetectorProtocol | None = None,
        landmarker_cls: Any = None,
        options_factory: Callable[[Any, Any], Any] | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_task = (task or "hand").strip().lower()
        super().__init__(
            model_path=model_path,
            config=config,
            task=resolved_task,
            **kwargs,
        )
        self._injected_detector = detector
        self._landmarker_cls = landmarker_cls
        self._options_factory = options_factory

    @property
    def raw(self) -> Any:
        """Underlying MediaPipe landmarker object, or ``None`` if unloaded/closed."""
        if self._closed or self._handle is None:
            return None
        return getattr(self._handle, "detector", self._handle)

    def _resolve_model_path(self) -> Path:
        if self.model_path is not None:
            return self.model_path
        task_name = self.task or "hand"
        return _DEFAULT_ASSET_LOADER.resolve(task_name)

    def _build_task_spec(self) -> tuple[Any, Callable[[Any, Any], Any], str]:
        if self._landmarker_cls is not None and self._options_factory is not None:
            return self._landmarker_cls, self._options_factory, "Task model file not found"

        vision = mp.tasks.vision
        task_name = self.task or "hand"
        confidence = float(
            self.kwargs.get(
                "min_detection_confidence",
                getattr(self.config, "confidence", 0.5),
            )
        )
        presence = float(self.kwargs.get("min_presence_confidence", 0.5))
        tracking = float(self.kwargs.get("min_tracking_confidence", 0.5))
        max_objects = int(getattr(self.config, "max_objects", 1))

        if task_name == "hand":
            num_hands = int(self.kwargs.get("num_hands", max_objects))
            return (
                vision.HandLandmarker,
                lambda base_options, running_mode: vision.HandLandmarkerOptions(
                    base_options=base_options,
                    running_mode=running_mode,
                    num_hands=num_hands,
                    min_hand_detection_confidence=confidence,
                    min_hand_presence_confidence=presence,
                    min_tracking_confidence=tracking,
                ),
                "Hand task file not found",
            )
        if task_name == "face":
            num_faces = int(self.kwargs.get("num_faces", max_objects))
            return (
                vision.FaceLandmarker,
                lambda base_options, running_mode: vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    running_mode=running_mode,
                    num_faces=num_faces,
                    min_face_detection_confidence=confidence,
                    min_face_presence_confidence=presence,
                    min_tracking_confidence=tracking,
                    output_face_blendshapes=True,
                ),
                "Face task file not found",
            )
        if task_name == "pose":
            num_poses = int(self.kwargs.get("num_poses", max_objects))
            return (
                vision.PoseLandmarker,
                lambda base_options, running_mode: vision.PoseLandmarkerOptions(
                    base_options=base_options,
                    running_mode=running_mode,
                    num_poses=num_poses,
                    min_pose_detection_confidence=confidence,
                    min_pose_presence_confidence=presence,
                    min_tracking_confidence=tracking,
                ),
                "Pose task file not found",
            )
        raise ModelLoadError(
            str(self.model_path or task_name),
            reason=f"Unsupported MediaPipe task '{task_name}'. Expected 'hand', 'face', or 'pose'.",
        )

    def _load_backend(self) -> Any:
        if self._injected_detector is not None:
            return self._injected_detector
        resolved_path = self._resolve_model_path()
        landmarker_cls, options_factory, missing_reason = self._build_task_spec()
        return MediaPipeLandmarkerDetector(
            resolved_path,
            landmarker_cls=landmarker_cls,
            options_factory=options_factory,
            missing_reason=missing_reason,
        )

    def _infer_backend(self, image: Any, **kwargs: Any) -> VisionResult:
        if image is None or self._handle is None:
            return VisionResult(detected=False, task=self.task)

        mp_image = kwargs.get("mp_image")
        raw_result = (
            self._handle.detect(image, mp_image=mp_image)
            if mp_image is not None
            else self._handle.detect(image)
        )
        if isinstance(raw_result, VisionResult):
            if raw_result.task is None:
                raw_result.task = self.task
            return raw_result

        task_name = self.task or "hand"
        if task_name == "hand":
            landmarks = _to_landmarks(getattr(raw_result, "hand_landmarks", None))
            handedness_raw = getattr(raw_result, "handedness", None) or ()
            handedness = [
                str(getattr(group[0], "category_name", "Unknown")) if group else "Unknown"
                for group in handedness_raw
            ]
            return VisionResult(
                detected=bool(landmarks),
                landmarks=landmarks or None,
                handedness=handedness or None,
                task="hand",
            )

        if task_name == "face":
            landmarks = _to_landmarks(getattr(raw_result, "face_landmarks", None))
            blendshapes_raw = getattr(raw_result, "face_blendshapes", None) or ()
            blendshapes = [
                {
                    str(getattr(cat, "category_name", "")): float(getattr(cat, "score", 0.0))
                    for cat in group
                }
                for group in blendshapes_raw
            ]
            return VisionResult(
                detected=bool(landmarks),
                landmarks=landmarks or None,
                blendshapes=blendshapes or None,
                task="face",
            )

        if task_name == "pose":
            landmarks = _to_landmarks(getattr(raw_result, "pose_landmarks", None))
            return VisionResult(
                detected=bool(landmarks),
                landmarks=landmarks or None,
                task="pose",
            )

        return VisionResult(detected=False, task=task_name)


__all__ = ["MediaPipeBackend"]
