"""The default registry of usable Gestures model and backend factories."""

from __future__ import annotations

from gestures.core.backend import (
    MEDIAPIPE_BACKEND,
    BackendCapabilities,
    BackendRegistry,
    ModelSpec,
    create_default_backend_registry,
)
from gestures.core.base_model import BaseVisionModel
from gestures.core.capabilities import ModelCapabilities
from gestures.core.custom_model import CustomModel
from gestures.core.model_registry import ModelRegistry
from gestures.face.face_model import FaceModel
from gestures.hand.hand_model import HandModel
from gestures.models.backends import MediaPipeBackend
from gestures.pose.pose_model import PoseModel


backend_registry = create_default_backend_registry()
backend_registry.register(
    MEDIAPIPE_BACKEND,
    MediaPipeBackend,
    info=MediaPipeBackend.backend_info,
    aliases=("mp",),
    overwrite=True,
)

model_registry = ModelRegistry(backend_registry=backend_registry)
model_registry.register(
    "hand",
    HandModel,
    backend=MEDIAPIPE_BACKEND,
    task="hand",
    capabilities=ModelCapabilities(
        task="hand",
        landmarks=True,
        tracking=True,
        gestures=True,
        temporal=True,
        multi_object=True,
        annotation=True,
    ),
    default=True,
    description="Default MediaPipe hand landmark and gesture recognition model.",
)
model_registry.register(
    "face",
    FaceModel,
    backend=MEDIAPIPE_BACKEND,
    task="face",
    capabilities=ModelCapabilities(
        task="face",
        landmarks=True,
        tracking=True,
        gestures=True,
        temporal=False,
        multi_object=True,
        annotation=True,
    ),
    default=True,
    description="Default MediaPipe face mesh and expression recognition model.",
)
model_registry.register(
    "pose",
    PoseModel,
    backend=MEDIAPIPE_BACKEND,
    task="pose",
    capabilities=ModelCapabilities(
        task="pose",
        landmarks=True,
        tracking=True,
        gestures=True,
        temporal=False,
        multi_object=True,
        annotation=True,
    ),
    default=True,
    description="Default MediaPipe full-body pose and action recognition model.",
)
BaseVisionModel.register_registry(model_registry)
BaseVisionModel.register_backend_model_factory(CustomModel)

__all__ = [
    "BackendCapabilities",
    "BackendRegistry",
    "ModelRegistry",
    "ModelSpec",
    "backend_registry",
    "model_registry",
]
