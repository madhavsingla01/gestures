"""The default registry of usable Gestures model factories."""

from __future__ import annotations

from gestures.core.model_registry import ModelRegistry
from gestures.face.face_model import FaceModel
from gestures.hand.hand_model import HandModel
from gestures.pose.pose_model import PoseModel


model_registry = ModelRegistry()
model_registry.register("hand", HandModel)
model_registry.register("face", FaceModel)
model_registry.register("pose", PoseModel)

__all__ = ["ModelRegistry", "model_registry"]
