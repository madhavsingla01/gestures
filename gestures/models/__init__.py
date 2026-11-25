"""Bundled model assets for the gestures library.

Models are shipped inside the package so that users can get started
without downloading anything manually.  If a user provides a custom
``model_path``, it takes priority over the bundled version.
"""

from __future__ import annotations

from pathlib import Path

from gestures.models.loader import ModelAsset, ModelLoader

_MODELS_DIR = Path(__file__).parent
_LOADER = ModelLoader(
    _MODELS_DIR,
    assets=(
        ModelAsset("hand", "hand_landmarker.task"),
        ModelAsset("face", "face_landmarker.task"),
        ModelAsset("pose", "pose_landmarker.task"),
    ),
)


def get_model_path(filename: str) -> Path:
    """Resolve the path to a bundled model file.

    Args:
        filename: Name of the model file (e.g. ``"hand_landmarker.task"``).

    Returns:
        Absolute path to the bundled model file.

    Raises:
        ModelLoadError: If the model file doesn't exist in the bundle.
    """
    return _LOADER.path_for_filename(filename)


def get_model_loader() -> ModelLoader:
    """Return the package's shared model-asset resolver."""
    return _LOADER


# ── Pre-defined bundled model paths ──────────────────────────────
HAND_LANDMARKER: Path = _LOADER.resolve("hand")
FACE_LANDMARKER: Path = _LOADER.resolve("face")
POSE_LANDMARKER: Path = _LOADER.resolve("pose")

__all__ = [
    "HAND_LANDMARKER",
    "FACE_LANDMARKER",
    "POSE_LANDMARKER",
    "ModelAsset",
    "ModelLoader",
    "get_model_loader",
    "get_model_path",
]
