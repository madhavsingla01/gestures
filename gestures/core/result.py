"""Result container for vision model output."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class VisionResult:
    """Self-contained result from a vision model.

    All data is normalized and backend-agnostic — no raw framework
    objects are stored.  Downstream code (drawing, gesture classification)
    operates purely on these fields.

    Attributes:
        detected: Whether any objects were detected.
        landmarks: Per-object landmark lists.  Each element is a list of
                   ``Landmark`` dataclasses (e.g. 21 landmarks per hand).
        bbox: Per-object bounding boxes as ``BBox`` dataclasses.
        gesture: Per-object gesture classifications (enum values).
        handedness: Per-object handedness labels (e.g. ``"Left"``, ``"Right"``).
        confidence: Per-object detection confidence scores.
        track_ids: Consistent ID for each object across frames.
        image: Annotated output image (numpy array), populated by ``draw()``.
        task: Semantic task name, populated by the model processing pipeline.
    """

    detected: bool = False
    landmarks: list | None = field(default=None)
    bbox: list | None = field(default=None)
    gesture: list | None = field(default=None)
    handedness: list[str] | None = field(default=None)
    confidence: list[float] | None = field(default=None)
    features: list | None = field(default=None)
    blendshapes: list[dict[str, float]] | None = field(default=None)
    track_ids: list[int] | None = field(default=None)
    image: Any | None = field(default=None, repr=False)
    task: str | None = None
