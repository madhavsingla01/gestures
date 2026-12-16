"""Pose-model geometry helpers."""

from __future__ import annotations

from collections.abc import Iterable

from gestures.core.geometry import calculate_bbox as _calculate_bbox
from gestures.core.types import BBox, Landmark


def calculate_bbox(landmarks: Iterable[Landmark]) -> BBox:
    """Return the normalized axis-aligned box enclosing landmarks."""
    return _calculate_bbox(landmarks)


__all__ = ["calculate_bbox"]
