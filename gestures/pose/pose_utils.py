"""Pose-model geometry helpers."""

from __future__ import annotations

from gestures.core.types import BBox, Landmark


def calculate_bbox(landmarks: list[Landmark]) -> BBox:
    """Return the normalized axis-aligned box enclosing landmarks."""
    return BBox(
        x_min=min(point.x for point in landmarks),
        y_min=min(point.y for point in landmarks),
        x_max=max(point.x for point in landmarks),
        y_max=max(point.y for point in landmarks),
    )
