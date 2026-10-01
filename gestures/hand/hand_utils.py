"""Utility functions for hand processing."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gestures.core.types import BBox

if TYPE_CHECKING:
    from gestures.core.types import Landmark


def calculate_bbox(hand_landmarks: list[Landmark]) -> BBox:
    """Calculates the normalized bounding box for a single hand's landmarks.

    Returns a ``BBox`` dataclass with normalized coordinates.
    """
    x_min, y_min = float('inf'), float('inf')
    x_max, y_max = float('-inf'), float('-inf')

    for point in hand_landmarks:
        if point.x < x_min:
            x_min = point.x
        if point.x > x_max:
            x_max = point.x
        if point.y < y_min:
            y_min = point.y
        if point.y > y_max:
            y_max = point.y

    return BBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)
