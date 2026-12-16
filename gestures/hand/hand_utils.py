"""Utility functions for hand processing."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from gestures.core.geometry import calculate_bbox as _calculate_bbox
from gestures.core.types import BBox

if TYPE_CHECKING:
    from gestures.core.types import Landmark


def calculate_bbox(hand_landmarks: Iterable[Landmark]) -> BBox:
    """Calculates the normalized bounding box for a single hand's landmarks.

    Returns a ``BBox`` dataclass with normalized coordinates.
    """
    return _calculate_bbox(hand_landmarks)


__all__ = ["calculate_bbox"]
