"""Core data types for the gestures library."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt


@dataclass(slots=True)
class Landmark:
    """A single 3D landmark point with normalized coordinates.

    Attributes:
        x: Normalized x coordinate (0.0 to 1.0).
        y: Normalized y coordinate (0.0 to 1.0).
        z: Depth coordinate (relative to the model's reference).
    """

    x: float
    y: float
    z: float = 0.0

    def distance_to(self, other: Landmark) -> float:
        """Calculates the 3D Euclidean distance to another landmark."""
        dx = self.x - other.x
        dy = self.y - other.y
        dz = self.z - other.z
        return sqrt(dx * dx + dy * dy + dz * dz)



@dataclass(slots=True)
class BBox:
    """Axis-aligned bounding box with normalized coordinates.

    Attributes:
        x_min: Left edge (0.0 to 1.0).
        y_min: Top edge (0.0 to 1.0).
        x_max: Right edge (0.0 to 1.0).
        y_max: Bottom edge (0.0 to 1.0).
    """

    x_min: float
    y_min: float
    x_max: float
    y_max: float


__all__ = ["Landmark", "BBox"]
