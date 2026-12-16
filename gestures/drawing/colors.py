"""Color palette definitions and resolution helpers."""

from __future__ import annotations

from typing import Union

# Common colors mapped to BGR tuples for OpenCV
COLORS: dict[str, tuple[int, int, int]] = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
    "yellow": (0, 255, 255),
    "cyan": (255, 255, 0),
    "magenta": (255, 0, 255),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "gray": (128, 128, 128),
    "orange": (0, 165, 255),
    "purple": (128, 0, 128),
}


def resolve_color(color: Union[tuple[int, int, int], str]) -> tuple[int, int, int]:
    """Converts a string color name to a BGR tuple, or returns the tuple as-is."""
    if isinstance(color, str):
        color_lower = color.lower()
        if color_lower in COLORS:
            return COLORS[color_lower]
        return (255, 255, 255)  # default to white if not found
    return color


__all__ = ["COLORS", "resolve_color"]
