"""Drawing style configuration for customizing visual output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union
from gestures.drawing.colors import resolve_color


@dataclass
class DrawingStyle:
    """Controls the visual appearance of all drawn elements.
    
    All color parameters accept either a BGR tuple (e.g. ``(0, 0, 255)``)
    or a string name (e.g. ``"red"``).
    
    Examples::
    
        # All red, minimal style
        style = DrawingStyle(
            landmark_color="red",
            connection_color="red",
            bbox_color="red",
        )
        
        # Colorful per-finger (default)
        style = DrawingStyle(colorful_connections=True)
        
        # Neon green hacker theme
        style = DrawingStyle(
            landmark_color="green",
            connection_color="green",
            bbox_color="green",
            annotation_color="green",
            landmark_radius=3,
            connection_thickness=1,
        )
    """
    
    # Landmark dots
    landmark_color: Union[tuple[int, int, int], str] = (224, 224, 224)
    landmark_radius: int = 5
    landmark_border_color: Union[tuple[int, int, int], str] = "black"
    
    # Connections (skeleton lines)
    connection_color: Union[tuple[int, int, int], str] = "white"
    connection_thickness: int = 2
    colorful_connections: bool = True  # If True, each finger gets a unique color
    
    # Per-finger colors (only used when colorful_connections=True)
    thumb_color: Union[tuple[int, int, int], str] = (48, 255, 255)    # Yellow
    index_color: Union[tuple[int, int, int], str] = (48, 160, 255)    # Orange
    middle_color: Union[tuple[int, int, int], str] = (48, 255, 48)    # Green
    ring_color: Union[tuple[int, int, int], str] = (192, 101, 21)     # Teal
    pinky_color: Union[tuple[int, int, int], str] = (255, 48, 48)     # Blue
    palm_color: Union[tuple[int, int, int], str] = (180, 180, 180)    # Gray
    
    # Bounding box
    bbox_color: Union[tuple[int, int, int], str] = (255, 0, 0)
    bbox_thickness: int = 2
    bbox_padding: int = 20
    
    # Annotation text
    annotation_color: Union[tuple[int, int, int], str] = "green"
    annotation_scale: float = 1.0
    annotation_thickness: int = 2
    
    def _resolve_all(self) -> None:
        """Resolves all string colors to BGR tuples (called internally)."""
        for attr in [
            'landmark_color', 'landmark_border_color',
            'connection_color',
            'thumb_color', 'index_color', 'middle_color', 
            'ring_color', 'pinky_color', 'palm_color',
            'bbox_color', 'annotation_color',
        ]:
            val = getattr(self, attr)
            if isinstance(val, str):
                setattr(self, attr, resolve_color(val))
    
    def __post_init__(self):
        self._resolve_all()


__all__ = ["DrawingStyle"]
