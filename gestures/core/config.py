"""Configuration dataclass for vision models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VisionConfig:
    """Configuration for controlling vision model behavior.

    Attributes:
        landmark: Whether to extract and draw landmarks.
        connections: Whether to draw connections between landmarks.
        bbox: Whether to compute and draw bounding boxes.
        gesture: Whether to run gesture classification.
        annotations: Whether to draw text annotations (gesture labels, etc.).
        tracking: Whether to enable object tracking across frames.
        confidence: Minimum detection confidence threshold (0.0 to 1.0).
        max_objects: Maximum number of objects to detect per frame.
    """

    landmark: bool = False
    connections: bool = True
    bbox: bool = False
    gesture: bool = False
    annotations: bool = False
    tracking: bool = False
    confidence: float = 0.5
    max_objects: int = 1
