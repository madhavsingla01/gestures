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
        lighting_correction: Whether to enable adaptive lighting / CLAHE exposure enhancement.
        noise_reduction: Whether to apply edge-preserving denoising.
        enhance_image: Shortcut to enable both lighting correction and noise reduction.
        clahe_clip_limit: Contrast limiting threshold for CLAHE (default: 2.0).
        auto_gamma: Whether to automatically normalize average scene luminance.
        denoise_method: Filtering method for noise reduction ('bilateral', 'gaussian', 'median').
        draw_on_enhanced: Whether to render visualizations onto the enhanced image rather than the raw camera frame.
        backend: Optional default inference backend identifier (e.g., ``"mediapipe"`` or ``"custom"``).
    """

    landmark: bool = False
    connections: bool = True
    bbox: bool = False
    gesture: bool = False
    annotations: bool = False
    tracking: bool = False
    confidence: float = 0.5
    max_objects: int = 1
    lighting_correction: bool = False
    noise_reduction: bool = False
    enhance_image: bool = False
    clahe_clip_limit: float = 2.0
    auto_gamma: bool = False
    denoise_method: str = "bilateral"
    draw_on_enhanced: bool = False
    backend: str | None = None


__all__ = ["VisionConfig"]
