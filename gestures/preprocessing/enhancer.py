"""Composite image enhancer combining noise reduction and lighting correction."""

from __future__ import annotations

from typing import Any
import numpy as np

from gestures.core.processors import BasePreprocessor, register_enhancer_factory
from gestures.preprocessing.lighting import LightingEnhancer
from gestures.preprocessing.noise import NoiseReducer


class ImageEnhancer(BasePreprocessor):
    """Unified preprocessor orchestrating noise reduction and lighting correction.

    Denoising is applied first to eliminate high-frequency sensor noise before
    contrast enhancement, preventing noise amplification. Lighting normalization
    (CLAHE, auto-gamma, or balanced) is applied subsequently to maximize landmark
    detection fidelity across challenging lighting conditions.

    Attributes:
        denoise: Whether to run noise reduction (default: True).
        lighting: Whether to run lighting enhancement (default: True).
        denoise_reducer: Underlying :class:`NoiseReducer` instance.
        lighting_enhancer: Underlying :class:`LightingEnhancer` instance.
    """

    def __init__(
        self,
        denoise: bool = True,
        lighting: bool = True,
        denoise_method: str = "bilateral",
        lighting_method: str = "clahe",
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
        gamma: float = 1.0,
        auto_gamma: bool = False,
        target_mean: float = 128.0,
        d: int = 5,
        sigma_color: float = 50.0,
        sigma_space: float = 50.0,
        kernel_size: tuple[int, int] = (5, 5),
        ksize: int = 3,
        clip_percentile: float = 1.0,
    ) -> None:
        self.denoise_enabled = denoise
        self.lighting_enabled = lighting

        self.noise_reducer = NoiseReducer(
            method=denoise_method,
            d=d,
            sigma_color=sigma_color,
            sigma_space=sigma_space,
            kernel_size=kernel_size,
            ksize=ksize,
        )

        self.lighting_enhancer = LightingEnhancer(
            method=lighting_method,
            clip_limit=clip_limit,
            tile_grid_size=tile_grid_size,
            gamma=gamma,
            auto_gamma=auto_gamma,
            target_mean=target_mean,
            clip_percentile=clip_percentile,
        )

    def process(self, image: Any) -> Any:
        """Run noise reduction followed by lighting correction on an image."""
        if not isinstance(image, np.ndarray) or image.size == 0:
            return image

        result = image
        if self.denoise_enabled:
            result = self.noise_reducer.process(result)

        if self.lighting_enabled:
            result = self.lighting_enhancer.process(result)

        return result


# Ergonomic alias
LightingAndNoiseReducer = ImageEnhancer

register_enhancer_factory(ImageEnhancer)

__all__ = ["ImageEnhancer", "LightingAndNoiseReducer"]
