"""Preprocessing module for lighting normalization and noise reduction."""

from gestures.preprocessing.lighting import (
    CLAHEEnhancer,
    GammaCorrector,
    LightingEnhancer,
    adjust_gamma,
    apply_clahe,
    auto_contrast,
    auto_gamma,
)
from gestures.preprocessing.noise import (
    NoiseReducer,
    reduce_noise_bilateral,
    reduce_noise_gaussian,
    reduce_noise_median,
)
from gestures.preprocessing.enhancer import (
    ImageEnhancer,
    LightingAndNoiseReducer,
)

__all__ = [
    # Lighting
    "apply_clahe",
    "adjust_gamma",
    "auto_gamma",
    "auto_contrast",
    "CLAHEEnhancer",
    "GammaCorrector",
    "LightingEnhancer",
    # Noise
    "reduce_noise_bilateral",
    "reduce_noise_gaussian",
    "reduce_noise_median",
    "NoiseReducer",
    # Combined
    "ImageEnhancer",
    "LightingAndNoiseReducer",
]
