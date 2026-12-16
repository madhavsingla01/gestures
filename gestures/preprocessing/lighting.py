"""Lighting enhancement and adaptive exposure correction for vision pipelines."""

from __future__ import annotations

import math
from typing import Any
import cv2
import numpy as np

from gestures.core.processors import BasePreprocessor
from gestures.preprocessing._utils import apply_preserving_alpha


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local contrast using Contrast Limited Adaptive Histogram Equalization (CLAHE).

    For color images (BGR), CLAHE is applied exclusively to the luminance (L) channel
    in the LAB color space, preserving natural skin tones and avoiding color artifacts.
    For grayscale images, it is applied directly.

    Args:
        image: Input image (BGR or grayscale uint8 numpy array).
        clip_limit: Threshold for contrast limiting. Higher values increase contrast.
        tile_grid_size: Size of the grid for local histogram equalization (default: 8x8).

    Returns:
        Contrast-enhanced image of the same shape and type.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        return image

    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)

    def _clahe_bgr_or_gray(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            return clahe.apply(img)
        if img.ndim == 3 and img.shape[2] == 3:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            cl = clahe.apply(l_channel)
            merged = cv2.merge((cl, a_channel, b_channel))
            return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        return img

    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (3, 4)):
        return apply_preserving_alpha(image, _clahe_bgr_or_gray)

    return image


def adjust_gamma(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Adjust exposure/brightness non-linearly using a fast gamma lookup table.

    A gamma > 1.0 brightens underexposed/dark images, while gamma < 1.0
    darkens overexposed/washed-out images.

    Args:
        image: Input image uint8 numpy array.
        gamma: Positive gamma factor (default: 1.0, neutral).

    Returns:
        Gamma-corrected image.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        return image

    if gamma <= 0:
        raise ValueError(f"Gamma must be greater than 0, got {gamma}.")

    if abs(gamma - 1.0) < 1e-4:
        return image.copy()

    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
    result = apply_preserving_alpha(image, lambda img: cv2.LUT(img, table))
    if image.ndim == 3 and image.shape[2] == 1 and result.ndim == 2:
        return result[:, :, np.newaxis]
    return result


def auto_gamma(
    image: np.ndarray,
    target_mean: float = 128.0,
    min_gamma: float = 0.5,
    max_gamma: float = 2.5,
) -> np.ndarray:
    """Automatically calculate and apply gamma correction to center image luminance.

    Computes the average luminance from the L channel in LAB color space (or grayscale)
    and estimates the optimal gamma factor to shift mean luminance toward `target_mean`.

    Args:
        image: Input image uint8 numpy array.
        target_mean: Desired average luminance (0 to 255, default: 128.0).
        min_gamma: Minimum allowable gamma clamp (prevents excessive darkening).
        max_gamma: Maximum allowable gamma clamp (prevents excessive noise blowout).

    Returns:
        Luminance-normalized image.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        return image

    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        mean_lum = float(np.mean(image))
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        bgr = np.ascontiguousarray(image[:, :, :3])
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        mean_lum = float(np.mean(lab[:, :, 0]))
    else:
        return image

    # Clamp mean to avoid log(0) or infinite ratios
    mean_lum = max(1.0, min(254.0, mean_lum))
    target_mean = max(1.0, min(254.0, float(target_mean)))

    denom = math.log(target_mean / 255.0)
    numer = math.log(mean_lum / 255.0)

    if abs(denom) < 1e-6:
        gamma = 1.0
    else:
        gamma = numer / denom

    gamma = max(min_gamma, min(max_gamma, gamma))
    return adjust_gamma(image, gamma)


def auto_contrast(image: np.ndarray, clip_percentile: float = 1.0) -> np.ndarray:
    """Linearly stretch dynamic range using percentile clipping.

    Percentile clipping avoids extreme outliers (hot pixels or dead pixels)
    ruining the histogram stretch.

    Args:
        image: Input image uint8 numpy array.
        clip_percentile: Low/high percentile to clip before stretching (default: 1.0%).

    Returns:
        Contrast-stretched image.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        return image

    clip_percentile = max(0.0, min(49.0, float(clip_percentile)))

    def _stretch_channel(channel: np.ndarray) -> np.ndarray:
        p_low = float(np.percentile(channel, clip_percentile))
        p_high = float(np.percentile(channel, 100.0 - clip_percentile))
        if p_high <= p_low:
            return channel.copy()
        stretched = (channel.astype(np.float32) - p_low) * (255.0 / (p_high - p_low))
        return np.clip(stretched, 0, 255).astype(np.uint8)

    def _stretch_image(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            return _stretch_channel(img)
        if img.ndim == 3 and img.shape[2] == 3:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_stretched = _stretch_channel(l_ch)
            merged = cv2.merge((l_stretched, a_ch, b_ch))
            return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        return img

    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (3, 4)):
        return apply_preserving_alpha(image, _stretch_image)

    return image


class CLAHEEnhancer(BasePreprocessor):
    """Preprocessor that applies Contrast Limited Adaptive Histogram Equalization."""

    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
    ) -> None:
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def process(self, image: Any) -> Any:
        if not isinstance(image, np.ndarray):
            return image
        return apply_clahe(image, clip_limit=self.clip_limit, tile_grid_size=self.tile_grid_size)


class GammaCorrector(BasePreprocessor):
    """Preprocessor that applies static or auto gamma correction."""

    def __init__(
        self,
        gamma: float = 1.0,
        auto: bool = False,
        target_mean: float = 128.0,
    ) -> None:
        self.gamma = gamma
        self.auto = auto
        self.target_mean = target_mean

    def process(self, image: Any) -> Any:
        if not isinstance(image, np.ndarray):
            return image
        if self.auto:
            return auto_gamma(image, target_mean=self.target_mean)
        return adjust_gamma(image, gamma=self.gamma)


class LightingEnhancer(BasePreprocessor):
    """Composable lighting preprocessor supporting CLAHE, auto-gamma, and balanced modes.

    Methods:
        - "clahe": Contrast-limited adaptive histogram equalization on luminance.
        - "gamma": Static gamma correction.
        - "auto_gamma": Automatically adapts gamma to hit target scene brightness.
        - "balanced": Auto-gamma exposure normalization followed by CLAHE contrast enhancement.
    """

    def __init__(
        self,
        method: str = "clahe",
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
        gamma: float = 1.0,
        auto_gamma: bool = False,
        target_mean: float = 128.0,
        clip_percentile: float = 1.0,
    ) -> None:
        self.method = method.lower()
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.gamma = gamma
        self.auto_gamma_enabled = auto_gamma
        self.target_mean = target_mean
        self.clip_percentile = clip_percentile

    def process(self, image: Any) -> Any:
        if not isinstance(image, np.ndarray) or image.size == 0:
            return image

        result = image
        if self.method == "clahe":
            if self.auto_gamma_enabled:
                result = auto_gamma(result, target_mean=self.target_mean)
            return apply_clahe(result, clip_limit=self.clip_limit, tile_grid_size=self.tile_grid_size)

        if self.method == "gamma":
            return adjust_gamma(result, gamma=self.gamma)

        if self.method == "auto_gamma":
            return auto_gamma(result, target_mean=self.target_mean)

        if self.method == "contrast":
            return auto_contrast(result, clip_percentile=self.clip_percentile)

        if self.method in ("balanced", "auto"):
            # Auto-gamma exposure normalization first, then CLAHE for sharp details
            normalized = auto_gamma(result, target_mean=self.target_mean)
            return apply_clahe(normalized, clip_limit=self.clip_limit, tile_grid_size=self.tile_grid_size)

        # Fallback to standard CLAHE
        return apply_clahe(result, clip_limit=self.clip_limit, tile_grid_size=self.tile_grid_size)


__all__ = [
    "apply_clahe",
    "adjust_gamma",
    "auto_gamma",
    "auto_contrast",
    "CLAHEEnhancer",
    "GammaCorrector",
    "LightingEnhancer",
]
