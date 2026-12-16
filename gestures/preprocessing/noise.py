"""Noise reduction and smoothing filters for vision pipelines."""

from __future__ import annotations

from typing import Any
import cv2
import numpy as np

from gestures.core.processors import BasePreprocessor
from gestures.preprocessing._utils import apply_preserving_alpha


def reduce_noise_bilateral(
    image: np.ndarray,
    d: int = 5,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
) -> np.ndarray:
    """Apply edge-preserving bilateral filtering to reduce noise while maintaining sharp hand contours.

    Bilateral filtering replaces pixel intensity with a weighted average of nearby pixels,
    where weights depend on both spatial distance and radiometric difference. This smooths
    background grain and skin noise without blurring finger boundaries.

    Args:
        image: Input image uint8 numpy array (BGR or grayscale).
        d: Diameter of each pixel neighborhood (default: 5). If non-positive, computed from sigma_space.
        sigma_color: Filter sigma in color space (default: 50.0). Larger values blend colors across wider ranges.
        sigma_space: Filter sigma in coordinate space (default: 50.0). Larger values blend pixels further away.

    Returns:
        Denoised image.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        return image

    return apply_preserving_alpha(
        image,
        lambda img: cv2.bilateralFilter(img, int(d), float(sigma_color), float(sigma_space)),
    )


def reduce_noise_gaussian(
    image: np.ndarray,
    kernel_size: tuple[int, int] = (5, 5),
    sigma_x: float = 1.0,
    sigma_y: float = 0.0,
) -> np.ndarray:
    """Apply Gaussian blur for fast high-frequency sensor noise attenuation.

    Args:
        image: Input image uint8 numpy array.
        kernel_size: (width, height) tuple of positive odd integers.
        sigma_x: Gaussian kernel standard deviation in X direction (default: 1.0).
        sigma_y: Gaussian kernel standard deviation in Y direction (default: 0.0 -> matches sigma_x).

    Returns:
        Smoothed image.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        return image

    kx, ky = kernel_size
    # Ensure kernel dimensions are positive odd integers
    kx = max(1, kx if kx % 2 != 0 else kx + 1)
    ky = max(1, ky if ky % 2 != 0 else ky + 1)

    return apply_preserving_alpha(
        image,
        lambda img: cv2.GaussianBlur(img, (kx, ky), float(sigma_x), sigmaY=float(sigma_y)),
    )


def reduce_noise_median(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Apply median filtering to eliminate impulse (salt-and-pepper) camera noise.

    Args:
        image: Input image uint8 numpy array.
        ksize: Aperture linear size, must be an odd integer greater than 1 (default: 3).

    Returns:
        Filtered image.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        return image

    k = max(3, ksize if ksize % 2 != 0 else ksize + 1)
    return apply_preserving_alpha(image, lambda img: cv2.medianBlur(img, k))


class NoiseReducer(BasePreprocessor):
    """Composable noise reduction preprocessor.

    Supported methods:
        - "bilateral": Edge-preserving smoothing (recommended for hand and pose detection).
        - "gaussian": Fast standard Gaussian blurring.
        - "median": Salt-and-pepper impulse noise removal.
    """

    def __init__(
        self,
        method: str = "bilateral",
        d: int = 5,
        sigma_color: float = 50.0,
        sigma_space: float = 50.0,
        kernel_size: tuple[int, int] = (5, 5),
        sigma_x: float = 1.0,
        ksize: int = 3,
    ) -> None:
        self.method = method.lower()
        self.d = d
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space
        self.kernel_size = kernel_size
        self.sigma_x = sigma_x
        self.ksize = ksize

    def process(self, image: Any) -> Any:
        if not isinstance(image, np.ndarray) or image.size == 0:
            return image

        if self.method == "bilateral":
            return reduce_noise_bilateral(
                image,
                d=self.d,
                sigma_color=self.sigma_color,
                sigma_space=self.sigma_space,
            )

        if self.method == "gaussian":
            return reduce_noise_gaussian(
                image,
                kernel_size=self.kernel_size,
                sigma_x=self.sigma_x,
            )

        if self.method == "median":
            return reduce_noise_median(image, ksize=self.ksize)

        # Fallback to bilateral
        return reduce_noise_bilateral(image, d=self.d, sigma_color=self.sigma_color, sigma_space=self.sigma_space)


__all__ = [
    "reduce_noise_bilateral",
    "reduce_noise_gaussian",
    "reduce_noise_median",
    "NoiseReducer",
]
