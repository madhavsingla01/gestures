"""Internal array helpers for preprocessing modules."""

from __future__ import annotations

from collections.abc import Callable
import numpy as np


def apply_preserving_alpha(
    image: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply ``fn`` to BGR channels when ``image`` is 4-channel BGRA, preserving alpha."""
    if image.ndim == 3 and image.shape[2] == 4:
        bgr = image[:, :, :3]
        alpha = image[:, :, 3:]
        processed_bgr = fn(bgr)
        return np.concatenate((processed_bgr, alpha), axis=2)
    return fn(image)


__all__ = ["apply_preserving_alpha"]
