"""Shared numerical helpers used across inference and training layers."""

from __future__ import annotations

from typing import Any

import numpy as np


def softmax(logits: Any, *, axis: int = -1) -> np.ndarray:
    """Compute a numerically stable softmax probability array along ``axis``."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - arr.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


__all__ = ["softmax"]
