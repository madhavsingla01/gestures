"""Shared hand landmark geometry helpers and landmark index constants."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from gestures.core.geometry import angle_2d, distance_2d, distance_3d

if TYPE_CHECKING:
    from gestures.core.types import Landmark


# ═══════════════════════════════════════════════════════════════════
#  Distance / angle helpers
# ═══════════════════════════════════════════════════════════════════

def dist(p1: Landmark, p2: Landmark) -> float:
    """Euclidean distance between two landmarks (2D, ignoring z)."""
    return distance_2d(p1, p2)


def dist3d(p1: Landmark, p2: Landmark) -> float:
    """Euclidean distance between two landmarks (3D)."""
    if hasattr(p1, "distance_to"):
        return distance_3d(p1, p2)
    return math.hypot(p1.x - p2.x, p1.y - p2.y, p1.z - p2.z)


def angle(a: Landmark, b: Landmark, c: Landmark) -> float:
    """Angle at point *b* formed by segments b→a and b→c, in degrees."""
    return angle_2d(a, b, c)


# ═══════════════════════════════════════════════════════════════════
#  Finger state computation
# ═══════════════════════════════════════════════════════════════════

# Landmark indices (MediaPipe hand model convention)
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


def get_fingers_state(lm: list[Landmark]) -> list[bool]:
    """Return ``[Thumb, Index, Middle, Ring, Pinky]`` booleans.

    ``True`` means the finger is extended (open).
    """
    wrist = lm[WRIST]
    thumb_base = lm[THUMB_MCP]
    thumb_tip = lm[THUMB_TIP]
    pinky_base = lm[PINKY_MCP]

    fingers: list[bool] = []

    # Thumb: tip further from pinky base than its own base is
    fingers.append(dist(thumb_tip, pinky_base) > dist(thumb_base, pinky_base))

    # Other 4 fingers: tip further from wrist than PIP joint
    for tip_idx, pip_idx in [
        (INDEX_TIP, INDEX_PIP),
        (MIDDLE_TIP, MIDDLE_PIP),
        (RING_TIP, RING_PIP),
        (PINKY_TIP, PINKY_PIP),
    ]:
        fingers.append(dist(lm[tip_idx], wrist) > dist(lm[pip_idx], wrist))

    return fingers


def tips_touching(lm: list[Landmark], i: int, j: int, threshold: float = 0.07) -> bool:
    """Check if two landmark tips are close enough to be 'touching'."""
    return dist(lm[i], lm[j]) < threshold


def finger_pointing_direction(lm: list[Landmark], tip_idx: int, pip_idx: int) -> str:
    """Return the dominant direction a finger is pointing: up/down/left/right."""
    dx = lm[tip_idx].x - lm[pip_idx].x
    dy = lm[tip_idx].y - lm[pip_idx].y
    if abs(dx) > abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


__all__ = [
    "dist",
    "dist3d",
    "angle",
    "get_fingers_state",
    "tips_touching",
    "finger_pointing_direction",
    "WRIST",
    "THUMB_CMC",
    "THUMB_MCP",
    "THUMB_IP",
    "THUMB_TIP",
    "INDEX_MCP",
    "INDEX_PIP",
    "INDEX_DIP",
    "INDEX_TIP",
    "MIDDLE_MCP",
    "MIDDLE_PIP",
    "MIDDLE_DIP",
    "MIDDLE_TIP",
    "RING_MCP",
    "RING_PIP",
    "RING_DIP",
    "RING_TIP",
    "PINKY_MCP",
    "PINKY_PIP",
    "PINKY_DIP",
    "PINKY_TIP",
]
