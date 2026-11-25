"""Two-hand gesture detection and interaction utilities."""

from __future__ import annotations

import math
from typing import Sequence
from gestures.core.types import Landmark
from gestures.hand.hand_landmarks import HandLandmarks


def are_two_hands_prayer(h1: HandLandmarks, h2: HandLandmarks, threshold: float = 0.12) -> bool:
    """Return True if both hands are pressed together in a prayer / namaste pose."""
    wrist_dist = h1.wrist.distance_to(h2.wrist)
    middle_tip_dist = h1.middle_tip.distance_to(h2.middle_tip)
    index_tip_dist = h1.index_tip.distance_to(h2.index_tip)
    return wrist_dist < threshold and middle_tip_dist < threshold and index_tip_dist < threshold


def are_two_hands_heart(h1: HandLandmarks, h2: HandLandmarks, threshold: float = 0.10) -> bool:
    """Return True if two hands form a heart gesture (index tips and thumb tips touching)."""
    index_dist = h1.index_tip.distance_to(h2.index_tip)
    thumb_dist = h1.thumb_tip.distance_to(h2.thumb_tip)
    return index_dist < threshold and thumb_dist < threshold


def two_hand_distance(h1: HandLandmarks, h2: HandLandmarks) -> float:
    """Calculates the Euclidean distance between the wrists of two hands."""
    return h1.wrist.distance_to(h2.wrist)


def two_hand_pinch_distance(h1: HandLandmarks, h2: HandLandmarks) -> float:
    """Calculates the distance between the index tips of two hands (useful for pinch-to-zoom)."""
    return h1.index_tip.distance_to(h2.index_tip)


def are_two_hands_framing(h1: HandLandmarks, h2: HandLandmarks, threshold: float = 0.15) -> bool:
    """Return True if hands form an L-frame (director/photographer crop framing)."""
    # In framing, h1 thumb tip is near h2 index tip or vice versa
    d1 = h1.thumb_tip.distance_to(h2.index_tip)
    d2 = h2.thumb_tip.distance_to(h1.index_tip)
    return (d1 < threshold or d2 < threshold) and not are_two_hands_prayer(h1, h2)
