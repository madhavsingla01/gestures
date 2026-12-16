"""Two-hand gesture detection and interaction utilities."""

from __future__ import annotations

from gestures.hand.hand_landmarks import HandLandmarks
from gestures.packs.base import GestureDefinition, GesturePack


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


def _coerce_hand_pair(hands: object) -> tuple[HandLandmarks, HandLandmarks] | None:
    if not isinstance(hands, (tuple, list)) or len(hands) != 2:
        return None
    h1, h2 = hands
    if not isinstance(h1, HandLandmarks):
        if isinstance(h1, (tuple, list)) and len(h1) >= 21:
            h1 = HandLandmarks(h1)
        else:
            return None
    if not isinstance(h2, HandLandmarks):
        if isinstance(h2, (tuple, list)) and len(h2) >= 21:
            h2 = HandLandmarks(h2)
        else:
            return None
    return (h1, h2)


def _prayer(hands, _fs=None) -> bool:
    pair = _coerce_hand_pair(hands)
    return are_two_hands_prayer(pair[0], pair[1]) if pair is not None else False


def _heart(hands, _fs=None) -> bool:
    pair = _coerce_hand_pair(hands)
    return are_two_hands_heart(pair[0], pair[1]) if pair is not None else False


def _framing(hands, _fs=None) -> bool:
    pair = _coerce_hand_pair(hands)
    return are_two_hands_framing(pair[0], pair[1]) if pair is not None else False


PRAYER = GestureDefinition(
    "TWO_HAND_PRAYER",
    _prayer,
    display_name="Two-Hand Prayer",
    category="two_hand",
    description="Both hands pressed together in prayer / namaste pose.",
)
HEART = GestureDefinition(
    "TWO_HAND_HEART",
    _heart,
    display_name="Two-Hand Heart",
    category="two_hand",
    description="Index and thumb tips from both hands touching to form a heart.",
)
FRAMING = GestureDefinition(
    "TWO_HAND_FRAMING",
    _framing,
    display_name="Two-Hand Framing",
    category="two_hand",
    description="Both hands forming an L-frame crop.",
)

pack = GesturePack("two_hand", [PRAYER, HEART, FRAMING])


__all__ = [
    "FRAMING",
    "HEART",
    "PRAYER",
    "are_two_hands_prayer",
    "are_two_hands_heart",
    "pack",
    "two_hand_distance",
    "two_hand_pinch_distance",
    "are_two_hands_framing",
]
