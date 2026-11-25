"""Unit tests for the GesturePack system (hand, face, pose, two-hand)."""

from __future__ import annotations

from gestures.packs import GestureDefinition, GesturePack, asl, face, mudras, numbers, pose, static
from gestures.packs.hand.two_hand import (
    are_two_hands_framing,
    are_two_hands_heart,
    are_two_hands_prayer,
    two_hand_distance,
)
from gestures.core.types import Landmark
from gestures.hand.hand_landmarks import HandLandmarks


def _hand_at(x: float = 0.5, y: float = 0.5) -> HandLandmarks:
    return HandLandmarks(Landmark(x, y, 0.0) for _ in range(21))


def test_built_in_packs_exist_and_non_empty():
    assert len(static.pack) > 0
    assert len(numbers.pack) == 10
    assert len(asl.pack) > 0
    assert len(mudras.pack) > 0
    assert len(face.pack) > 0
    assert len(pose.pack) > 0


def test_pack_addition_and_lookup():
    p1 = GesturePack("p1", [GestureDefinition("G1", lambda _lm, _fs: True)])
    p2 = GesturePack("p2", [GestureDefinition("G2", lambda _lm, _fs: False)])
    combined = p1 + p2

    assert len(combined) == 2
    assert "G1" in combined
    assert "G2" in combined
    assert combined.get("G1") is not None
    assert combined.get("NON_EXISTENT") is None


def test_two_hand_interactions():
    h1 = _hand_at(0.48, 0.5)
    h2 = _hand_at(0.52, 0.5)

    assert are_two_hands_prayer(h1, h2, threshold=0.1)
    assert are_two_hands_heart(h1, h2, threshold=0.1)
    assert two_hand_distance(h1, h2) < 0.1
