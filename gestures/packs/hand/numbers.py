"""Number gestures 0–9 (single-hand finger counting)."""

from __future__ import annotations

from gestures.hand.hand_gesture import (
    is_call_me,
    is_closed_fist,
    is_four,
    is_open_hand,
    is_peace_sign,
    is_pinch,
    is_pointing,
    is_three,
)
from gestures.packs.base import GestureDefinition, GesturePack


# ── Detection functions (unique to number counting) ──────────────

def _seven(lm, fs):
    """Thumb + index + middle."""
    return fs == [True, True, True, False, False]


def _eight(lm, fs):
    """Thumb + index + middle + ring."""
    return fs == [True, True, True, True, False]


# ── Gesture definitions ──────────────────────────────────────────

ZERO  = GestureDefinition("0", is_closed_fist, display_name="Zero",  emoji="0️⃣",  category="numbers")
ONE   = GestureDefinition("1", is_pointing,    display_name="One",   emoji="1️⃣",  category="numbers")
TWO   = GestureDefinition("2", is_peace_sign,  display_name="Two",   emoji="2️⃣",  category="numbers")
THREE = GestureDefinition("3", is_three,       display_name="Three", emoji="3️⃣",  category="numbers")
FOUR  = GestureDefinition("4", is_four,        display_name="Four",  emoji="4️⃣",  category="numbers")
FIVE  = GestureDefinition("5", is_open_hand,   display_name="Five",  emoji="5️⃣",  category="numbers")
SIX   = GestureDefinition("6", is_call_me,     display_name="Six",   emoji="6️⃣",  category="numbers")
SEVEN = GestureDefinition("7", _seven,         display_name="Seven", emoji="7️⃣",  category="numbers")
EIGHT = GestureDefinition("8", _eight,         display_name="Eight", emoji="8️⃣",  category="numbers")
NINE  = GestureDefinition("9", is_pinch,       display_name="Nine",  emoji="9️⃣",  category="numbers")

# ── Pack ─────────────────────────────────────────────────────────

pack = GesturePack("numbers", [
    NINE,   # distance-based — check first
    ZERO, ONE, TWO, THREE, FOUR, FIVE, SIX, SEVEN, EIGHT,
])

__all__ = [
    "pack",
    "ZERO",
    "ONE",
    "TWO",
    "THREE",
    "FOUR",
    "FIVE",
    "SIX",
    "SEVEN",
    "EIGHT",
    "NINE",
]
