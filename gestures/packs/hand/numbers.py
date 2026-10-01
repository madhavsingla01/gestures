"""Number gestures 0–9 (single-hand finger counting)."""

from __future__ import annotations

from gestures.packs.base import GestureDefinition, GesturePack
from gestures.packs.hand._helpers import (
    dist, tips_touching,
    THUMB_TIP, THUMB_MCP, INDEX_TIP, INDEX_PIP, MIDDLE_TIP, WRIST,
)


# ── Detection functions ──────────────────────────────────────────

def _zero(lm, fs):
    """Fist / O-shape — all fingers closed."""
    return fs == [False, False, False, False, False]

def _one(lm, fs):
    """Index finger only."""
    return fs in ([False, True, False, False, False], [True, True, False, False, False])

def _two(lm, fs):
    """Index + middle."""
    return fs in ([False, True, True, False, False], [True, True, True, False, False])

def _three(lm, fs):
    """Index + middle + ring."""
    return fs == [False, True, True, True, False]

def _four(lm, fs):
    """All except thumb."""
    return fs == [False, True, True, True, True]

def _five(lm, fs):
    """All fingers open."""
    return fs in ([True, True, True, True, True], [False, True, True, True, True])

def _six(lm, fs):
    """Thumb + pinky (Chinese counting style)."""
    return fs == [True, False, False, False, True]

def _seven(lm, fs):
    """Thumb + index + middle."""
    return fs == [True, True, True, False, False]

def _eight(lm, fs):
    """Thumb + index + middle + ring."""
    return fs == [True, True, True, True, False]

def _nine(lm, fs):
    """OK / circle shape — thumb touching index, others closed (alternate counting)."""
    if tips_touching(lm, THUMB_TIP, INDEX_TIP):
        return not fs[2] and not fs[3] and not fs[4]
    return False


# ── Gesture definitions ──────────────────────────────────────────

ZERO  = GestureDefinition("0", _zero,  display_name="Zero",  emoji="0️⃣",  category="numbers")
ONE   = GestureDefinition("1", _one,   display_name="One",   emoji="1️⃣",  category="numbers")
TWO   = GestureDefinition("2", _two,   display_name="Two",   emoji="2️⃣",  category="numbers")
THREE = GestureDefinition("3", _three, display_name="Three", emoji="3️⃣",  category="numbers")
FOUR  = GestureDefinition("4", _four,  display_name="Four",  emoji="4️⃣",  category="numbers")
FIVE  = GestureDefinition("5", _five,  display_name="Five",  emoji="5️⃣",  category="numbers")
SIX   = GestureDefinition("6", _six,   display_name="Six",   emoji="6️⃣",  category="numbers")
SEVEN = GestureDefinition("7", _seven, display_name="Seven", emoji="7️⃣",  category="numbers")
EIGHT = GestureDefinition("8", _eight, display_name="Eight", emoji="8️⃣",  category="numbers")
NINE  = GestureDefinition("9", _nine,  display_name="Nine",  emoji="9️⃣",  category="numbers")

# ── Pack ─────────────────────────────────────────────────────────

pack = GesturePack("numbers", [
    NINE,   # distance-based — check first
    ZERO, ONE, TWO, THREE, FOUR, FIVE, SIX, SEVEN, EIGHT,
])
