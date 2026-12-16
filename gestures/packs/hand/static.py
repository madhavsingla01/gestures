"""Static (single-frame) hand gestures — the universal everyday set."""

from __future__ import annotations

from gestures.hand.hand_gesture import (
    is_call_me,
    is_closed_fist,
    is_four,
    is_love_you,
    is_middle_finger,
    is_ok_sign,
    is_open_hand,
    is_peace_sign,
    is_pinch,
    is_pointing,
    is_pointing_down,
    is_pointing_left,
    is_pointing_right,
    is_pointing_up,
    is_rock_on,
    is_three,
    is_thumbs_down,
    is_thumbs_up,
)
from gestures.packs.base import GestureDefinition, GesturePack


# ── Gesture definitions ──────────────────────────────────────────

THUMBS_UP = GestureDefinition("THUMBS_UP", is_thumbs_up, emoji="👍", category="static")
THUMBS_DOWN = GestureDefinition("THUMBS_DOWN", is_thumbs_down, emoji="👎", category="static")
OPEN_HAND = GestureDefinition("OPEN_HAND", is_open_hand, emoji="🖐️", category="static", description="Hi / Stop")
CLOSED_FIST = GestureDefinition("CLOSED_FIST", is_closed_fist, emoji="✊", category="static")
PEACE_SIGN = GestureDefinition("PEACE_SIGN", is_peace_sign, emoji="✌️", category="static", description="Victory")
POINTING = GestureDefinition("POINTING", is_pointing, emoji="☝️", category="static")
LOVE_YOU = GestureDefinition("LOVE_YOU", is_love_you, emoji="🤟", category="static", description="I Love You sign")
ROCK_ON = GestureDefinition("ROCK_ON", is_rock_on, emoji="🤘", category="static", description="Devil horns")
CALL_ME = GestureDefinition("CALL_ME", is_call_me, emoji="🤙", category="static", description="Shaka / hang loose")
OK_SIGN = GestureDefinition("OK_SIGN", is_ok_sign, emoji="👌", category="static")
PINCH = GestureDefinition("PINCH", is_pinch, emoji="🤏", category="static")
MIDDLE_FINGER = GestureDefinition("MIDDLE_FINGER", is_middle_finger, emoji="🖕", category="static")
THREE = GestureDefinition("THREE", is_three, emoji="3️⃣", category="static", description="Three fingers")
FOUR = GestureDefinition("FOUR", is_four, emoji="4️⃣", category="static", description="Four fingers")
POINTING_UP = GestureDefinition("POINTING_UP", is_pointing_up, emoji="☝️", category="static")
POINTING_DOWN = GestureDefinition("POINTING_DOWN", is_pointing_down, emoji="👇", category="static")
POINTING_LEFT = GestureDefinition("POINTING_LEFT", is_pointing_left, emoji="👈", category="static")
POINTING_RIGHT = GestureDefinition("POINTING_RIGHT", is_pointing_right, emoji="👉", category="static")

# ── Pack ─────────────────────────────────────────────────────────

pack = GesturePack("static", [
    # Distance-based first (most specific)
    OK_SIGN, PINCH,
    # Directional
    POINTING_UP, POINTING_DOWN, POINTING_LEFT, POINTING_RIGHT,
    # Orientation-based
    THUMBS_UP, THUMBS_DOWN,
    # Combo patterns
    LOVE_YOU, ROCK_ON, CALL_ME, MIDDLE_FINGER, THREE, FOUR,
    # Simple patterns (most general — last)
    PEACE_SIGN, POINTING, OPEN_HAND, CLOSED_FIST,
])

__all__ = [
    "pack",
    "THUMBS_UP",
    "THUMBS_DOWN",
    "OPEN_HAND",
    "CLOSED_FIST",
    "PEACE_SIGN",
    "POINTING",
    "LOVE_YOU",
    "ROCK_ON",
    "CALL_ME",
    "OK_SIGN",
    "PINCH",
    "MIDDLE_FINGER",
    "THREE",
    "FOUR",
    "POINTING_UP",
    "POINTING_DOWN",
    "POINTING_LEFT",
    "POINTING_RIGHT",
]
