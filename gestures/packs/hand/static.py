"""Static (single-frame) hand gestures — the universal everyday set."""

from __future__ import annotations

from gestures.packs.base import GestureDefinition, GesturePack
from gestures.packs.hand._helpers import dist, get_fingers_state, tips_touching, THUMB_TIP, THUMB_MCP, INDEX_TIP, INDEX_PIP, MIDDLE_TIP, WRIST, PINKY_MCP

# ── Detection functions ──────────────────────────────────────────
# Signature: (landmarks, finger_state) → bool


def _thumbs_up(lm, fs):
    if fs == [True, False, False, False, False]:
        return lm[THUMB_TIP].y < lm[THUMB_MCP].y  # tip above base
    return False

def _thumbs_down(lm, fs):
    if fs == [True, False, False, False, False]:
        return lm[THUMB_TIP].y > lm[THUMB_MCP].y  # tip below base
    return False

def _open_hand(lm, fs):
    return fs in ([True, True, True, True, True], [False, True, True, True, True])

def _closed_fist(lm, fs):
    return fs == [False, False, False, False, False]

def _peace_sign(lm, fs):
    return fs in ([False, True, True, False, False], [True, True, True, False, False])

def _pointing(lm, fs):
    return fs in ([False, True, False, False, False], [True, True, False, False, False])

def _love_you(lm, fs):
    return fs == [True, True, False, False, True]

def _rock_on(lm, fs):
    return fs == [False, True, False, False, True]

def _call_me(lm, fs):
    return fs == [True, False, False, False, True]

def _ok_sign(lm, fs):
    if tips_touching(lm, THUMB_TIP, INDEX_TIP):
        return fs[2] and fs[3] and fs[4]  # middle, ring, pinky extended
    return False

def _pinch(lm, fs):
    if tips_touching(lm, THUMB_TIP, INDEX_TIP):
        return not fs[2] and not fs[3] and not fs[4]
    return False

def _middle_finger(lm, fs):
    return fs == [False, False, True, False, False]

def _three(lm, fs):
    return fs == [False, True, True, True, False]

def _four(lm, fs):
    return fs == [False, True, True, True, True]

def _pointing_up(lm, fs):
    if not fs[1] or fs[2] or fs[3] or fs[4]:
        return False
    return lm[INDEX_TIP].y < lm[INDEX_PIP].y and lm[INDEX_TIP].y < lm[WRIST].y

def _pointing_down(lm, fs):
    if not fs[1] or fs[2] or fs[3] or fs[4]:
        return False
    return lm[INDEX_TIP].y > lm[INDEX_PIP].y and lm[INDEX_TIP].y > lm[WRIST].y

def _pointing_left(lm, fs):
    if not fs[1] or fs[2] or fs[3] or fs[4]:
        return False
    dx = lm[INDEX_PIP].x - lm[INDEX_TIP].x
    dy = abs(lm[INDEX_TIP].y - lm[INDEX_PIP].y)
    return dx > 0.04 and dx > dy

def _pointing_right(lm, fs):
    if not fs[1] or fs[2] or fs[3] or fs[4]:
        return False
    dx = lm[INDEX_TIP].x - lm[INDEX_PIP].x
    dy = abs(lm[INDEX_TIP].y - lm[INDEX_PIP].y)
    return dx > 0.04 and dx > dy


# ── Gesture definitions ──────────────────────────────────────────

THUMBS_UP = GestureDefinition("THUMBS_UP", _thumbs_up, emoji="👍", category="static")
THUMBS_DOWN = GestureDefinition("THUMBS_DOWN", _thumbs_down, emoji="👎", category="static")
OPEN_HAND = GestureDefinition("OPEN_HAND", _open_hand, emoji="🖐️", category="static", description="Hi / Stop")
CLOSED_FIST = GestureDefinition("CLOSED_FIST", _closed_fist, emoji="✊", category="static")
PEACE_SIGN = GestureDefinition("PEACE_SIGN", _peace_sign, emoji="✌️", category="static", description="Victory")
POINTING = GestureDefinition("POINTING", _pointing, emoji="☝️", category="static")
LOVE_YOU = GestureDefinition("LOVE_YOU", _love_you, emoji="🤟", category="static", description="I Love You sign")
ROCK_ON = GestureDefinition("ROCK_ON", _rock_on, emoji="🤘", category="static", description="Devil horns")
CALL_ME = GestureDefinition("CALL_ME", _call_me, emoji="🤙", category="static", description="Shaka / hang loose")
OK_SIGN = GestureDefinition("OK_SIGN", _ok_sign, emoji="👌", category="static")
PINCH = GestureDefinition("PINCH", _pinch, emoji="🤏", category="static")
MIDDLE_FINGER = GestureDefinition("MIDDLE_FINGER", _middle_finger, emoji="🖕", category="static")
THREE = GestureDefinition("THREE", _three, emoji="3️⃣", category="static", description="Three fingers")
FOUR = GestureDefinition("FOUR", _four, emoji="4️⃣", category="static", description="Four fingers")
POINTING_UP = GestureDefinition("POINTING_UP", _pointing_up, emoji="☝️", category="static")
POINTING_DOWN = GestureDefinition("POINTING_DOWN", _pointing_down, emoji="👇", category="static")
POINTING_LEFT = GestureDefinition("POINTING_LEFT", _pointing_left, emoji="👈", category="static")
POINTING_RIGHT = GestureDefinition("POINTING_RIGHT", _pointing_right, emoji="👉", category="static")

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
