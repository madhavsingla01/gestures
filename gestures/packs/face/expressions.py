"""Facial expression gesture definitions and packs."""

from __future__ import annotations

from gestures.face.face_gestures import (
    is_blink,
    is_neutral,
    is_sad,
    is_smile,
    is_surprise,
    is_wink_left,
    is_wink_right,
)
from gestures.packs.base import GestureDefinition, GesturePack


def _smile(lm, _bs=None):
    return is_smile(lm, _bs)


def _surprise(lm, _bs=None):
    return is_surprise(lm, _bs)


def _sad(lm, _bs=None):
    return is_sad(lm, _bs)


def _blink(lm, _bs=None):
    return is_blink(lm, _bs)


def _wink_left(lm, _bs=None):
    return is_wink_left(lm, _bs)


def _wink_right(lm, _bs=None):
    return is_wink_right(lm, _bs)


def _neutral(lm, _bs=None):
    return is_neutral(lm, _bs)


# ── Expression Definitions ──────────────────────────────────────────────
SMILE = GestureDefinition("SMILE", _smile, display_name="Smile", emoji="😊", category="face")
SURPRISE = GestureDefinition("SURPRISE", _surprise, display_name="Surprise", emoji="😲", category="face")
SAD = GestureDefinition("SAD", _sad, display_name="Sad", emoji="😢", category="face")
BLINK = GestureDefinition("BLINK", _blink, display_name="Blink", emoji="😑", category="face")
WINK_LEFT = GestureDefinition("WINK_LEFT", _wink_left, display_name="Wink Left", emoji="😉", category="face")
WINK_RIGHT = GestureDefinition("WINK_RIGHT", _wink_right, display_name="Wink Right", emoji="😜", category="face")
NEUTRAL = GestureDefinition("NEUTRAL", _neutral, display_name="Neutral", emoji="😐", category="face")

pack = GesturePack(
    "face_expressions",
    [
        SMILE,
        SURPRISE,
        SAD,
        BLINK,
        WINK_LEFT,
        WINK_RIGHT,
        NEUTRAL,
    ],
)

__all__ = [
    "pack",
    "SMILE",
    "SURPRISE",
    "SAD",
    "BLINK",
    "WINK_LEFT",
    "WINK_RIGHT",
    "NEUTRAL",
]
