"""Pure interaction gesture definitions without any OS side effects."""

from __future__ import annotations

from gestures.core.types import Landmark
from gestures.hand.hand_geometry import (
    INDEX_PIP,
    INDEX_TIP,
    THUMB_TIP,
    tips_touching,
)
from gestures.packs.base import GestureDefinition, GesturePack
from gestures.packs.manifest import PackManifest


def is_select_tap(lm: list[Landmark], fs: list[bool]) -> bool:
    """Thumb + index pinch while middle/ring/pinky remain relaxed/open or curled consistently."""
    if len(lm) < 21 or len(fs) < 5:
        return False
    return tips_touching(lm, THUMB_TIP, INDEX_TIP, threshold=0.055) and fs[2] and fs[3] and fs[4]


def is_drag_pinch(lm: list[Landmark], fs: list[bool]) -> bool:
    """Firm thumb-index pinch with other fingers curled for drag retention."""
    if len(lm) < 21 or len(fs) < 5:
        return False
    return tips_touching(lm, THUMB_TIP, INDEX_TIP, threshold=0.055) and not fs[2] and not fs[3] and not fs[4]


def is_scroll_up(lm: list[Landmark], fs: list[bool]) -> bool:
    """Index-only pointing upward (``tip.y < pip.y``) for UI scroll-up events."""
    if len(lm) < 21 or len(fs) < 5:
        return False
    return fs[1] and not fs[2] and not fs[3] and not fs[4] and (lm[INDEX_TIP].y < lm[INDEX_PIP].y - 0.04)


def is_scroll_down(lm: list[Landmark], fs: list[bool]) -> bool:
    """Index-only pointing downward (``tip.y > pip.y``) for UI scroll-down events."""
    if len(lm) < 21 or len(fs) < 5:
        return False
    return fs[1] and not fs[2] and not fs[3] and not fs[4] and (lm[INDEX_TIP].y > lm[INDEX_PIP].y + 0.04)


SELECT_TAP = GestureDefinition(
    "SELECT_TAP",
    is_select_tap,
    category="interaction",
    description="Pinch select event trigger without external side effects.",
)
DRAG_PINCH = GestureDefinition(
    "DRAG_PINCH",
    is_drag_pinch,
    category="interaction",
    description="Closed-other-fingers pinch for drag state.",
)
SCROLL_UP = GestureDefinition(
    "SCROLL_UP",
    is_scroll_up,
    category="interaction",
    description="Upward pointer scroll gesture.",
)
SCROLL_DOWN = GestureDefinition(
    "SCROLL_DOWN",
    is_scroll_down,
    category="interaction",
    description="Downward pointer scroll gesture.",
)

manifest = PackManifest(
    name="interaction",
    version="1.0.0",
    task="interaction",
    required_landmarks=21,
    coordinate_space="normalized",
    classifier_type="rule",
    license="MIT",
    provenance="built-in",
    limitations="Emits symbolic recognition labels only; external mouse/keyboard control is application-side opt-in.",
    gesture_names=("SELECT_TAP", "DRAG_PINCH", "SCROLL_UP", "SCROLL_DOWN"),
    description="Pure UI navigation & selection interaction pack.",
)

pack = GesturePack("interaction", [SELECT_TAP, DRAG_PINCH, SCROLL_UP, SCROLL_DOWN], manifest=manifest)

__all__ = [
    "DRAG_PINCH",
    "SCROLL_DOWN",
    "SCROLL_UP",
    "SELECT_TAP",
    "is_drag_pinch",
    "is_scroll_down",
    "is_scroll_up",
    "is_select_tap",
    "manifest",
    "pack",
]
