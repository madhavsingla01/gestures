"""Hand gesture classification using landmark geometry."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from gestures.core.enums import HandGesture

if TYPE_CHECKING:
    from gestures.core.types import Landmark


# ═══════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════

from gestures.hand.hand_geometry import dist as _dist, get_fingers_state


# ═══════════════════════════════════════════════════════════════════
#  Individual gesture detectors
#  Users can import these functions directly for custom logic!
# ═══════════════════════════════════════════════════════════════════

# ── Basic gestures ───────────────────────────────────────────────

def is_thumbs_up(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Only thumb extended, pointing upward."""
    if fingers_state == [True, False, False, False, False]:
        thumb_base = hand_landmarks[2]
        thumb_tip = hand_landmarks[4]
        if thumb_tip.y < thumb_base.y:
            return True
    return False


def is_thumbs_down(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Only thumb extended, pointing downward."""
    if fingers_state == [True, False, False, False, False]:
        thumb_base = hand_landmarks[2]
        thumb_tip = hand_landmarks[4]
        if thumb_tip.y > thumb_base.y:
            return True
    return False


def is_open_hand(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """All fingers extended (Hi / Stop)."""
    return fingers_state in (
        [True, True, True, True, True],
        [False, True, True, True, True],
    )


def is_closed_fist(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """All fingers closed (Fist / Power)."""
    return fingers_state == [False, False, False, False, False]


def is_peace_sign(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Index + middle extended (Victory / Peace)."""
    return fingers_state in (
        [False, True, True, False, False],
        [True, True, True, False, False],
    )


def is_pointing(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Only index finger extended (general pointing)."""
    return fingers_state in (
        [False, True, False, False, False],
        [True, True, False, False, False],
    )


# ── Combo gestures ───────────────────────────────────────────────

def is_love_you(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """ILY sign — thumb + index + pinky extended, middle + ring closed. 🤟"""
    return fingers_state == [True, True, False, False, True]


def is_rock_on(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Devil horns — index + pinky extended, thumb + middle + ring closed. 🤘"""
    return fingers_state == [False, True, False, False, True]


def is_call_me(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Shaka / call me — thumb + pinky extended, others closed. 🤙"""
    return fingers_state == [True, False, False, False, True]


def is_ok_sign(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """OK sign — thumb tip touching index tip, middle + ring + pinky extended. 👌"""
    thumb_tip = hand_landmarks[4]
    index_tip = hand_landmarks[8]
    # Thumb and index tips must be close together (forming the O)
    if _dist(thumb_tip, index_tip) < 0.07:
        # Middle, ring, pinky should be extended
        if fingers_state[2] and fingers_state[3] and fingers_state[4]:
            return True
    return False


def is_pinch(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Pinch — thumb tip and index tip close together, others closed. 🤏"""
    thumb_tip = hand_landmarks[4]
    index_tip = hand_landmarks[8]
    if _dist(thumb_tip, index_tip) < 0.07:
        # Middle, ring, pinky should be closed
        if not fingers_state[2] and not fingers_state[3] and not fingers_state[4]:
            return True
    return False


def is_middle_finger(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Only middle finger extended. 🖕"""
    return fingers_state == [False, False, True, False, False]


def is_three(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Three fingers — index + middle + ring extended, thumb + pinky closed."""
    return fingers_state == [False, True, True, True, False]


def is_four(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Four fingers — all except thumb extended."""
    return fingers_state == [False, True, True, True, True]


# ── Directional pointing ────────────────────────────────────────

def is_pointing_up(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Index finger pointing upward (tip above PIP, and significantly above wrist)."""
    if not fingers_state[1]:  # index must be extended
        return False
    if fingers_state[2] or fingers_state[3] or fingers_state[4]:  # others closed
        return False
    index_tip = hand_landmarks[8]
    index_pip = hand_landmarks[6]
    wrist = hand_landmarks[0]
    # Tip is above PIP and hand is upright
    return index_tip.y < index_pip.y and index_tip.y < wrist.y


def is_pointing_down(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Index finger pointing downward (tip below PIP, and below wrist)."""
    if not fingers_state[1]:
        return False
    if fingers_state[2] or fingers_state[3] or fingers_state[4]:
        return False
    index_tip = hand_landmarks[8]
    index_pip = hand_landmarks[6]
    wrist = hand_landmarks[0]
    return index_tip.y > index_pip.y and index_tip.y > wrist.y


def is_pointing_left(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Index finger pointing left (tip left of PIP by a significant margin)."""
    if not fingers_state[1]:
        return False
    if fingers_state[2] or fingers_state[3] or fingers_state[4]:
        return False
    index_tip = hand_landmarks[8]
    index_pip = hand_landmarks[6]
    dx = index_pip.x - index_tip.x
    dy = abs(index_tip.y - index_pip.y)
    # Horizontal displacement must dominate vertical
    return dx > 0.04 and dx > dy


def is_pointing_right(hand_landmarks: list[Landmark], fingers_state: list[bool]) -> bool:
    """Index finger pointing right (tip right of PIP by a significant margin)."""
    if not fingers_state[1]:
        return False
    if fingers_state[2] or fingers_state[3] or fingers_state[4]:
        return False
    index_tip = hand_landmarks[8]
    index_pip = hand_landmarks[6]
    dx = index_tip.x - index_pip.x
    dy = abs(index_tip.y - index_pip.y)
    return dx > 0.04 and dx > dy


# ═══════════════════════════════════════════════════════════════════
#  Classifier
# ═══════════════════════════════════════════════════════════════════

def classify_hand_gesture(
    hand_landmarks: list[Landmark],
    enabled_gestures: list[HandGesture] | None = None,
) -> HandGesture:
    """
    Evaluates the hand against the gesture library.
    If ``enabled_gestures`` is provided, only those gestures are evaluated.

    The registry is ordered from most-specific to least-specific so that
    distance-based checks (OK_SIGN, PINCH) are evaluated before simple
    finger-state matches they could overlap with.
    """
    state = get_fingers_state(hand_landmarks)

    # Registry: ordered most-specific → least-specific
    # Lambdas defer evaluation until a gesture is actually checked.
    registry: dict[HandGesture, Any] = {
        # Distance-based (check first — they overlap with simpler patterns)
        HandGesture.OK_SIGN:        lambda: is_ok_sign(hand_landmarks, state),
        HandGesture.PINCH:          lambda: is_pinch(hand_landmarks, state),

        # Directional pointing (more specific than generic POINTING)
        HandGesture.POINTING_UP:    lambda: is_pointing_up(hand_landmarks, state),
        HandGesture.POINTING_DOWN:  lambda: is_pointing_down(hand_landmarks, state),
        HandGesture.POINTING_LEFT:  lambda: is_pointing_left(hand_landmarks, state),
        HandGesture.POINTING_RIGHT: lambda: is_pointing_right(hand_landmarks, state),

        # Orientation-based
        HandGesture.THUMBS_UP:      lambda: is_thumbs_up(hand_landmarks, state),
        HandGesture.THUMBS_DOWN:    lambda: is_thumbs_down(hand_landmarks, state),

        # Combo finger patterns
        HandGesture.LOVE_YOU:       lambda: is_love_you(hand_landmarks, state),
        HandGesture.ROCK_ON:        lambda: is_rock_on(hand_landmarks, state),
        HandGesture.CALL_ME:        lambda: is_call_me(hand_landmarks, state),
        HandGesture.MIDDLE_FINGER:  lambda: is_middle_finger(hand_landmarks, state),
        HandGesture.THREE:          lambda: is_three(hand_landmarks, state),
        HandGesture.FOUR:           lambda: is_four(hand_landmarks, state),

        # Simple patterns (most general — check last)
        HandGesture.PEACE_SIGN:     lambda: is_peace_sign(hand_landmarks, state),
        HandGesture.POINTING:       lambda: is_pointing(hand_landmarks, state),
        HandGesture.OPEN_HAND:      lambda: is_open_hand(hand_landmarks, state),
        HandGesture.CLOSED_FIST:    lambda: is_closed_fist(hand_landmarks, state),
    }

    # If the user didn't explicitly enable any gestures, return UNKNOWN
    if not enabled_gestures:
        return HandGesture.UNKNOWN

    # Check only the gestures the user explicitly enabled
    for gesture_enum, logic_check in registry.items():
        if gesture_enum in enabled_gestures:
            if logic_check():
                return gesture_enum

    return HandGesture.UNKNOWN


__all__ = [
    "classify_hand_gesture",
    "is_thumbs_up",
    "is_thumbs_down",
    "is_open_hand",
    "is_closed_fist",
    "is_peace_sign",
    "is_pointing",
    "is_love_you",
    "is_rock_on",
    "is_call_me",
    "is_ok_sign",
    "is_pinch",
    "is_middle_finger",
    "is_three",
    "is_four",
    "is_pointing_up",
    "is_pointing_down",
    "is_pointing_left",
    "is_pointing_right",
]
