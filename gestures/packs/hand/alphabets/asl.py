"""American Sign Language (ASL) fingerspelling alphabet.

ASL uses a one-handed manual alphabet.  Some letters depend on subtle
finger orientations or crossings that are hard to detect with landmark
geometry alone — those are marked ``(approx)`` and may require a
trained ML classifier for production accuracy.
"""

from __future__ import annotations

from gestures.packs.base import GestureDefinition, GesturePack
from gestures.packs.hand._helpers import (
    dist, tips_touching, angle,
    WRIST, THUMB_TIP, THUMB_MCP, THUMB_IP, THUMB_CMC,
    INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP,
    MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP,
    RING_MCP, RING_PIP, RING_DIP, RING_TIP,
    PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP,
)

_CAT = "asl"


# ═══════════════════════════════════════════════════════════════════
#  Detection functions
# ═══════════════════════════════════════════════════════════════════

def _a(lm, fs):
    """A: Fist with thumb alongside (thumb not pointing up/down)."""
    if fs == [True, False, False, False, False]:
        return abs(lm[THUMB_TIP].y - lm[THUMB_MCP].y) < 0.06
    return False

def _b(lm, fs):
    """B: Four fingers straight up, thumb tucked across palm."""
    return fs == [False, True, True, True, True]

def _c(lm, fs):
    """C: Curved hand (all fingers partially curled — tips close to each other)."""
    if any(fs):  # at least some fingers should register as "up"
        # All fingertips form a rough arc — check spread
        spread = dist(lm[INDEX_TIP], lm[PINKY_TIP])
        curl = dist(lm[THUMB_TIP], lm[PINKY_TIP])
        return spread < 0.12 and curl < 0.15 and not all(fs[1:])
    return False

def _d(lm, fs):
    """D: Index up, middle+ring+pinky tips touch thumb tip."""
    if fs[1] and not fs[2] and not fs[3] and not fs[4]:
        touching = (
            tips_touching(lm, THUMB_TIP, MIDDLE_TIP, 0.08)
            or tips_touching(lm, THUMB_TIP, RING_TIP, 0.08)
        )
        return touching
    return False

def _e(lm, fs):
    """E: All fingertips curled down, touching or near thumb."""
    if fs == [False, False, False, False, False]:
        # Tips should be close to thumb
        avg_dist = sum(
            dist(lm[THUMB_TIP], lm[tip])
            for tip in [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
        ) / 4
        return avg_dist < 0.10
    return False

def _f(lm, fs):
    """F: Thumb + index touching (OK-like), middle+ring+pinky up."""
    if tips_touching(lm, THUMB_TIP, INDEX_TIP, 0.07):
        return fs[2] and fs[3] and fs[4]
    return False

def _g(lm, fs):
    """G: Index + thumb pointing sideways (horizontal)."""
    if fs in ([True, True, False, False, False], [False, True, False, False, False]):
        dx = abs(lm[INDEX_TIP].x - lm[INDEX_PIP].x)
        dy = abs(lm[INDEX_TIP].y - lm[INDEX_PIP].y)
        return dx > dy  # index is more horizontal than vertical
    return False

def _h(lm, fs):
    """H: Index + middle pointing sideways (horizontal)."""
    if fs in ([False, True, True, False, False], [True, True, True, False, False]):
        dx = abs(lm[INDEX_TIP].x - lm[INDEX_PIP].x)
        dy = abs(lm[INDEX_TIP].y - lm[INDEX_PIP].y)
        return dx > dy
    return False

def _i(lm, fs):
    """I: Only pinky extended."""
    return fs == [False, False, False, False, True]

def _k(lm, fs):
    """K: Index + middle up spread, thumb between them."""
    if fs[1] and fs[2] and not fs[3] and not fs[4]:
        # Check thumb is between index and middle
        thumb_y = lm[THUMB_TIP].y
        return lm[INDEX_TIP].y < thumb_y < lm[MIDDLE_TIP].y or lm[MIDDLE_TIP].y < thumb_y < lm[INDEX_TIP].y
    return False

def _l(lm, fs):
    """L: Thumb + index at roughly right angle (L-shape)."""
    if fs == [True, True, False, False, False]:
        a = angle(lm[THUMB_TIP], lm[THUMB_CMC], lm[INDEX_TIP])
        return 50 < a < 130  # roughly perpendicular
    return False

def _m(lm, fs):
    """M: Three fingers (index+middle+ring) folded over thumb (approx)."""
    if fs == [False, False, False, False, False]:
        # Thumb tip should be below/behind index+middle+ring
        return lm[THUMB_TIP].y > lm[INDEX_PIP].y
    return False

def _n(lm, fs):
    """N: Two fingers (index+middle) folded over thumb (approx)."""
    if fs == [False, False, False, False, False]:
        return lm[THUMB_TIP].x > lm[MIDDLE_MCP].x or lm[THUMB_TIP].x < lm[INDEX_MCP].x
    return False

def _o(lm, fs):
    """O: All fingertips form a circle touching thumb."""
    touching_count = sum(
        1 for tip in [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
        if tips_touching(lm, THUMB_TIP, tip, 0.09)
    )
    return touching_count >= 2

def _p(lm, fs):
    """P: Like K but hand pointing downward."""
    if fs[1] and fs[2] and not fs[3] and not fs[4]:
        return lm[INDEX_TIP].y > lm[WRIST].y  # fingers below wrist
    return False

def _q(lm, fs):
    """Q: Like G but hand pointing downward."""
    if fs[1] and not fs[2] and not fs[3] and not fs[4]:
        return lm[INDEX_TIP].y > lm[WRIST].y
    return False

def _r(lm, fs):
    """R: Index and middle crossed (approx — detected as close together)."""
    if fs[1] and fs[2] and not fs[3] and not fs[4]:
        gap = dist(lm[INDEX_TIP], lm[MIDDLE_TIP])
        return gap < 0.03  # very close / crossed
    return False

def _s(lm, fs):
    """S: Fist with thumb across fingers."""
    if fs == [False, False, False, False, False]:
        return lm[THUMB_TIP].x > lm[INDEX_PIP].x or lm[THUMB_TIP].y < lm[INDEX_PIP].y
    return False

def _t(lm, fs):
    """T: Thumb tucked between index and middle (approx)."""
    if fs == [False, False, False, False, False]:
        return tips_touching(lm, THUMB_TIP, INDEX_PIP, 0.06)
    return False

def _u(lm, fs):
    """U: Index + middle together pointing up (fingers close together)."""
    if fs in ([False, True, True, False, False], [True, True, True, False, False]):
        gap = dist(lm[INDEX_TIP], lm[MIDDLE_TIP])
        return gap < 0.05 and lm[INDEX_TIP].y < lm[INDEX_PIP].y
    return False

def _v(lm, fs):
    """V: Index + middle spread apart (peace/victory)."""
    if fs in ([False, True, True, False, False], [True, True, True, False, False]):
        gap = dist(lm[INDEX_TIP], lm[MIDDLE_TIP])
        return gap > 0.05
    return False

def _w(lm, fs):
    """W: Index + middle + ring extended and spread."""
    return fs == [False, True, True, True, False]

def _x(lm, fs):
    """X: Index finger hooked/bent (approx — tip close to DIP)."""
    if not fs[1] and not fs[2] and not fs[3] and not fs[4]:
        # Index tip curled but further from wrist than other fingers
        return dist(lm[INDEX_TIP], lm[WRIST]) > dist(lm[MIDDLE_TIP], lm[WRIST])
    return False

def _y(lm, fs):
    """Y: Thumb + pinky extended."""
    return fs == [True, False, False, False, True]


# ═══════════════════════════════════════════════════════════════════
#  Gesture definitions
# ═══════════════════════════════════════════════════════════════════

A = GestureDefinition("A", _a, display_name="A", category=_CAT)
B = GestureDefinition("B", _b, display_name="B", category=_CAT)
C = GestureDefinition("C", _c, display_name="C", category=_CAT, description="approx")
D = GestureDefinition("D", _d, display_name="D", category=_CAT)
E = GestureDefinition("E", _e, display_name="E", category=_CAT, description="approx")
F = GestureDefinition("F", _f, display_name="F", category=_CAT)
G = GestureDefinition("G", _g, display_name="G", category=_CAT)
H = GestureDefinition("H", _h, display_name="H", category=_CAT)
I = GestureDefinition("I", _i, display_name="I", category=_CAT)
K = GestureDefinition("K", _k, display_name="K", category=_CAT, description="approx")
L = GestureDefinition("L", _l, display_name="L", category=_CAT)
M = GestureDefinition("M", _m, display_name="M", category=_CAT, description="approx")
N = GestureDefinition("N", _n, display_name="N", category=_CAT, description="approx")
O = GestureDefinition("O", _o, display_name="O", category=_CAT)
P = GestureDefinition("P", _p, display_name="P", category=_CAT)
Q = GestureDefinition("Q", _q, display_name="Q", category=_CAT)
R = GestureDefinition("R", _r, display_name="R", category=_CAT, description="approx")
S = GestureDefinition("S", _s, display_name="S", category=_CAT, description="approx")
T = GestureDefinition("T", _t, display_name="T", category=_CAT, description="approx")
U = GestureDefinition("U", _u, display_name="U", category=_CAT)
V = GestureDefinition("V", _v, display_name="V", category=_CAT)
W = GestureDefinition("W", _w, display_name="W", category=_CAT)
X = GestureDefinition("X", _x, display_name="X", category=_CAT, description="approx")
Y = GestureDefinition("Y", _y, display_name="Y", category=_CAT)

# Note: J and Z require motion (dynamic gestures) and are not included.

# ── Pack ─────────────────────────────────────────────────────────
# Ordered: distance/angle-based first, then orientation, then simple state

pack = GesturePack("asl", [
    # Distance/angle checks (most specific)
    F, O, C, E, D, R, U, T,
    # Angle-based
    L,
    # Orientation checks
    G, H, P, Q, K, A,
    # Fist variants
    S, M, N, X,
    # Simple state patterns
    I, V, W, B, Y,
])
