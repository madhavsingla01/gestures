"""Bharatanatyam / classical Indian dance single-hand mudras (Asamyukta Hasta).

These are the fundamental one-hand gestures used in Indian classical dance.
Each mudra carries symbolic meaning and is formed with specific finger positions.
"""

from __future__ import annotations

from gestures.packs.base import GestureDefinition, GesturePack
from gestures.packs.hand._helpers import (
    dist, tips_touching,
    WRIST, THUMB_TIP, THUMB_MCP, THUMB_CMC,
    INDEX_TIP, INDEX_PIP, INDEX_MCP,
    MIDDLE_TIP, MIDDLE_PIP,
    RING_TIP, RING_PIP,
    PINKY_TIP, PINKY_PIP, PINKY_MCP,
)

_CAT = "mudras"


# ═══════════════════════════════════════════════════════════════════
#  Detection functions
# ═══════════════════════════════════════════════════════════════════

def _pataka(lm, fs):
    """Pataka (Flag): All fingers extended and held together."""
    if not all(fs[1:]):  # all four fingers must be extended
        return False
    # Fingers should be relatively close together (not spread)
    spread = dist(lm[INDEX_TIP], lm[PINKY_TIP])
    return spread < 0.15

def _tripataka(lm, fs):
    """Tripataka (Three parts of flag): Ring finger bent, others straight."""
    return fs[1] and fs[2] and (not fs[3]) and fs[4]

def _ardhapataka(lm, fs):
    """Ardhapataka (Half flag): Little finger bent, others straight."""
    return fs[1] and fs[2] and fs[3] and (not fs[4])

def _kartarimukha(lm, fs):
    """Kartarimukha (Scissors): Index + middle spread apart like scissors."""
    if fs[1] and fs[2] and not fs[3] and not fs[4]:
        spread = dist(lm[INDEX_TIP], lm[MIDDLE_TIP])
        return spread > 0.06
    return False

def _mayura(lm, fs):
    """Mayura (Peacock): Ring finger touches thumb tip, others spread."""
    if tips_touching(lm, THUMB_TIP, RING_TIP, 0.07):
        return fs[1] and fs[2] and fs[4]  # index, middle, pinky extended
    return False

def _ardhachandra(lm, fs):
    """Ardhachandra (Half moon): All fingers spread wide with thumb out."""
    if not (fs[0] and fs[1] and fs[2] and fs[3] and fs[4]):
        return False
    # Fingers should be spread apart
    spread = dist(lm[INDEX_TIP], lm[PINKY_TIP])
    return spread > 0.15

def _mushti(lm, fs):
    """Mushti (Fist): All fingers closed into a fist."""
    return fs == [False, False, False, False, False]

def _sikhara(lm, fs):
    """Sikhara (Peak/Spire): Thumb pointing up, others closed."""
    if fs == [True, False, False, False, False]:
        return lm[THUMB_TIP].y < lm[THUMB_MCP].y
    return False

def _kapittha(lm, fs):
    """Kapittha (Wood apple): Index tip on thumb tip, others closed."""
    if tips_touching(lm, THUMB_TIP, INDEX_TIP, 0.07):
        return not fs[2] and not fs[3] and not fs[4]
    return False

def _suchi(lm, fs):
    """Suchi (Needle): Only index finger extended, pointing up."""
    if fs in ([False, True, False, False, False], [True, True, False, False, False]):
        return lm[INDEX_TIP].y < lm[INDEX_PIP].y
    return False

def _chandrakala(lm, fs):
    """Chandrakala (Crescent): Index up with thumb extended outward."""
    return fs == [True, True, False, False, False]

def _kangula(lm, fs):
    """Kangula (Bell): Only ring finger extended."""
    return fs == [False, False, False, True, False]

def _alapadma(lm, fs):
    """Alapadma (Full-blown lotus): All fingers spread wide like a lotus."""
    if not all(fs):
        return False
    spread = dist(lm[INDEX_TIP], lm[PINKY_TIP])
    return spread > 0.18

def _mukula(lm, fs):
    """Mukula (Bud): All fingertips touching together."""
    avg = sum(
        dist(lm[THUMB_TIP], lm[tip])
        for tip in [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
    ) / 4
    return avg < 0.06

def _hamsasya(lm, fs):
    """Hamsasya (Swan beak): Thumb tip + index tip touching, others gently extended."""
    if tips_touching(lm, THUMB_TIP, INDEX_TIP, 0.06):
        return fs[2] and fs[3]  # middle and ring should be somewhat extended
    return False

def _simhamukha(lm, fs):
    """Simhamukha (Lion face): Middle + ring bent, thumb + index + pinky out."""
    return fs == [True, True, False, False, True]  # same as LOVE_YOU

def _mrigashirsha(lm, fs):
    """Mrigashirsha (Deer head): Pinky + thumb out, middle + ring straight + together."""
    if fs[0] and fs[2] and fs[3] and fs[4]:
        return not fs[1]  # index bent
    return False

def _bhramara(lm, fs):
    """Bhramara (Bee): Index on thumb, middle extended, ring + pinky extended."""
    if tips_touching(lm, THUMB_TIP, INDEX_TIP, 0.07):
        return fs[2]  # middle extended at minimum
    return False

def _tamrachuda(lm, fs):
    """Tamrachuda (Rooster): All fingers spread, thumb touching index base."""
    if all(fs[1:]):  # four fingers extended
        return tips_touching(lm, THUMB_TIP, INDEX_MCP, 0.08)
    return False


# ═══════════════════════════════════════════════════════════════════
#  Gesture definitions
# ═══════════════════════════════════════════════════════════════════

PATAKA       = GestureDefinition("PATAKA",        _pataka,        display_name="Pataka (Flag)",           category=_CAT, description="All fingers together")
TRIPATAKA    = GestureDefinition("TRIPATAKA",     _tripataka,     display_name="Tripataka (Three Parts)", category=_CAT, description="Ring finger bent")
ARDHAPATAKA  = GestureDefinition("ARDHAPATAKA",   _ardhapataka,   display_name="Ardhapataka (Half Flag)", category=_CAT, description="Pinky bent")
KARTARIMUKHA = GestureDefinition("KARTARIMUKHA",  _kartarimukha,  display_name="Kartarimukha (Scissors)", category=_CAT, description="Index + middle spread")
MAYURA       = GestureDefinition("MAYURA",        _mayura,        display_name="Mayura (Peacock)",        category=_CAT, description="Ring on thumb")
ARDHACHANDRA = GestureDefinition("ARDHACHANDRA",  _ardhachandra,  display_name="Ardhachandra (Half Moon)",category=_CAT, description="All fingers spread wide")
MUSHTI       = GestureDefinition("MUSHTI",        _mushti,        display_name="Mushti (Fist)",           category=_CAT)
SIKHARA      = GestureDefinition("SIKHARA",       _sikhara,       display_name="Sikhara (Peak)",          category=_CAT, description="Thumb up")
KAPITTHA     = GestureDefinition("KAPITTHA",      _kapittha,      display_name="Kapittha (Wood Apple)",   category=_CAT, description="Index on thumb")
SUCHI        = GestureDefinition("SUCHI",         _suchi,         display_name="Suchi (Needle)",          category=_CAT, description="Index pointing up")
CHANDRAKALA  = GestureDefinition("CHANDRAKALA",   _chandrakala,   display_name="Chandrakala (Crescent)",  category=_CAT, description="Thumb + index out")
KANGULA      = GestureDefinition("KANGULA",       _kangula,       display_name="Kangula (Bell)",          category=_CAT, description="Only ring finger")
ALAPADMA     = GestureDefinition("ALAPADMA",      _alapadma,      display_name="Alapadma (Full Lotus)",   category=_CAT, description="All fingers spread wide")
MUKULA       = GestureDefinition("MUKULA",        _mukula,        display_name="Mukula (Bud)",            category=_CAT, description="All tips touching")
HAMSASYA     = GestureDefinition("HAMSASYA",      _hamsasya,      display_name="Hamsasya (Swan Beak)",    category=_CAT, description="Thumb + index tip touching")
SIMHAMUKHA   = GestureDefinition("SIMHAMUKHA",    _simhamukha,    display_name="Simhamukha (Lion Face)",  category=_CAT, description="Thumb + index + pinky")
MRIGASHIRSHA = GestureDefinition("MRIGASHIRSHA",  _mrigashirsha,  display_name="Mrigashirsha (Deer Head)",category=_CAT, description="Pinky+thumb out, index bent")
BHRAMARA     = GestureDefinition("BHRAMARA",      _bhramara,      display_name="Bhramara (Bee)",          category=_CAT, description="Index on thumb, middle up")
TAMRACHUDA   = GestureDefinition("TAMRACHUDA",    _tamrachuda,    display_name="Tamrachuda (Rooster)",    category=_CAT, description="Fingers spread, thumb at index base")

# ── Pack ─────────────────────────────────────────────────────────

pack = GesturePack("mudras", [
    # Distance-based (most specific)
    MUKULA, MAYURA, KAPITTHA, HAMSASYA, BHRAMARA, TAMRACHUDA,
    # Spread-based
    ALAPADMA, ARDHACHANDRA, PATAKA, KARTARIMUKHA,
    # Unique finger states
    TRIPATAKA, ARDHAPATAKA, KANGULA, MRIGASHIRSHA, SIMHAMUKHA,
    # Orientation-based
    SIKHARA, SUCHI,
    # Simple
    CHANDRAKALA, MUSHTI,
])
