"""Dynamic (temporal sequence) hand gesture pack definitions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

from gestures.packs.manifest import PackManifest
from gestures.temporal.rules import swipe_left, swipe_right, wave


def is_circle_clockwise(
    sequence: Sequence[Any],
    *,
    min_radius: float = 0.04,
    min_points: int = 8,
) -> bool:
    """Detect a closed clockwise wrist loop across a sequence of FeatureFrames."""
    pts = [
        f.features.positions["wrist"]
        for f in sequence
        if "wrist" in f.features.positions
    ]
    if len(pts) < min_points:
        return False
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    radii = [math.hypot(p[0] - cx, p[1] - cy) for p in pts]
    if (sum(radii) / len(radii)) < min_radius:
        return False

    total_angle = 0.0
    for p0, p1 in zip(pts, pts[1:]):
        a0 = math.atan2(p0[1] - cy, p0[0] - cx)
        a1 = math.atan2(p1[1] - cy, p1[0] - cx)
        da = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
        total_angle += da
    # Clockwise in image coords (+y downward) corresponds to positive angle sweep >= ~220 deg.
    return total_angle >= math.radians(220.0)


def is_flick_up(
    sequence: Sequence[Any],
    *,
    min_upward_displacement: float = 0.12,
    min_peak_speed: float = 0.35,
) -> bool:
    """Detect a rapid upward wrist flick (``-y`` direction in normalized image space)."""
    pts = [
        f.features.positions["wrist"]
        for f in sequence
        if "wrist" in f.features.positions
    ]
    if len(pts) < 2:
        return False
    dy = pts[0][1] - pts[-1][1]  # positive means upward in image coords
    if dy < min_upward_displacement:
        return False
    peak_speed = max(
        (abs(f.features.velocities.get("wrist_velocity_y", 0.0)) for f in sequence),
        default=0.0,
    )
    return peak_speed >= min_peak_speed


@dataclass(frozen=True, slots=True)
class DynamicGestureDefinition:
    """Definition for a temporal hand gesture operating on feature sequences."""

    name: str
    detect: Callable[[Sequence[Any]], bool]
    display_name: str = ""
    category: str = "dynamic"
    min_frames: int = 5
    description: str = ""

    def __post_init__(self) -> None:
        if not self.display_name:
            object.__setattr__(self, "display_name", self.name.replace("_", " ").title())


SWIPE_LEFT = DynamicGestureDefinition(
    "SWIPE_LEFT",
    swipe_left,
    description="Leftward hand trajectory.",
    min_frames=4,
)
SWIPE_RIGHT = DynamicGestureDefinition(
    "SWIPE_RIGHT",
    swipe_right,
    description="Rightward hand trajectory.",
    min_frames=4,
)
WAVE = DynamicGestureDefinition(
    "WAVE",
    wave,
    description="Side-to-side oscillating hand wave.",
    min_frames=6,
)
CIRCLE_CW = DynamicGestureDefinition(
    "CIRCLE_CW",
    is_circle_clockwise,
    description="Clockwise circular hand motion.",
    min_frames=8,
)
FLICK_UP = DynamicGestureDefinition(
    "FLICK_UP",
    is_flick_up,
    description="Fast upward wrist flick.",
    min_frames=3,
)


class DynamicGesturePack:
    """Ordered collection of temporal hand gesture definitions."""

    def __init__(
        self,
        name: str,
        gestures: Sequence[DynamicGestureDefinition],
        *,
        manifest: PackManifest | None = None,
    ) -> None:
        self.name = name
        self._gestures = list(gestures)
        self.manifest = manifest

    @property
    def gesture_names(self) -> list[str]:
        return [g.name for g in self._gestures]

    def classify_sequence(self, sequence: Sequence[Any]) -> str:
        """Return matching dynamic gesture name or ``"UNKNOWN"``."""
        for g in self._gestures:
            if len(sequence) >= g.min_frames and g.detect(sequence):
                return g.name
        return "UNKNOWN"

    def to_ruleset(self) -> dict[str, Callable[[Sequence[Any]], bool]]:
        """Convert into a ruleset compatible with :class:`RuleBasedTemporalClassifier`."""
        return {g.name: g.detect for g in self._gestures}

    def __iter__(self):
        return iter(self._gestures)

    def __len__(self) -> int:
        return len(self._gestures)


manifest = PackManifest(
    name="dynamic",
    version="1.0.0",
    task="hand",
    required_landmarks=21,
    coordinate_space="feature_sequence",
    classifier_type="temporal_rule",
    license="MIT",
    provenance="built-in",
    limitations="Heuristic trajectory rules tuned for single-person front-facing camera coordinates.",
    gesture_names=("SWIPE_LEFT", "SWIPE_RIGHT", "WAVE", "CIRCLE_CW", "FLICK_UP"),
    description="Built-in dynamic temporal hand gesture pack.",
)

pack = DynamicGesturePack(
    "dynamic",
    [CIRCLE_CW, FLICK_UP, WAVE, SWIPE_LEFT, SWIPE_RIGHT],
    manifest=manifest,
)

__all__ = [
    "CIRCLE_CW",
    "DynamicGestureDefinition",
    "DynamicGesturePack",
    "FLICK_UP",
    "SWIPE_LEFT",
    "SWIPE_RIGHT",
    "WAVE",
    "is_circle_clockwise",
    "is_flick_up",
    "manifest",
    "pack",
]
