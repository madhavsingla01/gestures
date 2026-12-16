"""Base classes for the gesture pack system."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Any, TYPE_CHECKING

from gestures.packs.manifest import PackManifest

if TYPE_CHECKING:
    from gestures.core.types import Landmark


@dataclass
class GestureDefinition:
    """A single gesture with its detection logic and metadata.

    Attributes:
        name: Machine-readable identifier (e.g. ``"THUMBS_UP"``, ``"A"``).
        detect: Detection function ``(landmarks, finger_state) → bool``.
        display_name: Human-readable label (e.g. ``"Thumbs Up"``).
        category: Pack category (e.g. ``"static"``, ``"asl"``, ``"mudras"``).
        emoji: Optional emoji representation.
        description: Optional longer description of the gesture.
    """

    name: str
    detect: Callable[[list[Landmark], list[bool]], bool]
    display_name: str = ""
    category: str = ""
    emoji: str = ""
    description: str = ""
    on_detect: Callable[[], None] | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not self.display_name:
            self.display_name = self.name.replace("_", " ").title()

    def __repr__(self) -> str:
        e = f" {self.emoji}" if self.emoji else ""
        return f"Gesture({self.name!r}{e})"


UNKNOWN = GestureDefinition(
    name="UNKNOWN",
    detect=lambda _lm, _fs: False,
    display_name="Unknown",
    category="system",
)


class GesturePack:
    """An ordered collection of gesture definitions.

    Packs can be combined with ``+`` and iterated over.

    Examples::

        from gestures.packs.hand import static, numbers

        combined = static + numbers
        model = HandModel(config=cfg, gesture_pack=combined)
    """

    def __init__(
        self,
        name: str,
        gestures: list[GestureDefinition],
        *,
        manifest: PackManifest | None = None,
    ) -> None:
        self.name = name
        self._gestures: list[GestureDefinition] = list(gestures)
        self.manifest = manifest

    def with_manifest(self, manifest: PackManifest) -> GesturePack:
        """Return a shallow copy of this pack with ``manifest`` attached."""
        return GesturePack(self.name, self._gestures, manifest=manifest)

    # ── Combination ──────────────────────────────────────────────

    def __add__(self, other: GesturePack) -> GesturePack:
        """Merge two packs (``self`` gestures are checked first)."""
        return GesturePack(
            name=f"{self.name}+{other.name}",
            gestures=self._gestures + other._gestures,
        )

    def __radd__(self, other: Any) -> GesturePack:
        """Support ``sum([pack1, pack2], start=GesturePack.empty())``."""
        if other == 0 or other is None:
            return self
        return NotImplemented

    # ── Container protocol ───────────────────────────────────────

    def __iter__(self):
        return iter(self._gestures)

    def __len__(self) -> int:
        return len(self._gestures)

    def __contains__(self, name: str) -> bool:
        return any(g.name == name for g in self._gestures)

    def __repr__(self) -> str:
        return f"GesturePack({self.name!r}, {len(self._gestures)} gestures)"

    # ── Utilities ────────────────────────────────────────────────

    @property
    def gesture_names(self) -> list[str]:
        """List all gesture names in this pack."""
        return [g.name for g in self._gestures]

    def get(self, name: str) -> GestureDefinition | None:
        """Look up a gesture by name."""
        for g in self._gestures:
            if g.name == name:
                return g
        return None

    @staticmethod
    def empty() -> GesturePack:
        """Return an empty pack (useful as ``sum()`` start value)."""
        return GesturePack("empty", [])

    # ── Classification ───────────────────────────────────────────

    def classify(
        self,
        landmarks: list[Landmark],
        finger_state: list[bool],
    ) -> GestureDefinition:
        """Return the first matching gesture, or ``UNKNOWN``.

        Gestures are evaluated in insertion order — place more-specific
        definitions before general ones when building the pack.
        """
        for gesture in self._gestures:
            try:
                if gesture.detect(landmarks, finger_state):
                    return gesture
            except (IndexError, AttributeError):
                continue
        return UNKNOWN


__all__ = ["GestureDefinition", "GesturePack", "UNKNOWN"]
