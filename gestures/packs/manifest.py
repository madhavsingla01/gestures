"""Gesture pack manifests, metadata-first lazy discovery, and conformance validation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class PackManifest:
    """Validated descriptor for built-in or third-party gesture packs."""

    name: str
    version: str = "1.0.0"
    task: str = "hand"
    required_landmarks: int = 21
    coordinate_space: str = "normalized"
    classifier_type: str = "rule"
    license: str = "MIT"
    author: str = "Gestures Contributors"
    provenance: str = "built-in"
    dependencies: tuple[str, ...] = ()
    limitations: str = ""
    gesture_names: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate manifest invariants and raise ``ValueError`` on invalid metadata."""
        if not self.name or not self.name.strip():
            raise ValueError("PackManifest.name cannot be empty.")
        if not self.version or not self.version.strip():
            raise ValueError("PackManifest.version cannot be empty.")
        if self.task not in {"hand", "face", "pose", "multimodal", "interaction"}:
            raise ValueError(f"Unsupported pack task {self.task!r}.")
        if isinstance(self.required_landmarks, bool) or self.required_landmarks < 0:
            raise ValueError("required_landmarks must be a non-negative integer.")
        if self.coordinate_space not in {"normalized", "pixel", "world", "feature_sequence"}:
            raise ValueError(f"Unsupported coordinate_space {self.coordinate_space!r}.")
        if not self.license or not self.license.strip():
            raise ValueError("PackManifest.license cannot be empty.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "task": self.task,
            "required_landmarks": self.required_landmarks,
            "coordinate_space": self.coordinate_space,
            "classifier_type": self.classifier_type,
            "license": self.license,
            "author": self.author,
            "provenance": self.provenance,
            "dependencies": list(self.dependencies),
            "limitations": self.limitations,
            "gesture_names": list(self.gesture_names),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PackManifest:
        return cls(
            name=str(data["name"]),
            version=str(data.get("version", "1.0.0")),
            task=str(data.get("task", "hand")),
            required_landmarks=int(data.get("required_landmarks", 21)),
            coordinate_space=str(data.get("coordinate_space", "normalized")),
            classifier_type=str(data.get("classifier_type", "rule")),
            license=str(data.get("license", "MIT")),
            author=str(data.get("author", "unknown")),
            provenance=str(data.get("provenance", "external")),
            dependencies=tuple(str(d) for d in (data.get("dependencies") or ())),
            limitations=str(data.get("limitations", "")),
            gesture_names=tuple(str(g) for g in (data.get("gesture_names") or ())),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True, slots=True)
class PackConformanceReport:
    """Summary from :func:`validate_pack_conformance`."""

    pack_name: str
    passed: bool
    positive_checked: int
    positive_matched: int
    negative_checked: int
    false_positives: int
    failures: tuple[str, ...] = field(default_factory=tuple)


class PackRegistry:
    """Metadata-first lazy registry of built-in and custom gesture packs."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[PackManifest, Callable[[], Any]]] = {}

    def register(
        self,
        manifest: PackManifest,
        loader: Callable[[], Any],
        *,
        overwrite: bool = False,
    ) -> None:
        """Register a pack factory under ``manifest.name`` without eagerly executing it."""
        key = manifest.name.strip().lower()
        if key in self._entries and not overwrite:
            raise ValueError(f"Pack '{manifest.name}' is already registered.")
        if not callable(loader):
            raise TypeError("loader must be callable.")
        self._entries[key] = (manifest, loader)

    def available(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    def get_manifest(self, name: str) -> PackManifest:
        key = name.strip().lower()
        if key not in self._entries:
            raise KeyError(f"Unknown gesture pack '{name}'.")
        return self._entries[key][0]

    def list_manifests(self, *, task: str | None = None) -> tuple[PackManifest, ...]:
        items = [manifest for manifest, _ in self._entries.values()]
        if task is not None:
            t = task.strip().lower()
            items = [m for m in items if m.task == t]
        return tuple(sorted(items, key=lambda m: m.name))

    def load(self, name: str) -> Any:
        key = name.strip().lower()
        if key not in self._entries:
            raise KeyError(f"Unknown gesture pack '{name}'.")
        return self._entries[key][1]()


def validate_pack_conformance(
    pack: Any,
    positive_samples: Sequence[tuple[str, Any, Any]],
    negative_samples: Sequence[tuple[Any, Any]] = (),
) -> PackConformanceReport:
    """Evaluate a static pack on ``(expected_name, landmarks, finger_state)`` conformance cases."""
    failures: list[str] = []
    pos_matched = 0
    for idx, (expected_name, landmarks, finger_state) in enumerate(positive_samples):
        got = pack.classify(landmarks, finger_state)
        got_name = getattr(got, "name", str(got))
        if got_name == expected_name:
            pos_matched += 1
        else:
            failures.append(f"positive[{idx}]: expected {expected_name}, got {got_name}")

    false_pos = 0
    for idx, (landmarks, finger_state) in enumerate(negative_samples):
        got = pack.classify(landmarks, finger_state)
        got_name = getattr(got, "name", str(got))
        if got_name != "UNKNOWN":
            false_pos += 1
            failures.append(f"negative[{idx}]: expected UNKNOWN, got {got_name}")

    manifest = getattr(pack, "manifest", None)
    if manifest is not None and not isinstance(manifest, PackManifest):
        failures.append("pack.manifest is not a PackManifest instance")

    return PackConformanceReport(
        pack_name=getattr(pack, "name", "unknown"),
        passed=not failures,
        positive_checked=len(positive_samples),
        positive_matched=pos_matched,
        negative_checked=len(negative_samples),
        false_positives=false_pos,
        failures=tuple(failures),
    )


__all__ = [
    "PackConformanceReport",
    "PackManifest",
    "PackRegistry",
    "validate_pack_conformance",
]
