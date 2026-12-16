"""Explicit plugin manifest, compatibility validation, registry & conformance test kit."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import re
import threading
from typing import Any

from gestures.core.backend import BackendProtocol
from gestures.core.protocols import (
    EnhancerProtocol,
    EventBusProtocol,
    EventSinkProtocol,
    FeatureExtractorProtocol,
    FusionStrategyProtocol,
    GestureClassifierProtocol,
    GesturePackProtocol,
    InputSourceProtocol,
    OrchestratedEventBusProtocol,
    RendererProtocol,
    TemporalClassifierProtocol,
    TrackerProtocol,
    VectorRendererProtocol,
)

SUPPORTED_EXTENSION_POINTS = frozenset(
    {
        "backend",
        "input_source",
        "preprocessor",
        "postprocessor",
        "tracker",
        "classifier",
        "temporal_classifier",
        "feature_extractor",
        "enhancer",
        "gesture_pack",
        "fusion_rule",
        "renderer",
        "event_sink",
    }
)

_VERSION_RE = re.compile(
    r"^(?P<major>\d+)(?:\.(?P<minor>\d+))?(?:\.(?P<patch>\d+))?"
    r"(?:[-.]?(?P<pre_tag>a|alpha|b|beta|rc|pre|dev)[-.]?(?P<pre_num>\d*))?"
    r"(?:\+[0-9A-Za-z.-]+)?$",
    re.IGNORECASE,
)

_PRE_ORDER: dict[str, int] = {
    "dev": 0,
    "a": 1,
    "alpha": 1,
    "b": 2,
    "beta": 2,
    "pre": 3,
    "rc": 3,
}


def _parse_version_key(version: str) -> tuple[int, int, int, int, int, int]:
    """Parse a SemVer or PEP 440 version string into a sortable tuple.

    Pre-releases sort strictly below the corresponding final release
    (e.g. ``0.1.0dev1 < 0.1.0a1 < 0.1.0b2 < 0.1.0rc1 < 0.1.0``).
    """
    text = str(version).strip()
    match = _VERSION_RE.match(text)
    if match is None:
        raise ValueError(f"Invalid version string {version!r}. Expected SemVer/PEP 440 format (e.g. '1.2.3' or '0.1.0rc1').")
    major = int(match.group("major"))
    minor = int(match.group("minor") or 0)
    patch = int(match.group("patch") or 0)
    pre_tag = match.group("pre_tag")
    if pre_tag is None:
        return (major, minor, patch, 1, 0, 0)
    pre_rank = _PRE_ORDER[pre_tag.lower()]
    pre_num = int(match.group("pre_num") or 0)
    return (major, minor, patch, 0, pre_rank, pre_num)


def _default_gestures_version() -> str:
    try:
        from gestures import __version__

        return str(__version__)
    except Exception:
        return "0.1.0"


@dataclass(frozen=True, slots=True)
class PluginManifest:
    """Metadata descriptor for an explicit in-process Python extension plugin."""

    name: str
    version: str
    extension_point: str
    min_gestures_version: str = "0.1.0"
    max_gestures_version: str | None = None
    license: str = "UNSPECIFIED"
    author: str = "unknown"
    dependencies: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    trusted_in_process: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("PluginManifest.name cannot be empty.")
        if self.extension_point not in SUPPORTED_EXTENSION_POINTS:
            raise ValueError(
                f"Unsupported extension_point {self.extension_point!r}. "
                f"Expected one of {sorted(SUPPORTED_EXTENSION_POINTS)}."
            )
        _parse_version_key(self.version)
        low = _parse_version_key(self.min_gestures_version)
        if self.max_gestures_version is not None:
            high = _parse_version_key(self.max_gestures_version)
            if low > high:
                raise ValueError(
                    f"PluginManifest min_gestures_version ({self.min_gestures_version!r}) "
                    f"cannot exceed max_gestures_version ({self.max_gestures_version!r})."
                )
        for dep in self.dependencies:
            if not isinstance(dep, str) or not dep.strip():
                raise ValueError("PluginManifest.dependencies entries must be non-empty strings.")

    def check_compatibility(self, gestures_version: str) -> None:
        """Raise ``ValueError`` when ``gestures_version`` falls outside declared range."""
        cur = _parse_version_key(gestures_version)
        low = _parse_version_key(self.min_gestures_version)
        if cur < low:
            raise ValueError(
                f"Plugin {self.name!r} requires gestures >= {self.min_gestures_version}, found {gestures_version}."
            )
        if self.max_gestures_version is not None:
            high = _parse_version_key(self.max_gestures_version)
            if cur > high:
                raise ValueError(
                    f"Plugin {self.name!r} requires gestures <= {self.max_gestures_version}, found {gestures_version}."
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "extension_point": self.extension_point,
            "min_gestures_version": self.min_gestures_version,
            "max_gestures_version": self.max_gestures_version,
            "license": self.license,
            "author": self.author,
            "dependencies": list(self.dependencies),
            "capabilities": list(self.capabilities),
            "trusted_in_process": self.trusted_in_process,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PluginManifest:
        """Deserialize and validate a :class:`PluginManifest` from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("PluginManifest payload must be a mapping.")
        return cls(
            name=str(data["name"]),
            version=str(data["version"]),
            extension_point=str(data["extension_point"]),
            min_gestures_version=str(data.get("min_gestures_version", "0.1.0")),
            max_gestures_version=str(data["max_gestures_version"])
            if data.get("max_gestures_version") is not None
            else None,
            license=str(data.get("license", "UNSPECIFIED")),
            author=str(data.get("author", "unknown")),
            dependencies=tuple(str(d) for d in (data.get("dependencies") or ())),
            capabilities=tuple(str(c) for c in (data.get("capabilities") or ())),
            trusted_in_process=bool(data.get("trusted_in_process", True)),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True, slots=True)
class PluginConformanceResult:
    """Result from :func:`run_plugin_conformance`."""

    plugin_name: str
    extension_point: str
    passed: bool
    errors: tuple[str, ...] = field(default_factory=tuple)


class PluginRegistry:
    """Explicit, thread-safe opt-in registry that never runs third-party imports on startup."""

    def __init__(self, *, gestures_version: str | None = None) -> None:
        self.gestures_version = (
            _default_gestures_version() if gestures_version is None else str(gestures_version)
        )
        _parse_version_key(self.gestures_version)
        self._lock = threading.RLock()
        self._entries: dict[str, tuple[PluginManifest, Callable[[], Any]]] = {}
        self._active: dict[str, Any] = {}

    def register(
        self,
        manifest: PluginManifest,
        factory: Callable[[], Any],
        *,
        overwrite: bool = False,
        allow_untrusted: bool = False,
    ) -> None:
        if not manifest.trusted_in_process and not allow_untrusted:
            raise PermissionError(
                f"Plugin {manifest.name!r} is marked trusted_in_process=False. "
                "Pass allow_untrusted=True only after reviewing the plugin code."
            )
        manifest.check_compatibility(self.gestures_version)
        if not callable(factory):
            raise TypeError("factory must be callable.")
        key = manifest.name.strip().lower()
        with self._lock:
            if key in self._entries and not overwrite:
                raise ValueError(f"Plugin {manifest.name!r} is already registered.")
            self._entries[key] = (manifest, factory)

    def unregister(self, name: str) -> None:
        """Deactivate (closing if supported) and remove ``name`` from the registry."""
        key = name.strip().lower()
        with self._lock:
            if key not in self._entries:
                raise KeyError(f"Unknown plugin {name!r}.")
            self.deactivate(name)
            del self._entries[key]

    def get_manifest(self, name: str) -> PluginManifest:
        """Return the registered :class:`PluginManifest` for ``name``."""
        key = name.strip().lower()
        with self._lock:
            if key not in self._entries:
                raise KeyError(f"Unknown plugin {name!r}.")
            return self._entries[key][0]

    def get_factory(self, name: str) -> Callable[[], Any]:
        """Return the registered factory callable for ``name``."""
        key = name.strip().lower()
        with self._lock:
            if key not in self._entries:
                raise KeyError(f"Unknown plugin {name!r}.")
            return self._entries[key][1]

    def list_manifests(self, *, extension_point: str | None = None) -> tuple[PluginManifest, ...]:
        with self._lock:
            items = [m for m, _ in self._entries.values()]
        if extension_point is not None:
            items = [m for m in items if m.extension_point == extension_point]
        return tuple(sorted(items, key=lambda m: m.name))

    def activate(self, name: str, *, allow_untrusted: bool = False) -> Any:
        """Validate compatibility and dependencies, instantiate via factory, and track for cleanup."""
        key = name.strip().lower()
        with self._lock:
            if key not in self._entries:
                raise KeyError(f"Unknown plugin {name!r}.")
            manifest, factory = self._entries[key]
            if not manifest.trusted_in_process and not allow_untrusted:
                raise PermissionError(
                    f"Plugin {manifest.name!r} is marked trusted_in_process=False. "
                    "Pass allow_untrusted=True only after reviewing the plugin code."
                )
            manifest.check_compatibility(self.gestures_version)
            missing_deps = [dep for dep in manifest.dependencies if dep.strip().lower() not in self._entries]
            if missing_deps:
                raise ValueError(
                    f"Plugin {manifest.name!r} is missing required plugin dependencies: {missing_deps}."
                )
            if key in self._active:
                return self._active[key]
            instance = factory()
            self._active[key] = instance
            return instance

    def deactivate(self, name: str) -> None:
        """Remove the active instance for ``name`` and call ``close()`` if available."""
        key = name.strip().lower()
        with self._lock:
            instance = self._active.pop(key, None)
        if instance is not None:
            close_fn = getattr(instance, "close", None)
            if callable(close_fn):
                close_fn()

    def close_all(self) -> None:
        """Deactivate and close every active plugin instance in reverse activation order."""
        with self._lock:
            names = list(reversed(self._active.keys()))
        for key in names:
            self.deactivate(key)


default_plugin_registry = PluginRegistry()


def run_plugin_conformance(manifest: PluginManifest, instance: Any) -> PluginConformanceResult:
    """Verify an instantiated extension honors the real contract for its extension point."""
    errors: list[str] = []
    ep = manifest.extension_point
    if ep == "tracker" and not isinstance(instance, TrackerProtocol):
        errors.append("Tracker plugin does not satisfy TrackerProtocol.")
    elif ep == "renderer" and not (
        isinstance(instance, RendererProtocol) or isinstance(instance, VectorRendererProtocol)
    ):
        errors.append("Renderer plugin does not satisfy RendererProtocol or VectorRendererProtocol.")
    elif ep == "classifier" and not isinstance(instance, GestureClassifierProtocol):
        errors.append("Classifier plugin does not satisfy GestureClassifierProtocol.")
    elif ep == "temporal_classifier" and not isinstance(instance, TemporalClassifierProtocol):
        errors.append("Temporal classifier plugin does not satisfy TemporalClassifierProtocol.")
    elif ep == "feature_extractor" and not isinstance(instance, FeatureExtractorProtocol):
        errors.append("Feature extractor plugin does not satisfy FeatureExtractorProtocol.")
    elif ep == "enhancer" and not isinstance(instance, EnhancerProtocol):
        errors.append("Enhancer plugin does not satisfy EnhancerProtocol.")
    elif ep == "event_sink" and not (
        isinstance(instance, EventSinkProtocol)
        or isinstance(instance, EventBusProtocol)
        or isinstance(instance, OrchestratedEventBusProtocol)
        or callable(instance)
    ):
        errors.append(
            "Event sink plugin must satisfy EventSinkProtocol, EventBusProtocol, OrchestratedEventBusProtocol, or be callable."
        )
    elif ep == "backend" and not isinstance(instance, BackendProtocol):
        errors.append("Backend plugin does not satisfy BackendProtocol.")
    elif ep == "input_source" and not isinstance(instance, InputSourceProtocol):
        errors.append("Input source plugin does not satisfy InputSourceProtocol.")
    elif ep in {"preprocessor", "postprocessor"}:
        if not (callable(instance) or callable(getattr(instance, "process", None))):
            errors.append(f"{ep.title()} plugin must be callable or define .process().")
    elif ep == "gesture_pack" and not isinstance(instance, GesturePackProtocol):
        errors.append("Gesture pack plugin does not satisfy GesturePackProtocol.")
    elif ep == "fusion_rule" and not (callable(instance) or isinstance(instance, FusionStrategyProtocol)):
        errors.append("Fusion rule plugin must be callable or satisfy FusionStrategyProtocol.")

    return PluginConformanceResult(
        plugin_name=manifest.name,
        extension_point=ep,
        passed=not errors,
        errors=tuple(errors),
    )


__all__ = [
    "PluginConformanceResult",
    "PluginManifest",
    "PluginRegistry",
    "SUPPORTED_EXTENSION_POINTS",
    "default_plugin_registry",
    "run_plugin_conformance",
]
