"""Opt-in entry-point discovery, JSON manifest loading, and registry integration."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from importlib import metadata
import json
from pathlib import Path
from typing import Any

from gestures.plugins.registry import (
    PluginManifest,
    PluginRegistry,
    default_plugin_registry,
    run_plugin_conformance,
)

ENTRY_POINT_GROUP = "gestures.plugins"


def load_manifest_json(path: str | Path) -> PluginManifest:
    """Load and validate a :class:`PluginManifest` from a JSON file."""
    raw = Path(path).read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Plugin manifest JSON must contain a top-level object.")
    return PluginManifest.from_dict(data)


def _unpack_plugin_entry(loaded: Any) -> tuple[PluginManifest, Callable[[], Any]]:
    """Extract ``(manifest, factory)`` from a loaded entry-point object."""
    if callable(loaded) and not (hasattr(loaded, "manifest") and hasattr(loaded, "factory")):
        loaded = loaded()
    if isinstance(loaded, tuple) and len(loaded) == 2 and isinstance(loaded[0], PluginManifest) and callable(loaded[1]):
        return loaded[0], loaded[1]
    manifest = getattr(loaded, "manifest", None)
    factory = getattr(loaded, "factory", None) or getattr(loaded, "create", None)
    if isinstance(manifest, PluginManifest) and callable(factory):
        return manifest, factory
    raise TypeError(
        "Entry point must return (PluginManifest, factory) or expose .manifest and .factory/.create."
    )


def discover_entry_point_plugins(
    registry: PluginRegistry | None = None,
    *,
    group: str = ENTRY_POINT_GROUP,
    entry_points_provider: Callable[[], Iterable[Any]] | None = None,
    allow_untrusted: bool = False,
    overwrite: bool = False,
) -> list[PluginManifest]:
    """Explicitly discover and register plugins from Python package entry points.

    Never runs automatically during ``import gestures``.
    """
    target = default_plugin_registry if registry is None else registry
    if entry_points_provider is not None:
        eps = list(entry_points_provider())
    else:
        eps = list(metadata.entry_points(group=group))

    registered: list[PluginManifest] = []
    for ep in eps:
        loaded = ep.load()
        manifest, factory = _unpack_plugin_entry(loaded)
        target.register(
            manifest,
            factory,
            overwrite=overwrite,
            allow_untrusted=allow_untrusted,
        )
        registered.append(manifest)
    return registered


def register_into(
    registry: PluginRegistry,
    name: str,
    *,
    backend_registry: Any = None,
    model_registry: Any = None,
    pack_registry: Any = None,
    overwrite: bool = False,
    allow_untrusted: bool = False,
) -> Any:
    """Register a validated plugin factory into the matching core runtime registry."""
    manifest = registry.get_manifest(name)
    factory = registry.get_factory(name)
    if not manifest.trusted_in_process and not allow_untrusted:
        raise PermissionError(
            f"Plugin {manifest.name!r} is marked trusted_in_process=False. "
            "Pass allow_untrusted=True only after reviewing the plugin code."
        )
    manifest.check_compatibility(registry.gestures_version)

    ep = manifest.extension_point
    if ep == "backend" and backend_registry is not None:
        backend_registry.register(
            manifest.name,
            factory,
            overwrite=overwrite,
            implemented=True,
            is_placeholder=False,
            available=True,
            description=manifest.description or None,
        )
        return backend_registry

    if ep == "backend" and model_registry is not None:
        model_registry.register(manifest.name, factory, overwrite=overwrite)
        return model_registry

    if ep == "gesture_pack" and pack_registry is not None:
        from gestures.packs.manifest import PackManifest

        pack_obj = factory()
        conformance = run_plugin_conformance(manifest, pack_obj)
        if not conformance.passed:
            raise TypeError(f"Gesture pack plugin {manifest.name!r} failed conformance: {conformance.errors}")
        pack_manifest = getattr(pack_obj, "manifest", None)
        if not isinstance(pack_manifest, PackManifest):
            pack_manifest = PackManifest(
                name=manifest.name,
                version=manifest.version,
                license=manifest.license if manifest.license != "UNSPECIFIED" else "MIT",
                author=manifest.author,
                gesture_names=tuple(pack_obj.gesture_names),
                description=manifest.description,
            )
        pack_registry.register(pack_manifest, lambda: pack_obj, overwrite=overwrite)
        return pack_registry

    if model_registry is not None and ep in {"classifier", "tracker", "renderer"}:
        model_registry.register(manifest.name, factory, overwrite=overwrite)
        return model_registry

    raise ValueError(
        f"No compatible target registry provided for plugin {manifest.name!r} (extension_point={ep!r})."
    )


__all__ = [
    "ENTRY_POINT_GROUP",
    "discover_entry_point_plugins",
    "load_manifest_json",
    "register_into",
]
