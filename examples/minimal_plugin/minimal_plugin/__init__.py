"""Minimal standalone external plugin exposing a custom gesture pack."""

from __future__ import annotations

from collections.abc import Callable

from gestures.packs.base import GestureDefinition, GesturePack
from gestures.plugins import PluginManifest

PLUGIN_MANIFEST = PluginManifest(
    name="minimal_hello",
    version="0.1.0",
    extension_point="gesture_pack",
    min_gestures_version="0.1.0",
    license="MIT",
    author="Gestures Contributors",
    capabilities=("hand", "rule"),
    trusted_in_process=True,
    description="Minimal example gesture pack plugin defining a single rule.",
)


def build_pack() -> GesturePack:
    """Create the example :class:`GesturePack` without editing core ``gestures``."""
    return GesturePack(
        name="minimal_hello",
        gestures=[
            GestureDefinition(
                name="INDEX_ONLY_UP",
                detect=lambda _lm, fs: len(fs) >= 5 and fs[1] and not any(fs[2:5]),
                display_name="Index Only Up",
                category="example",
                description="Triggered when only the index finger is extended.",
            )
        ],
    )


def create_plugin() -> tuple[PluginManifest, Callable[[], GesturePack]]:
    """Entry-point hook registered under ``[project.entry-points."gestures.plugins"]``."""
    return PLUGIN_MANIFEST, build_pack


__all__ = ["PLUGIN_MANIFEST", "build_pack", "create_plugin"]
