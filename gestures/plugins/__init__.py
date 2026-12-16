"""Explicit plugin manifest, discovery, registry & conformance kit."""

from gestures.plugins.discovery import (
    ENTRY_POINT_GROUP,
    discover_entry_point_plugins,
    load_manifest_json,
    register_into,
)
from gestures.plugins.registry import (
    PluginConformanceResult,
    PluginManifest,
    PluginRegistry,
    SUPPORTED_EXTENSION_POINTS,
    default_plugin_registry,
    run_plugin_conformance,
)
from gestures.plugins.testing import (
    assert_backend_plugin,
    assert_classifier_plugin,
    assert_gesture_pack_plugin,
    assert_input_source_plugin,
    assert_plugin_conforms,
    assert_tracker_plugin,
)

__all__ = [
    "ENTRY_POINT_GROUP",
    "PluginConformanceResult",
    "PluginManifest",
    "PluginRegistry",
    "SUPPORTED_EXTENSION_POINTS",
    "assert_backend_plugin",
    "assert_classifier_plugin",
    "assert_gesture_pack_plugin",
    "assert_input_source_plugin",
    "assert_plugin_conforms",
    "assert_tracker_plugin",
    "default_plugin_registry",
    "discover_entry_point_plugins",
    "load_manifest_json",
    "register_into",
    "run_plugin_conformance",
]
