"""Standalone conformance tests for the minimal external plugin example."""

from __future__ import annotations

from gestures.plugins import PluginRegistry, assert_gesture_pack_plugin, assert_plugin_conforms
from minimal_plugin import PLUGIN_MANIFEST, build_pack, create_plugin


def test_minimal_plugin_conforms() -> None:
    manifest, factory = create_plugin()
    assert manifest == PLUGIN_MANIFEST
    pack = factory()
    assert_plugin_conforms(manifest, pack)
    assert_gesture_pack_plugin(pack)
    assert pack.gesture_names == ["INDEX_ONLY_UP"]

    reg = PluginRegistry()
    reg.register(manifest, factory)
    activated = reg.activate("minimal_hello")
    assert activated.name == "minimal_hello"
    reg.close_all()
