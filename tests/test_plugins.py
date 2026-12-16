"""Tests for Phase 25 — Plugin Manifests, Compatibility Checks, Registry & Conformance Kit."""

from __future__ import annotations

import pytest

from gestures.plugins import PluginManifest, PluginRegistry, run_plugin_conformance


class _FakeTrackerPlugin:
    def __init__(self):
        self.objects = {}

    def update(self, centroids):
        self.objects = {i + 1: c for i, c in enumerate(centroids)}
        return list(self.objects.keys())

    def reset(self):
        self.objects.clear()


class _BadTrackerPlugin:
    pass


def test_plugin_registration_compatibility_and_conformance():
    reg = PluginRegistry(gestures_version="0.1.0")
    manifest = PluginManifest(
        name="custom_kalman_tracker",
        version="1.0.0",
        extension_point="tracker",
        min_gestures_version="0.1.0",
        max_gestures_version="0.9.0",
        license="MIT",
        author="ThirdParty",
        capabilities=("3d_tracking",),
    )
    reg.register(manifest, _FakeTrackerPlugin)
    assert [m.name for m in reg.list_manifests(extension_point="tracker")] == ["custom_kalman_tracker"]

    plugin = reg.activate("custom_kalman_tracker")
    assert run_plugin_conformance(manifest, plugin).passed is True
    assert run_plugin_conformance(manifest, _BadTrackerPlugin()).passed is False

    incompatible = PluginManifest(
        name="future_only",
        version="2.0.0",
        extension_point="tracker",
        min_gestures_version="2.0.0",
    )
    with pytest.raises(ValueError):
        reg.register(incompatible, _FakeTrackerPlugin)
