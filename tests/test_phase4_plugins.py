"""Tests for Phase 4 — Plugin Ecosystem, Discovery, Lifecycle, and Conformance."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import gestures
from gestures.cli import main as cli_main
from gestures.core.backend import BackendRegistry
from gestures.core.model_registry import ModelRegistry
from gestures.core.result import VisionResult
from gestures.packs.base import GesturePack
from gestures.packs.manifest import PackRegistry
from gestures.plugins import (
    PluginManifest,
    PluginRegistry,
    SUPPORTED_EXTENSION_POINTS,
    assert_backend_plugin,
    assert_classifier_plugin,
    assert_gesture_pack_plugin,
    assert_input_source_plugin,
    assert_plugin_conforms,
    assert_tracker_plugin,
    default_plugin_registry,
    discover_entry_point_plugins,
    load_manifest_json,
    register_into,
    run_plugin_conformance,
)


class _DummyBackend:
    backend_name = "dummy_ext"

    def __init__(self) -> None:
        self.closed = False
        self.loaded = False

    @property
    def is_loaded(self) -> bool:
        return self.loaded

    @property
    def is_closed(self) -> bool:
        return self.closed

    @property
    def raw(self) -> Any:
        return None

    def load(self) -> None:
        self.loaded = True

    def detect(self, image: Any, **kwargs: Any) -> VisionResult:
        _ = (image, kwargs)
        return VisionResult(detected=True, confidence=[1.0])

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> _DummyBackend:
        return self

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None:
        self.close()


class _DummyInput:
    def __init__(self) -> None:
        self.closed = False

    def start(self) -> _DummyInput:
        return self

    def read_frame(self) -> np.ndarray:
        return np.zeros((4, 4, 3), dtype=np.uint8)

    def stop(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _DummyTracker:
    def __init__(self) -> None:
        self.objects: dict[int, tuple[float, float, float]] = {}

    def update(self, current_centroids: Any) -> list[int]:
        ids = []
        for idx, pt in enumerate(current_centroids, start=1):
            self.objects[idx] = pt
            ids.append(idx)
        return ids

    def reset(self) -> None:
        self.objects.clear()


class _DummyClassifier:
    def classify(self, features: Any) -> str:
        return f"cls:{features}"


def test_semver_prerelease_manifest_and_from_dict(tmp_path: Path) -> None:
    assert "temporal_classifier" in SUPPORTED_EXTENSION_POINTS
    assert "postprocessor" in SUPPORTED_EXTENSION_POINTS
    assert "feature_extractor" in SUPPORTED_EXTENSION_POINTS
    assert "enhancer" in SUPPORTED_EXTENSION_POINTS
    assert "fusion_rule" in SUPPORTED_EXTENSION_POINTS

    m = PluginManifest(name="pre_ok", version="0.1.0rc1", extension_point="backend", min_gestures_version="0.1.0a1")
    with pytest.raises(ValueError, match=">="):
        m.check_compatibility("0.1.0dev1")
    m.check_compatibility("0.1.0a1")
    m.check_compatibility("0.1.0")

    with pytest.raises(ValueError, match="cannot exceed"):
        PluginManifest(
            name="bad_range",
            version="1.0.0",
            extension_point="backend",
            min_gestures_version="0.2.0",
            max_gestures_version="0.1.0",
        )
    with pytest.raises(ValueError, match="Invalid version"):
        PluginManifest(name="bad_ver", version="not-a-version", extension_point="backend")
    with pytest.raises(ValueError, match="non-empty strings"):
        PluginManifest(name="bad_dep", version="1.0.0", extension_point="backend", dependencies=(" ",))

    manifest_file = tmp_path / "plugin.json"
    manifest_file.write_text(json.dumps(m.to_dict()), encoding="utf-8")
    loaded = load_manifest_json(manifest_file)
    assert loaded == m


def test_registry_trust_gate_dependencies_and_cleanup() -> None:
    reg = PluginRegistry()
    assert reg.gestures_version == gestures.__version__
    assert isinstance(default_plugin_registry, PluginRegistry)

    untrusted = PluginManifest(name="untrusted", version="1.0.0", extension_point="backend", trusted_in_process=False)
    with pytest.raises(PermissionError, match="trusted_in_process=False"):
        reg.register(untrusted, _DummyBackend)
    reg.register(untrusted, _DummyBackend, allow_untrusted=True)
    with pytest.raises(PermissionError, match="trusted_in_process=False"):
        reg.activate("untrusted")
    inst_u = reg.activate("untrusted", allow_untrusted=True)
    assert isinstance(inst_u, _DummyBackend)

    dep_plugin = PluginManifest(name="child", version="1.0.0", extension_point="backend", dependencies=("missing",))
    reg.register(dep_plugin, _DummyBackend)
    with pytest.raises(ValueError, match="missing required plugin dependencies"):
        reg.activate("child")

    good = PluginManifest(name="good", version="1.0.0", extension_point="backend")
    reg.register(good, _DummyBackend)
    b1 = reg.activate("good")
    assert reg.activate("good") is b1
    reg.close_all()
    assert b1.closed is True and inst_u.closed is True

    reg.unregister("good")
    with pytest.raises(KeyError):
        reg.get_manifest("good")


def test_discovery_register_into_and_testing_helpers() -> None:
    reg = PluginRegistry()
    ep_backend = SimpleNamespace(
        load=lambda: (
            PluginManifest(name="ext_backend", version="0.1.0", extension_point="backend"),
            _DummyBackend,
        )
    )
    ep_pack = SimpleNamespace(
        load=lambda: (
            PluginManifest(name="ext_pack", version="0.1.0", extension_point="gesture_pack"),
            lambda: GesturePack("ext_pack", []),
        )
    )
    discovered = discover_entry_point_plugins(reg, entry_points_provider=lambda: [ep_backend, ep_pack])
    assert {m.name for m in discovered} == {"ext_backend", "ext_pack"}

    b_reg = BackendRegistry()
    register_into(reg, "ext_backend", backend_registry=b_reg)
    assert b_reg.has("ext_backend")

    m_reg = ModelRegistry()
    register_into(reg, "ext_backend", model_registry=m_reg)
    assert "ext_backend" in m_reg.available

    p_reg = PackRegistry()
    register_into(reg, "ext_pack", pack_registry=p_reg)
    assert "ext_pack" in p_reg.available()

    assert_plugin_conforms(reg.get_manifest("ext_backend"), _DummyBackend())
    assert_backend_plugin(_DummyBackend())
    assert_input_source_plugin(_DummyInput())
    assert_tracker_plugin(_DummyTracker())
    assert_classifier_plugin(_DummyClassifier(), "x")
    assert_gesture_pack_plugin(GesturePack("ext_pack", []))
    assert not run_plugin_conformance(
        PluginManifest(name="bad_pack", version="1.0.0", extension_point="gesture_pack"),
        object(),
    ).passed


def test_cli_plugins_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    cli_main(["plugins", "list"])
    assert "No plugins registered." in capsys.readouterr().out
    cli_main(["plugins", "check"])
    assert "No plugins to check." in capsys.readouterr().out
