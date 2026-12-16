# Gestures Plugin SDK

This guide explains how to build, validate, and distribute external extensions for **`gestures`** without modifying the core repository.

## 1. ABCs vs `@runtime_checkable` Protocols

| Use Case | Prefer | Examples |
|---|---|---|
| Shared lifecycle, state, hooks, or template flow | **ABC (`gestures.core`)** | `BaseVisionModel`, `BaseBackend`, `BaseONNXBackend`, `BaseInput`, `BaseGestureClassifier`, `BaseTemporalClassifier`, `BasePreprocessor`, `BasePostprocessor` |
| Structural duck typing across independent packages | **Protocol (`gestures.core.protocols`)** | `BackendProtocol`, `DetectorProtocol`, `TrackerProtocol`, `TemporalTrackerProtocol`, `InputSourceProtocol`, `GesturePackProtocol`, `FusionStrategyProtocol`, `RendererProtocol`, `VectorRendererProtocol`, `EventBusProtocol`, `OrchestratedEventBusProtocol`, `EventSinkProtocol`, `FeatureExtractorProtocol`, `GestureClassifierProtocol`, `TemporalClassifierProtocol`, `EnhancerProtocol`, `Clock` |

All 16 protocols in `gestures.core.protocols` (plus `Clock` in `gestures.core.clock` and `BackendProtocol` in `gestures.core.backend`) are `@runtime_checkable` and re-exported in `gestures.core`.

## 2. Supported Extension Points

`gestures.plugins.SUPPORTED_EXTENSION_POINTS`:
`backend`, `input_source`, `preprocessor`, `postprocessor`, `tracker`, `classifier`, `temporal_classifier`, `feature_extractor`, `enhancer`, `gesture_pack`, `fusion_rule`, `renderer`, `event_sink`.

## 3. Entry-Point Specification

Declare your extension under the `gestures.plugins` entry-point group in `pyproject.toml`:

```toml
[project.entry-points."gestures.plugins"]
my_plugin = "my_plugin:create_plugin"
```

The entry point callable must return `(PluginManifest, factory)` (or an object with `.manifest` and `.factory` / `.create`). `PluginManifest` validates SemVer/PEP 440 versions (including pre-releases: `dev < a/alpha < b/beta < pre/rc < final`) and `min_gestures_version <= max_gestures_version`.

```python
from gestures.plugins import PluginManifest

PLUGIN_MANIFEST = PluginManifest(
    name="my_plugin",
    version="0.1.0",
    extension_point="gesture_pack",
    min_gestures_version="0.1.0",
    license="MIT",
    trusted_in_process=True,
)
```

## 4. Trust Model & Opt-In Discovery

- Importing `gestures` **never** scans entry points or imports third-party plugins automatically.
- Call `discover_entry_point_plugins(registry)` explicitly (or run `gestures plugins list --discover` / `gestures plugins check --discover`).
- Plugins with `trusted_in_process=False` raise `PermissionError` on `register()`, `activate()`, and `register_into()` unless the caller explicitly passes `allow_untrusted=True`.
- In-process plugins execute with full host process permissions; review third-party packages before enabling them.

## 5. Lifecycle & Registry Integration

```python
from gestures.core.backend import BackendRegistry
from gestures.plugins import PluginRegistry, discover_entry_point_plugins, register_into

plugin_reg = PluginRegistry()
discover_entry_point_plugins(plugin_reg)

backend_reg = BackendRegistry()
register_into(plugin_reg, "my_backend", backend_registry=backend_reg)

# Shut down all active instances in reverse activation order
plugin_reg.close_all()
```

Use `plugin_reg.unregister(name)` or `plugin_reg.deactivate(name)` to close and release individual plugins.

## 6. Conformance Testing Harness

Validate external packages offline using `gestures.plugins.testing`:

- `assert_plugin_conforms(manifest, instance)`
- `assert_backend_plugin(backend, sample_image=...)`
- `assert_input_source_plugin(source)`
- `assert_tracker_plugin(tracker)`
- `assert_classifier_plugin(classifier, sample_features)`
- `assert_gesture_pack_plugin(pack)`

## 7. Reference Packages

- [`examples/minimal_plugin/`](../examples/minimal_plugin/) — minimal standalone `gesture_pack` plugin.
- [`examples/gestures_onnx/`](../examples/gestures_onnx/) — standalone `BaseONNXBackend` reference plugin with optional `onnxruntime>=1.16` extra and injectable `session_factory` for offline testing (live `onnxruntime` execution is unverified in offline environments without `onnxruntime`).

## 8. Publishing Checklist

1. Declare `[project.entry-points."gestures.plugins"]` and pin `dependencies = ["gestures>=0.1.0"]`.
2. Keep heavy ML SDKs inside `[project.optional-dependencies]` and import them lazily inside `_load_backend()`.
3. Include a valid `PluginManifest` with license, version bounds, and `trusted_in_process`.
4. Pass `gestures.plugins.testing` contract assertions in CI using fakes/synthetic frames.
5. Document clearly whether live hardware or optional SDK execution has been verified.
