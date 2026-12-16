# Gestures Developer Guides

## 1. Installation Matrix

| Extra | Command | Purpose |
|---|---|---|
| Core | `pip install -e .` | MediaPipe + OpenCV + NumPy core runtime |
| Screen capture | `pip install -e ".[screen]"` | Optional Pillow support for `ScreenCapture` |
| Visualization extras | `pip install -e ".[viz]"` | Optional Matplotlib helpers |
| ONNX Runtime | `pip install -e ".[onnx]"` | Optional `onnxruntime` runtime (adapter validation pending) |
| PyTorch | `pip install -e ".[pytorch]"` | Optional `torch` runtime (adapter validation pending) |
| LiteRT / TFLite | `pip install -e ".[tflite]"` | Optional `ai-edge-litert` runtime (adapter validation pending) |
| OpenVINO | `pip install -e ".[openvino]"` | Optional Intel OpenVINO runtime (adapter validation pending) |
| Dev & test | `pip install -e ".[dev]"` | `pytest` and `mypy` |

> **Python & OS:** Tested on Python 3.12 (Windows 11). CI configuration targets Windows and Linux across Python 3.10 and 3.12.

## 2. Custom Backend Guide

Implement a custom model using `CustomModel` or subclass `BaseBackend`:

```python
from gestures import CustomModel, Frame, VisionResult

def my_predict(image):
    return VisionResult(detected=True, confidence=[0.95], task="custom")

with CustomModel(task="custom", infer_fn=my_predict) as model:
    result = model.infer(Frame.from_image(image))
    print(result.to_json())
```

Register reusable backends with `backend_registry.register("my_backend", MyBackendClass)` and verify conformance using `gestures.plugins.run_plugin_conformance` or `gestures.plugins.testing`. See [docs/plugin_sdk.md](plugin_sdk.md) for the full external plugin SDK, entry-point specification, and reference packages (`examples/minimal_plugin/`, `examples/gestures_onnx/`).

## 3. Custom Classifier & Training Guide

1. Collect labeled landmark samples into `GestureDataset` with `DatasetManifest(consent_recorded=True, store_raw_video=False)`.
2. Call `dataset.review()` to check for duplicates, empty sequences, corrupt coordinates, and imbalance.
3. Train and export via `gestures.training.train_classifier` or `gestures.training.train_landmark_mlp`.
4. Load in inference-only environments with `gestures.gesture.classifier.load_classifier_bundle("model.json", expected_schema="landmarks_v1")` — `gestures.training` is never imported.

## 4. Plugin Trust & Safety Guide

- In-process Python plugins (`PluginRegistry`, `BackendRegistry`, `ModelRegistry`) execute with **full host process permissions**.
- Core imports never eagerly load third-party plugins.
- External action bindings via `gestures.integrations.ActionBridge` default to `dry_run=True` and provide an `emergency_stop()` latch.

## 5. Troubleshooting

- **Missing `.task` model file:** Place `hand_landmarker.task`, `face_landmarker.task`, and `pose_landmarker.task` in `gestures/models/` or pass `model_path=...`. Check with `gestures info`.
- **Camera fails to open:** Run `gestures test-cam` to probe indices; use `SyntheticInput` or `FrameReplay` when developing without a webcam.
- **Optional backend error (`UnsupportedBackendError`):** Verify the optional runtime extra is installed or fall back to `"mediapipe"` / `"custom"`.
- **Accessibility:** When presenting visual demos or overlays, pair rendered visuals with structured `VisionResult` JSON/text summaries or `OrchestratedEvent` logs so screen readers and non-visual clients receive equivalent state information.
- **Migration notes:** See [CHANGELOG.md](../CHANGELOG.md) for pre-`1.0` versioning and deprecation windows.
