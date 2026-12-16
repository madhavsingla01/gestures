# Changelog

All notable changes to `gestures` are recorded here.

## Versioning & Deprecation Policy

`gestures` follows Semantic Versioning (`MAJOR.MINOR.PATCH`). While pre-`1.0` (`0.x`), minor versions may introduce documented API changes; deprecated public APIs emit clear warnings and remain available for at least one minor release window whenever feasible before removal.

## Unreleased (`0.1.0` workspace)

### Added
- **Universal Backend System:** `BackendProtocol`, `BaseBackend`, `BackendCapabilities`, `BackendRegistry`, `MediaPipeBackend`, `CustomBackend`, and `CustomModel` (with explicit `TODO` abstract base classes for ONNX Runtime, PyTorch, TensorFlow Lite, OpenVINO, and Remote backends).
- **14-Feature Input & Streaming Subsystem:** `MultiCamera`, hot-swapping, `TimestampSynchronizer` / `SyncedFrameBundle`, `NetworkStream` / `RTSPStream` / `HTTPStream` / `IPCamera` (credential redaction & reconnect), `ScreenCapture` (lazy Pillow), `ImageDirectory`, `BatchVideoProcessor`, `AsyncFrameCapture`, `DropPolicy` / `BoundedFrameQueue`, `StreamConfig` / `ReconnectPolicy` / `FrameRateLimiter`, `FrameRecorder` / `FrameReplay`, and `SyntheticInput`.
- **Stage 1 Core Foundation:** Expanded 2D/3D vector algebra, signed angles, coordinate/rigid/quaternion transforms, `SkeletonTopology` (`HAND_TOPOLOGY`, `POSE_TOPOLOGY`), IoU/ROI, interpolation, derivatives, `ExponentialFilter`, `OneEuroFilter`, `PerTrackLandmarkFilter`, versioned `VisionResult` metadata/JSON/CSV serialization, and `FrozenVisionResult` immutable snapshots.
- **Stage 2 Recognition Engine:** `AdvancedTracker` (`KalmanMotion3D`, Hungarian assignment, time-based expiry, `PersonAssociator`, continuity metrics), `PackManifest`, lazy `PackRegistry`, `dynamic` & side-effect-free `interaction` packs, `TemporalBuffer.window`, `TrajectoryStats`, `DTWTemporalClassifier`, `GestureSegmenter`, `RepetitionCounter`, `MultimodalFusionEngine`, and `GestureOrchestrator` + `BoundedEventBus`.
- **Stage 3 AI & Asset Workflows:** Consent-aware `GestureDataset` (validation, subject-independent split, JSONL/CSV/NPZ export), pure-NumPy `train_classifier` (`centroid`, `knn`, `linear`) with inference-isolated `ExportedClassifierBundle`, `train_landmark_mlp` + int8 quantization + `TemporalConv1DSequenceClassifier` + `ModelCard`, `ModelAssetManager` (SHA-256 verification, cache confinement, pinning, rollback), and `CalibrationProfile` / `FewShotPrototypeAdapter`.
- **Stage 4–5 Performance, Safety, Integrations & Ecosystem:** `ExecutionEngine` (`StageProfiler` p50/p95/p99, opt-in parallel execution, `FramePool`, ROI slicing, adaptive skip), `DeviceInfo`/`select_device` (`COMPATIBILITY_MATRIX`), `DiagnosticsRenderer` + headless SVG & 3D wireframe projection, `gestures.vision_ext` (holistic, gaze proxy, motion, ergonomics, SVD DLT triangulation), `gestures.integrations` (loopback `LocalRESTService`, versioned envelopes, safe `ActionBridge`), `gestures.evaluation`, `gestures.plugins`, `gestures.core.observability`, `SECURITY.md`, `CONTRIBUTING.md`, `docs/guides.md`, and `docs/adr/0001-layered-architecture-and-universal-backends.md`.
- **Stabilization & Collaborative Framework (Phases 1–5):**
  - Hardened temporal (`dtw`, `segmentation`, `trajectory`, `buffer`), fusion, dataset splitting, trainer (`eval_samples=[]`), deep MLP (removed val/test label leakage & persisted weights), calibration, `LocalRESTService`/`ActionBridge`, `MediaPipeLandmarkerDetector`, `ExecutionEngine`, `core/logger.disable_file_logging()`, and `linear_sum_assignment_min_cost`.
  - Standardized architecture DAG rules across all 20 subpackages, removed `input -> camera_diagnostics` edge, extracted shared `drawing/common.invoke_renderer` & `core/math_utils.softmax`, reused `sequence_positions`, exported `ClassificationResult` from `temporal.classifier`, and cleared all `mypy` errors (`0` issues).
  - Added `gestures.core.clock` (`Clock`, `MonotonicClock`, `WallClock`, `default_clock`), 7 `@runtime_checkable` Protocols in `gestures.core.protocols`, `BaseVisionModel.infer_without_draw()`/`is_closed`, lazy `.task` path resolution in `gestures.models`, and `enable_console_logging()`.
  - Upgraded `gestures.plugins` with SemVer/PEP 440 pre-release ordering, `PluginManifest.from_dict()`, 13 extension points, `RLock`/lifecycle cleanup/`trusted_in_process` gate, opt-in `entry_points(group="gestures.plugins")` discovery (`discovery.py`), `register_into()`, reusable contract harness (`testing.py`), and `gestures plugins list|check` CLI subcommands.
  - Added `docs/plugin_sdk.md`, `examples/minimal_plugin/`, and `examples/gestures_onnx/` (offline-verified via injected `session_factory`; live `onnxruntime` execution unverified offline).

### Changed
- Enforced explicit `__all__` exports, zero circular imports, and strict layer DAG boundaries across all modules under `gestures/`.
- Updated `pyproject.toml` with isolated optional dependency extras (`screen`, `viz`, `onnx`, `pytorch`, `tflite`, `openvino`, `dev`).
