# Core Features and Public Components

This is a guide to the main package APIs. Public imports are re-exported from
`gestures` where noted; implementation-specific helpers may require importing
from their module.

## Inputs and orchestration

- **`Vision`** (`gestures.Vision`): Convenience facade with `hand()`, `face()`, `pose()`, and `custom()` constructors, plus `source()` / `multi_camera()` / `async_capture()` helpers that bind a configured pipeline to any `BaseInput` source.
- **`VisionPipeline`** (`gestures.VisionPipeline`): Runs named models against one image or `Frame`, returns results through `process()`, and returns an annotated image through `process_frame()`. Optional preprocessors can be supplied at construction.
- **Input & Streaming Adapters** (`gestures.input`): Built on `BaseInput`, covering `Camera` (reconnection + configurable resolution/FPS), `Video`, `Image`, `MultiCamera` (hot-swapping & `TimestampSynchronizer` / `SyncedFrameBundle`), `NetworkStream` / `RTSPStream` / `HTTPStream` / `IPCamera`, `ScreenCapture` (lazy Pillow), `ImageDirectory`, `BatchVideoProcessor`, `AsyncFrameCapture`, `FrameRecorder` / `FrameReplay`, `SyntheticInput`, `BoundedFrameQueue` (`DropPolicy`), `StreamConfig`, `ReconnectPolicy`, and `FrameRateLimiter`.
- **`Frame` and `FrameBuffer`**: Frame metadata and a bounded history buffer. The pipeline maintains a buffer; it does not itself implement gesture sequence classification.
- **`VisionConfig`**: Model options such as landmark output, annotations,
  tracking, detection confidence, and optional preprocessing.

## Detection and results

- **`HandModel`**: Hand landmark detection and optional gesture recognition.
  `HandLandmarks` provides named access to hand keypoints.
- **`FaceModel`**: Face mesh detection and optional expression recognition.
  `FaceLandmarks` provides named landmarks and geometric measurements.
- **`PoseModel`**: Body pose detection and optional posture/action recognition.
  `PoseLandmarks` provides named keypoints and joint-angle helpers.
- **`VisionResult`**: Result container used by the models. Its contents depend
  on the model and enabled options; the `task` field identifies the producing
  model task.
- **`Landmark` and `BBox`**: Backend-neutral coordinate and bounding-box data
  types.
- **`Tracker`**: Centroid-based object association for detections across
  frames. As with other simple trackers, identity can be ambiguous when
  objects overlap or cross; it is not a motion-prediction or appearance-based
  identity tracker.

## Gesture recognition

- **`GesturePack` and `GestureDefinition`**: Collections of named gesture
  definitions; packs can be combined with `+`.
- **`FeatureExtractor` and `Features`**: Extract spatial and temporal
  measurements from hand landmarks. A timestamp can be supplied for
  deterministic velocity calculations.
- **`BaseGestureClassifier`**: Classifier interface with rule-based, model
  adapter, and sequence-classifier implementations. The ML and sequence
  adapters expect caller-provided models; pretrained classifier weights are
  not bundled as part of these APIs.
- **`TemporalGestureEngine`**: Temporal gesture processing APIs, including
  built-in swipe and wave rules. See the `gestures.temporal` package for the
  current interfaces.
- **Gesture lifecycle events**: `GestureState`, `GestureEvent`, and
  `EventManager` provide event hooks for model-supported gesture transitions.

Built-in packs are available as `static`, `numbers`, `asl`, `mudras`, `face`,
and `pose` from `gestures.packs`. Two-hand hand-gesture definitions are
provided by `gestures.packs.hand.two_hand`.

## Drawing and preprocessing

- **`DrawingStyle`**: Visual style options for model annotation.
- **`OverlayManager` and UI components**: OpenCV-based utilities for drawing
  static or dynamic overlays.
- **Preprocessing utilities**: CLAHE, gamma and contrast adjustment, and
  bilateral, Gaussian, or median noise reduction are available in
  `gestures.preprocessing` and re-exported from `gestures`.
- **`ImageEnhancer`**: Combines optional lighting and noise-processing steps.
  Preprocessing is opt-in through configuration, pipeline options, or
  explicitly supplied processors.

## Extending the library

- **`Model` and `BaseVisionModel`**: `Model.load(task, ...)` creates a registered vision task model using an explicit task name and optional `backend=` (`"mediapipe"` or `"custom"`). Instances expose `task`, `backend`, the raw backend handle, immutable `ModelCapabilities`, `infer(Frame)`, annotation, and a close/context-manager lifecycle. Built-in `hand`, `face`, and `pose` tasks use `MediaPipeBackend`; `CustomModel` / `CustomBackend` support user-defined callables, predictors, and loaders. Abstract `TODO` placeholder subclasses exist in `gestures.core.backend` for ONNX Runtime, PyTorch, TFLite, OpenVINO, and Remote backends, and currently raise `UnsupportedBackendError`.
- **`BackendRegistry` and `ModelRegistry`**: Registries (`backend_registry` and `model_registry`) used by `Model.load()` and `Vision` to create backend adapters and vision model instances.
- **`Protocols & Geometry Primitives`**: Structural protocols in `gestures.core.protocols` (e.g., `DetectorProtocol`, `TrackerProtocol`, `RendererProtocol`, `TemporalClassifierProtocol`) and shared 2D/3D landmark math in `gestures.core.geometry` / `gestures.hand.hand_geometry`.
- **`ModelLoader`**: Resolves bundled and local model assets. Remote model downloads require an explicit URL, cache directory, and SHA-256 digest.
- **Processor hooks**: Preprocessors and postprocessors can be implemented using the interfaces in `gestures.core.processors`.
- **Geometry, Tracking & Serialization**: `gestures.core.geometry` (2D/3D vector algebra, signed angles, coordinate/rigid/quaternion transforms, `HAND_TOPOLOGY`/`POSE_TOPOLOGY`, IoU/ROI, derivatives, interpolation), `gestures.core.filters` (`ExponentialFilter`, `OneEuroFilter`, `PerTrackLandmarkFilter`), `gestures.core.serialization` (`CoordinateSpace`, `TrackMetadata`, `RecognitionMetadata`, `FrozenVisionResult`, JSON/CSV round-trip), and `gestures.core.advanced_tracker` (`AdvancedTracker`, `KalmanMotion3D`, Hungarian assignment, `PersonAssociator`).
- **Temporal, Fusion & Orchestration**: `gestures.temporal` (time-windowed `TemporalBuffer`, `TrajectoryStats`, `DTWTemporalClassifier`, `GestureSegmenter`, `RepetitionCounter`), `gestures.packs` (`PackManifest`, lazy `PackRegistry`, `dynamic`, `interaction`, conformance checks), `gestures.fusion` (`MultimodalFusionEngine`), and `gestures.core.orchestrator` (`GestureOrchestrator`, `BoundedEventBus`).
- **Datasets, Training, Assets & Calibration**: `gestures.datasets` (consent-aware `GestureDataset`, quality validation, subject-independent split, JSONL/CSV/NPZ), `gestures.training` (`train_classifier`, `train_landmark_mlp`, int8 quantization, `TemporalConv1DSequenceClassifier`, `ModelCard`), `gestures.gesture.classifier.load_classifier_bundle` (inference-only loader), `gestures.models.assets` (`ModelManifest`, `ModelAssetManager`), and `gestures.calibration` (`CalibrationProfile`, `HandCalibrator`, `PoseCalibrator`, `FewShotPrototypeAdapter`).
- **Execution, Diagnostics, Safety & Ecosystem**: `gestures.pipeline.engine` (`ExecutionEngine`, `StageProfiler` p50/p95/p99, `FramePool`, ROI slicing), `gestures.drawing.diagnostics` (`DiagnosticsRenderer`, headless SVG, 3D wireframe), `gestures.core.devices` (`discover_devices`, `select_device`, `COMPATIBILITY_MATRIX`), `gestures.core.observability` (`PipelineMetrics`, redacted JSON logging, path/size guards, retention, `PermissionGuard`), `gestures.vision_ext` (holistic, gaze ratio, motion, ergonomics, DLT triangulation), `gestures.integrations` (loopback `LocalRESTService`, `VersionedEventEnvelope`, `ActionBridge`), `gestures.evaluation`, and `gestures.plugins`.

For installation and runnable examples, see [README.md](README.md) and [docs/guides.md](docs/guides.md). For the data flow between these components, see [graph.md](graph.md). For security and trust boundaries, see [SECURITY.md](SECURITY.md).
