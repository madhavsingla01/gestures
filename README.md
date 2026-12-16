# Gestures

A modular Python computer-vision library for **hand gesture recognition**, **facial expression detection**, and **body-pose action tracking**, built on MediaPipe and OpenCV with clean Python data types and composable gesture packs.

## Repository Structure

```text
gesture/
├── gestures/                      # Core library package
│   ├── __init__.py                # Public API exports
│   ├── cli.py                     # CLI entry point (`gestures`)
│   ├── camera_diagnostics.py      # Camera discovery & diagnostics helpers
│   ├── registry.py                # Default vision task model registry
│   ├── vision.py                  # High-level `Vision` facade
│   ├── core/                      # Backends, base models, config, enums, events, frames, geometry, protocols, tracking
│   │   ├── backend.py
│   │   ├── base_model.py
│   │   ├── capabilities.py
│   │   ├── config.py
│   │   ├── custom_model.py
│   │   ├── enums.py
│   │   ├── events.py
│   │   ├── exceptions.py
│   │   ├── frame.py
│   │   ├── frame_buffer.py
│   │   ├── geometry.py
│   │   ├── logger.py
│   │   ├── model_registry.py
│   │   ├── processors.py
│   │   ├── protocols.py
│   │   ├── result.py
│   │   ├── tracker.py
│   │   └── types.py
│   ├── drawing/                   # OpenCV landmark, skeleton, and UI overlay drawers
│   │   ├── colors.py
│   │   ├── common.py
│   │   ├── face_drawer.py
│   │   ├── hand_drawer.py
│   │   ├── overlay_drawer.py
│   │   ├── pose_drawer.py
│   │   └── style.py
│   ├── face/                      # Face mesh detection, landmarks, head pose & expressions
│   │   ├── face_detector.py
│   │   ├── face_gestures.py
│   │   ├── face_landmarks.py
│   │   ├── face_model.py
│   │   └── face_utils.py
│   ├── gesture/                   # Hand feature extraction & gesture classifiers
│   │   ├── classifier.py
│   │   └── feature_extractor.py
│   ├── gestures-roadmap/          # 25-phase development roadmap & live status tracker
│   │   ├── README.md
│   │   ├── phase-index.json
│   │   └── phases/                # PHASE-01.md .. PHASE-25.md
│   ├── hand/                      # Hand detection, landmarks, geometry, gesture model & utilities
│   │   ├── hand_detector.py
│   │   ├── hand_geometry.py
│   │   ├── hand_gesture.py
│   │   ├── hand_landmarks.py
│   │   ├── hand_model.py
│   │   └── hand_utils.py
│   ├── input/                     # Input sources, streams, capture, sync, recording & policies
│   │   ├── async_capture.py
│   │   ├── base.py
│   │   ├── batch.py
│   │   ├── camera.py
│   │   ├── image.py
│   │   ├── multi.py
│   │   ├── policies.py
│   │   ├── recording.py
│   │   ├── screen.py
│   │   ├── stream.py
│   │   ├── synthetic.py
│   │   └── video.py
│   ├── models/                    # Backends, MediaPipe detectors, loader & bundled `.task` assets
│   │   ├── __init__.py
│   │   ├── backends.py
│   │   ├── loader.py
│   │   └── mediapipe_detector.py
│   ├── packs/                     # Composable gesture definition packs
│   │   ├── base.py
│   │   ├── face/
│   │   │   └── expressions.py     # Built-in facial expression pack
│   │   ├── hand/
│   │   │   ├── _helpers.py
│   │   │   ├── numbers.py         # Number sign pack
│   │   │   ├── static.py          # Static hand gestures
│   │   │   ├── two_hand.py        # Two-hand interaction gestures
│   │   │   ├── alphabets/
│   │   │   │   └── asl.py         # ASL fingerspelling alphabet pack
│   │   │   └── mudras/
│   │   │       └── basic.py       # Basic mudra pack
│   │   └── pose/
│   │       └── actions.py         # Built-in body pose action pack
│   ├── pipeline/                  # Multi-model frame processing pipeline
│   │   └── pipeline.py
│   ├── pose/                      # Pose detection, landmarks, posture & action classification
│   │   ├── pose_detector.py
│   │   ├── pose_gestures.py
│   │   ├── pose_landmarks.py
│   │   ├── pose_model.py
│   │   └── pose_utils.py
│   ├── preprocessing/             # Opt-in lighting (CLAHE/gamma) & noise reduction
│   │   ├── _utils.py
│   │   ├── enhancer.py
│   │   ├── lighting.py
│   │   └── noise.py
│   └── temporal/                  # Temporal sequence buffers, rules & gesture engine
│       ├── buffer.py
│       ├── classifier.py
│       ├── engine.py
│       └── rules.py
├── tests/                         # Library unit, architecture, contract & E2E tests
│   ├── e2e/                       # Tiered E2E & adversarial tests
│   ├── test_architecture.py
│   ├── test_cli_packaging.py
│   ├── test_documented_examples.py
│   ├── test_face_model.py
│   ├── test_hand_model_state.py
│   ├── test_input_advanced.py
│   ├── test_input_lifecycle.py
│   ├── test_inputs.py
│   ├── test_packs.py
│   ├── test_pose_model.py
│   ├── test_preprocessing.py
│   ├── test_temporal.py
│   ├── test_tracking_edges.py
│   ├── test_universal_backends.py
│   └── test_vision_runtime_contract.py
├── .gitignore
├── features.md                    # Public API & feature reference
├── graph.md                       # Package architecture & data flow diagram
├── pyproject.toml                 # Package metadata, dependencies & CLI entry point
├── requirements.txt               # Core runtime dependencies
└── run_tests.bat                  # Single-command Windows test & smoke-check runner
```

## Features

- **Unified `Vision` Facade & `VisionPipeline`**: High-level `Vision.hand()`, `Vision.face()`, `Vision.pose()`, and `Vision.custom()` entry points, plus `VisionPipeline` for composing multiple models together.
- **Universal Backend Architecture**: `MediaPipeBackend` for default hand/face/pose landmarking alongside `CustomBackend` and `CustomModel` for user-defined callables, predictors, and loaders via `BackendRegistry` (with abstract `TODO` placeholders in `gestures/core/backend.py` for ONNX, PyTorch, TFLite, OpenVINO, and Remote backends).
- **14-Feature Input & Streaming Layer**: `Camera` (reconnection + hot-swap + resolution/FPS config), `MultiCamera` & `TimestampSynchronizer`, `Video`, `Image`, `NetworkStream` / `RTSPStream` / `HTTPStream` / `IPCamera`, `ScreenCapture`, `ImageDirectory`, `BatchVideoProcessor`, `AsyncFrameCapture`, `BoundedFrameQueue` / `DropPolicy`, `FrameRecorder` / `FrameReplay`, and `SyntheticInput`.
- **Hand, Face & Pose Models**: Wrapped MediaPipe detectors with normalized `VisionResult`, `Landmark`, `BBox`, `HandLandmarks`, `FaceLandmarks`, and `PoseLandmarks` types.
- **Composable Gesture Packs**: Built-in `static`, `numbers`, `asl`, `mudras`, `two_hand`, `face`, and `pose` packs that combine cleanly with `+`.
- **Lifecycle Events & Tracking**: Centroid-based `Tracker` and `EventManager` (`STARTED`, `ACTIVE`, `CHANGED`, `ENDED`) callbacks.
- **Temporal & Feature APIs**: `FeatureExtractor`, `TemporalBuffer`, `TemporalGestureEngine`, and rule/ML/sequence classifier adapters.
- **Opt-in Preprocessing & Drawing**: CLAHE, gamma/contrast correction, bilateral/Gaussian/median denoising (`ImageEnhancer`), plus OpenCV `DrawingStyle` and `OverlayManager`.
- **Stage 1–5 Modular Subsystems**:
  - `gestures.core`: universal backends (`MediaPipeBackend`, `CustomBackend`), `geometry`/`filters`, versioned `VisionResult` serialization & immutable snapshots, `AdvancedTracker` (Kalman + Hungarian + `PersonAssociator`), `GestureOrchestrator` + `BoundedEventBus`, `observability`, and `devices`.
  - `gestures.packs` & `gestures.temporal`: `PackManifest`, lazy `PackRegistry`, `dynamic`/`interaction` packs, time-windowed `TemporalBuffer`, `DTWTemporalClassifier`, `GestureSegmenter`, and `RepetitionCounter`.
  - `gestures.fusion`, `gestures.datasets`, `gestures.training`, `gestures.calibration`: multimodal fusion, consent-aware datasets, pure-NumPy trainers/MLP + int8 quantization + inference-isolated `ExportedClassifierBundle`, and calibration profiles with OOD rejection.
  - `gestures.pipeline`, `gestures.drawing`, `gestures.vision_ext`, `gestures.integrations`, `gestures.evaluation`, `gestures.plugins`: profiled/parallel `ExecutionEngine`, tracking/lifecycle/HUD/SVG overlays, holistic/gaze-ratio/motion/ergonomics/triangulation modules, loopback `LocalRESTService` & safe `ActionBridge`, evaluation suites, and plugin conformance kit.
- **CLI Tooling**: `gestures` CLI for asset/pack inspection, camera diagnostics, demos, and synthetic-frame inference benchmarks.

## Installation

Requires **Python 3.10+**. From the repository root:

```powershell
python -m pip install -e .
```

For development and running tests:

```powershell
python -m pip install -e ".[dev]"
```

> **Note on model assets:** `.task` binary files are excluded from git via `.gitignore`. Place `hand_landmarker.task`, `face_landmarker.task`, and `pose_landmarker.task` in `gestures/models/` or supply a local path via `Model.load("hand", model_path="...")`.

## Quick Start

### Hand, Face & Pose via `Vision`

```python
from gestures import GestureState, Vision
from gestures.packs import static

vision = (
    Vision.hand(packs=static.pack)
    .on("THUMBS_UP", GestureState.STARTED, lambda event: print("Thumbs up!"))
)

vision.camera(width=640, height=480).run()
```

Face and pose workflows follow the same pattern:

```python
from gestures import GestureState, Vision

face = Vision.face(expressions=True).on(
    "SMILE", GestureState.STARTED, lambda event: print("Smile detected")
)
face.camera().run()

pose = Vision.pose(actions=True).on(
    "SQUAT", GestureState.STARTED, lambda event: print("Squat detected")
)
pose.camera().run()
```

For still images or recorded video files:

```python
vision = Vision.hand()
vision.image("still.jpg").run()
vision.video("recording.mp4").run()
```

### Composing Gesture Packs

```python
from gestures.packs import asl, mudras, numbers, static

hand_gestures = static.pack + numbers.pack + asl.pack + mudras.pack
```

### Multi-Model Pipeline & Opt-In Preprocessing

```python
from gestures import (
    Camera,
    FaceModel,
    HandModel,
    ImageEnhancer,
    VisionConfig,
    VisionPipeline,
)

hand = HandModel(config=VisionConfig(landmark=True, gesture=True))
face = FaceModel(config=VisionConfig(landmark=True, gesture=True))

pipeline = VisionPipeline(
    models={"hand": hand, "face": face},
    preprocessors=[ImageEnhancer(denoise=False, lighting=True)],
)

Camera().run(process_fn=pipeline.process_frame)
```

### Backend-Neutral `Model` Contract

```python
from gestures import Frame, Model, VisionConfig

frame = Frame.from_image(image)
with Model.load("hand", config=VisionConfig(gesture=True)) as model:
    result = model.infer(frame)
    annotated = model.annotate(frame.image, result)
```

## Command-Line Interface

```text
gestures info
gestures test-cam
gestures demo --model hand --pack static
gestures demo --model face
gestures demo --model pose
gestures benchmark --frames 60
gestures plugins list --discover
gestures plugins check --discover
```

## Tests

Run the test suite and smoke checks from the repository root:

```powershell
python -m pytest
python audit/smoke_checks.py
```

Or on Windows using the combined runner script:

```powershell
run_tests.bat
```

## Documentation

- [features.md](features.md) — Public API and component guide
- [graph.md](graph.md) — Architecture and frame-processing flow
- [repo_structure.md](repo_structure.md) — Repository layout index
- [docs/plugin_sdk.md](docs/plugin_sdk.md) — External plugin SDK, ABC vs Protocol guide, entry points & conformance harness
- [docs/guides.md](docs/guides.md) — Installation matrix, custom backend/classifier guides, troubleshooting & accessibility
- [docs/adr/0001-layered-architecture-and-universal-backends.md](docs/adr/0001-layered-architecture-and-universal-backends.md) — Architecture decision record
- [SECURITY.md](SECURITY.md) — Threat model, privacy defaults & trust boundaries
- [CONTRIBUTING.md](CONTRIBUTING.md) — Contributor guidelines & architectural rules
- [CHANGELOG.md](CHANGELOG.md) — Versioning, deprecation policy & release notes
