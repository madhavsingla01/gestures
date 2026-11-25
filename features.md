# Core Features and Public Components

This is a guide to the main package APIs. Public imports are re-exported from
`gestures` where noted; implementation-specific helpers may require importing
from their module.

## Inputs and orchestration

- **`Vision`** (`gestures.Vision`): Convenience facade with `hand()`, `face()`,
  and `pose()` constructors. It can bind a configured pipeline to a camera,
  video, or image source.
- **`VisionPipeline`** (`gestures.VisionPipeline`): Runs named models against
  one image or `Frame`, returns results through `process()`, and returns an
  annotated image through `process_frame()`. Optional preprocessors can be
  supplied at construction.
- **`Camera`, `Video`, `Image`**: Input adapters that pass frames to a
  `process_fn`. Camera workflows require an available camera.
- **`Frame` and `FrameBuffer`**: Frame metadata and a bounded history buffer.
  The pipeline maintains a buffer; it does not itself implement gesture
  sequence classification.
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

- **`Model` and `BaseVisionModel`**: `Model.load(task, ...)` creates a
  registered vision task model using an explicit task name. Instances expose
  `task`, `backend`, the raw backend handle, immutable `ModelCapabilities`,
  `infer(Frame)`, annotation, and a close/context-manager lifecycle. Built-in
  hand, face, and pose tasks currently use MediaPipe; ONNX and remote backends
  are not implemented.
- **`ModelRegistry`**: Factory registry used by `Vision` to create model
  instances.
- **`ModelLoader`**: Resolves bundled and local model assets. Remote model
  downloads require an explicit URL, cache directory, and SHA-256 digest.
- **Processor hooks**: Preprocessors and postprocessors can be implemented
  using the interfaces in `gestures.core.processors`.

For installation and runnable examples, see [README.md](README.md). For the
data flow between these components, see [graph.md](graph.md).
