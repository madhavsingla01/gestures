# Architecture and Data Flow

This overview describes the implemented package flow. It does not claim that
every optional component runs in every configuration.

## Frame processing

```mermaid
flowchart TD
    Source[Camera, Video, Image, or caller] --> Frame[Frame or NumPy image]
    Frame --> Vision[Vision facade or VisionPipeline]
    Vision --> Buffer[FrameBuffer]
    Vision --> Optional[Optional configured preprocessors]
    Optional --> Models[One or more vision models]
    Models --> Detect[MediaPipe detection]
    Detect --> Results[VisionResult and package landmark types]
    Results --> Gesture[Optional gesture and event processing]
    Results --> Draw[Model drawing methods]
    Draw --> Output[Annotated image]
    Vision --> Raw[Structured results from process]
    Gesture --> Raw
```

`Vision` configures one model for a common workflow. `VisionPipeline` can
compose multiple initialized models and accepts either a `Frame` or a raw
NumPy image. The pipeline stores processed frames in its bounded buffer.
Preprocessing is optional and must be enabled or supplied; it is not an
implicit stage in every model run.

## Main relationships

### Input, frame, and pipeline

- `Camera`, `Video`, and `Image` are input adapters. They provide frames to a
  supplied processing callback.
- `Frame` wraps an image with frame metadata. The pipeline also accepts raw
  image arrays for convenience.
- `VisionPipeline.process()` returns a mapping of model names to results.
  `process_frame()` processes the frame and draws each model's annotations.
- A pipeline-level preprocessor can transform an image before inference.
  Model-level configuration can also enable enhancement behavior.

### Models, detection, and gesture processing

- `HandModel`, `FaceModel`, and `PoseModel` wrap their corresponding MediaPipe
  detectors and package output as landmark and result objects.
- Models may calculate gesture or action labels, tracking information, and
  lifecycle events according to their configuration.
- The hand feature extractor calculates spatial measurements and maintains
  landmark history for velocity features. The temporal package exposes
  sequence buffers, classifiers, an engine, and built-in rules.
- `GesturePack` and `GestureDefinition` provide composable gesture
  definitions. The exact processing path depends on which model options,
  packs, and classifiers are configured.

### Results, drawing, and overlays

Models return `VisionResult` data. Their drawing methods render model
annotations using package drawing styles. An `OverlayManager` can then add
application-defined components to an image returned by the pipeline.
Drawing is separate from the structured result returned by `process()`.

### Assets and extension points

The package includes hand, face, and pose task assets. `ModelLoader` can
resolve bundled or local assets; remote assets are an explicit opt-in requiring
a SHA-256 digest and cache directory. `ModelRegistry` creates model instances
for the `Vision` facade. Custom processing hooks are available through
`gestures.core.processors`.

For the API inventory, see [features.md](features.md). Runnable library
examples and checks are in [README.md](README.md).
