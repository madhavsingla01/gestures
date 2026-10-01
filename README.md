# Gestures 🖐️

**Gestures** is an extensible, backend-agnostic computer vision library for gesture recognition. It currently ships a complete hand-recognition model and the infrastructure for additional vision models.

Built on top of MediaPipe but fully decoupled from its data structures, `gestures` provides a clean, Pythonic, and highly modular interface for building interactive vision applications.

## Key Features

*   **Zero Setup:** Models are bundled directly inside the package. Just import and run.
*   **Modular Gesture Packs:** A powerful gesture pack system allows you to mix and match gesture libraries. Easily combine ASL alphabets, everyday static gestures, and classical Indian mudras using Python's `+` operator.
*   **Backend-Agnostic Results:** Under the hood, MediaPipe landmarks and bounding boxes are instantly normalized into standard Python `dataclass` objects. Your application code never touches framework internals.
*   **Custom Visualization:** All drawing is handled natively via `cv2`, giving beautiful, customizable, and dependency-free visual outputs.
*   **Multi-Model Pipeline:** Chain built-in and custom models over a single frame. Hand is bundled; Face and Pose work with a user-supplied MediaPipe `.task` asset.

## Installation

You can install the package in development mode using `pip`:

```bash
git clone https://github.com/yourusername/gestures.git
cd gestures
pip install -e .
```

Dependencies (`opencv-python`, `mediapipe`, `numpy`) will be installed automatically.

## Quickstart

The high-level API is the fastest way to get an event-driven application on a
camera feed:

```python
from gestures import GestureState, Vision
from gestures.packs import numbers, static

vision = (
    Vision.hand(packs=static.pack + numbers.pack, tracking=True)
    .on("THUMBS_UP", GestureState.STARTED, lambda event: print("Nice!"))
)

vision.camera(width=640, height=480).run()
```

The lower-level API remains available when you need custom models or precise
pipeline composition:

```python
from gestures import Camera, HandModel, VisionConfig, VisionPipeline
from gestures.packs import static

hand_model = HandModel(
    config=VisionConfig(landmark=True, gesture=True, annotations=True, tracking=True),
    gesture_pack=static.pack,
)
Camera().run(process_fn=VisionPipeline({"hand": hand_model}).process_frame)
```

For the legacy enum API:

```python
from gestures import HandGesture, HandModel, VisionConfig

hand_model = HandModel(
    config=VisionConfig(gesture=True),
    enabled_gestures=[HandGesture.THUMBS_UP, HandGesture.PEACE_SIGN],
)
```

### Temporal gestures

Temporal classifiers receive a separate feature sequence for each tracked
hand. The built-in rules make a useful starting point for swipes and waves:

```python
from gestures import GestureDefinition, GesturePack, RuleBasedTemporalClassifier, Vision, swipe_left, swipe_right, wave

dynamic_pack = GesturePack("dynamic", [
    GestureDefinition("WAVE", lambda _landmarks, _fingers: False),
    GestureDefinition("SWIPE_LEFT", lambda _landmarks, _fingers: False),
    GestureDefinition("SWIPE_RIGHT", lambda _landmarks, _fingers: False),
])
dynamic_rules = RuleBasedTemporalClassifier({
    "WAVE": wave,
    "SWIPE_LEFT": swipe_left,
    "SWIPE_RIGHT": swipe_right,
}, min_frames=7)

Vision.hand(packs=dynamic_pack, temporal_classifier=dynamic_rules).camera().run()
```

### Model registry and assets

Custom models can be registered as factories. Every `create` call gets a fresh
instance, which avoids sharing detector resources. The registry includes
`hand`, `face`, and `pose`; the latter two require `model_path` until task
assets are bundled:

```python
from gestures import model_registry

model_registry.register("my_model", MyCustomModel)
model = model_registry.create("my_model", config=my_config)
```

`get_model_loader()` resolves bundled assets and can resolve a user-provided
local path. Remote downloads are explicit and require a caller-supplied cache
directory plus SHA-256 checksum.

```python
from gestures import get_model_loader

hand_task = get_model_loader().resolve("hand")
```

## Structure Overview

See [repo_structure.md](repo_structure.md) for a detailed breakdown of the codebase architecture.

### The Gesture Pack System

The new gesture pack system found in `gestures/packs/` allows you to define custom logic for gestures based on landmark geometry and finger states. 

Available packs out of the box:
*   `from gestures.packs import static`: Common gestures like Thumbs Up, Peace, OK, Pinch.
*   `from gestures.packs import numbers`: Finger counting 0-9.
*   `from gestures.packs import asl`: American Sign Language fingerspelling.
*   `from gestures.packs import mudras`: Classical Indian Bharatanatyam mudras.

The canonical module paths are `gestures.packs.hand.static`,
`gestures.packs.hand.numbers`, `gestures.packs.hand.alphabets.asl`, and
`gestures.packs.hand.mudras.basic`.

## License

MIT License
