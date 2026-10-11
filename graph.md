# Gestures Library Connection Graph & Architecture

> **System Check:** All files, classes, and connections have been verified. There are **0 broken connections** or missing exports. The library is fully wired and stable.

This document maps out how every component in the `gestures` library connects, from the moment a pixel is captured by the camera to the moment a gesture is classified and drawn on the screen.

---

## 1. High-Level Data Flow

The library operates as a unidirectional data pipeline. Data flows from the camera, through the models, into the feature extractors, and finally to the classifiers and UI.

```mermaid
flowchart TD
    %% Inputs
    subgraph Input Layer
        C[Camera] -->|raw numpy| Wrap[Frame Wrapper]
        V[Video] -->|raw numpy| Wrap
        I[Image] -->|raw numpy| Wrap
        Wrap -->|yields| F[Frame]
    end

    %% Pipeline & Preprocessing
    subgraph Core Pipeline & Preprocessing
        F --> P[VisionPipeline]
        P -.->|stores in| FB[FrameBuffer]
        P --> Prep[Preprocessing Layer]
        Prep -->|NoiseReducer: bilateral/gaussian| Denoise[Denoised Image]
        Denoise -->|LightingEnhancer: CLAHE/auto-gamma| Enhanced[Enhanced Image]
        Enhanced -->|passes prepared image| M[HandModel]
    end

    %% Model Execution
    subgraph HandModel Processing
        M -->|detect| Detector[MediaPipeHandDetector]
        Detector -->|raw data| Wrap2[HandLandmarks, BBox]
        
        Wrap2 -->|centroids, when tracking enabled| Track[Tracker]
        Track -->|assigns| TID[Track ID]
        
        Wrap2 -->|coords| FE[FeatureExtractor]
        FE -.->|reads history| FE
        FE -->|computes| Feats[Features: angles, dists, velocity]
        
        Feats -->|evaluates| Class[GestureClassifier / GesturePack]
        Class -->|outputs| Label[Gesture Label]
    end

    %% Output
    subgraph UI & Output
        Label --> VR[VisionResult]
        TID --> VR
        Wrap2 --> VR
        Feats --> VR
        
        VR --> Draw[Drawing Engine]
        Draw -->|applies| DS[DrawingStyle]
        Draw --> Out[Final Image]
        
        VR -->|returned to| User[User process_fn]
        User --> OM[OverlayManager]
        OM --> Out
    end
```

---

## 2. Core Subsystems & Class Relationships

### 🎬 A. Input & Timing (`gestures.input`, `gestures.core.frame`)
Everything begins with an input source that yields `Frame` objects.

*   **`BaseInput`** (Abstract): The contract for all sources (`start`, `stop`, `run`).
    *   **`Camera`**, **`Video`**, **`Image`**: Concrete implementations. They read raw OpenCV arrays and wrap them into `Frame` objects.
*   **`Frame`**: A unified container holding the image array, `timestamp`, `frame_id`, and `fps`. This is critical because `FeatureExtractor` needs real timestamps to calculate velocity.

### ⚙️ B. Pipeline & Orchestration (`gestures.pipeline`)
The pipeline manages the flow of `Frame` objects through multiple AI models.

*   **`VisionPipeline`**: Takes a `Frame` (or raw numpy array for backwards compatibility).
    *   **Maintains `FrameBuffer`**: It automatically pushes every incoming frame into a sliding window buffer (`pipeline.buffer`).
    *   **Routes to Models**: It calls `.process()` or `.process_frame()` on every model registered to it (e.g., `HandModel`).
*   **`FrameBuffer`**: A deque holding the last $N$ `Frame` objects. Used for sequence classification (e.g., swiping, waving).

### 🧠 C. Models & Capabilities (`gestures.core.base_model`, `gestures.hand`, `gestures.face`)
Models are the brains that extract raw data from pixels.

*   **`BaseVisionModel`**: An abstract class defining the standard interface (`process`, `process_frame`, `draw`).
    *   It uses **Mixins** (`LandmarkCapability`, `BBoxCapability`, `GestureCapability`, `DrawingCapability`) so models only implement what they need.
*   **`Tracker`**: When `VisionConfig(tracking=True)` is set, computes Euclidean distance between object centroids across frames to assign a consistent `track_id`.
*   **`HandModel`**: Inherits from `BaseVisionModel`.
    *   **Uses `MediaPipeHandDetector`**: Wraps MediaPipe HandLandmarker.
    *   **Uses `Tracker`**: Maintains `track_ids` for detected hands.
    *   **Output**: Wraps raw data into `HandLandmarks` objects.
*   **`FaceModel`**: Inherits from `BaseVisionModel`.
    *   **Uses `MediaPipeFaceDetector`**: Wraps MediaPipe FaceLandmarker with bundled `face_landmarker.task`.
    *   **Uses `Tracker`**: Maintains persistent `track_ids` for detected faces.
    *   **Output**: Wraps 468/478 points into `FaceLandmarks`, extracts 52 ARKit blendshapes into `result.blendshapes`, and classifies expressions (`SMILE`, `SURPRISE`, `SAD`, `BLINK`, `WINK`, `NEUTRAL`).
    *   **Events**: Dispatches `GestureState` lifecycle events via its `events` manager (`STARTED`, `ACTIVE`, `CHANGED`, `ENDED`).

### 📐 D. The Gesture Engine (`gestures.gesture`, `gestures.packs`)
This is where raw coordinates become human-understandable actions.

```mermaid
classDiagram
    HandModel --> FeatureExtractor : 1-to-1 per tracked hand
    HandModel --> BaseGestureClassifier : uses
    HandModel --> GesturePack : uses (fallback)
    FeatureExtractor ..> Features : creates
    BaseGestureClassifier ..> ClassificationResult : returns
    BaseGestureClassifier ..> Features : evaluates

    class FeatureExtractor {
        +history: deque
        +extract(landmarks) Features
    }
    class Features {
        +distances: dict
        +angles: dict
        +velocities: dict
    }
    class BaseGestureClassifier {
        <<abstract>>
        +classify(features) ClassificationResult
    }
    class RuleBasedClassifier {
        +rules: dict
    }
    class GesturePack {
        +name: str
        +gestures: list[GestureDefinition]
    }
```

1.  **`FeatureExtractor`**: Takes `HandLandmarks` and the current timestamp. Computes spatial data (angles, distances) and looks at its internal history buffer to compute temporal data (velocity). Outputs a `Features` dataclass.
2.  **`GestureClassifier`**: 
    *   **`BaseGestureClassifier`**: The interface. Takes `Features` and outputs a `ClassificationResult` (Label + Confidence).
    *   **`RuleBasedClassifier`**: A concrete implementation using custom python lambdas (e.g., `lambda f: f.distances["thumb_to_index"] < 0.05`).
3.  **`GesturePack` / `GestureDefinition`**: The event system. If a gesture label matches a definition in the pack, its `on_detect()` callback is fired. Packs can be added together (`pack1 + pack2`).

### 🎨 E. Drawing & UI (`gestures.drawing`)
Completely decoupled from MediaPipe, using pure OpenCV for rendering.

*   **`DrawingStyle`**: A single dataclass controlling colors, thickness, and radii. Accepts string colors (`"red"`) or BGR tuples.
*   **`draw_hand_results()`**: A standalone function in `hand_drawer.py` that reads the `DrawingStyle` and paints the `VisionResult` onto the frame.
*   **`OverlayManager`**: A dashboard manager that accepts `UIComponent` objects.
    *   **`TextComponent`**: Static text.
    *   **`DynamicTextComponent`**: Text driven by a live lambda function (e.g., showing live FPS or velocities).

### 💡 F. Preprocessing, Lighting & Noise Reduction (`gestures.preprocessing`, `gestures.core.processors`)
Low-light, backlighting, and sensor noise are common points of failure for real-world webcam feeds. The preprocessing subsystem conditions frames before inference:

*   **`ImageEnhancer` / `LightingAndNoiseReducer`**: Master composite preprocessor. Denoises first to avoid noise amplification, then corrects exposure and contrast.
*   **`NoiseReducer`**:
    *   `reduce_noise_bilateral`: Edge-preserving filter; smooths sensor grain without blurring finger edges.
    *   `reduce_noise_gaussian`: Fast high-frequency blur.
    *   `reduce_noise_median`: Removes salt-and-pepper camera noise.
*   **`LightingEnhancer`**:
    *   `apply_clahe`: Operates on the LAB luminance (L) channel, brightening hands and shadows without shifting colors.
    *   `auto_gamma`: Dynamically shifts scene luminance toward mid-gray (128).
    *   `auto_contrast`: Percentile-clipped linear contrast stretching.
*   **Zero-Ceremony Activation**:
    *   Set `VisionConfig(lighting_correction=True, noise_reduction=True)` or `Vision.hand(enhance_image=True)` to automatically activate `ImageEnhancer` within models and pipelines.
    *   Use `frame.enhanced()` directly on any `Frame` object.

---

## 3. The Grand Connection Loop

When you run `test.py` or `main.py`, here is exactly what happens 30 times a second:

1.  `Camera.run()` grabs a frame from the webcam, creates a `Frame` object with `time.time()`, and passes it to your `custom_processor(frame)`.
2.  You pass the `Frame` to `pipeline.process_frame(frame)`.
3.  `VisionPipeline` pushes the `Frame` into `FrameBuffer`.
4.  If preprocessing is configured (via `VisionConfig(lighting_correction=True, noise_reduction=True)` or pipeline options), `ImageEnhancer` denoises and normalizes exposure across the frame before inference.
5.  `HandModel` calls MediaPipe with the conditioned image, getting raw 3D coordinates reliably even in low light.
6.  `HandModel` converts coordinates into `HandLandmarks` and `BBox` objects.
7.  If `VisionConfig(tracking=True)` is set, `HandModel` passes wrist centroids to `Tracker.update()`, which returns persistent `track_ids`.
8.  `HandModel` passes the landmarks to `FeatureExtractor.extract()`.
9.  `FeatureExtractor` computes angles and distances. It compares the current wrist position to the previous frame (stored in its history) to calculate `wrist_speed`, returning a `Features` object.
10. `HandModel` passes the `Features` to the `RuleBasedClassifier`. The classifier runs its lambdas, outputting `"PINCH"` or `"FAST_MOVE"`.
11. `HandModel` checks if `"PINCH"` is in the `GesturePack`. If it is, and it wasn't pinching last frame, it fires `on_detect()`.
12. `HandModel` bundles everything into a `VisionResult` (including `track_ids`) and returns it.
13. `VisionPipeline` calls `HandModel.draw()`, which passes the `VisionResult` and `DrawingStyle` to `draw_hand_results()`.
14. Your code gets the drawn frame back, passes it to `OverlayManager.draw()`, and the final image appears on screen!
