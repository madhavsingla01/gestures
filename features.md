# Core Features & Classes

The `gestures` library is a highly modular, backend-agnostic Computer Vision framework built on top of MediaPipe and OpenCV. It abstracts away complex math and rigid C++ architectures into clean, Pythonic components.

Here is a quick reference guide to the core classes and their 1-line functionalities:

## 🎥 Pipeline & Execution
*   **`Camera`**: Auto-detects active webcams, produces `Frame` objects, and manages the OpenCV video capture loop.
*   **`VisionPipeline`**: Orchestrates multiple ML models sequentially over a single frame. Maintains a `FrameBuffer` automatically.
*   **`VisionConfig`**: Controls model detection thresholds, max objects, and toggles visual annotations.
*   **`VisionResult`**: Standardized, backend-agnostic container holding all detected data (landmarks, bounding boxes, handedness, features, track_ids).
*   **`Tracker`**: Assigns consistent IDs to objects across frames using Euclidean distance tracking when `VisionConfig(tracking=True)` is set, enabling stable multi-hand gestures.
*   **`Frame`**: A standardized frame object with metadata (timestamp, frame_id, fps, source) — regardless of Camera, Video, or Image input.
*   **`FrameBuffer`**: A sliding window of recent `Frame` objects for temporal gesture recognition (`.last(30)` gives 30 recent frames).

## 🧠 AI Models
*   **`HandModel`**: Core ML wrapper that extracts 3D hand data, calculates bounding boxes, and manages gesture state triggers.
*   **`FaceModel`**: Core ML wrapper for 3D facial landmark mesh (468/478 points), ARKit blendshapes, head pose estimation, and expression classification (`SMILE`, `SURPRISE`, `SAD`, `BLINK`, `WINK`, `NEUTRAL`).
*   **`BaseVisionModel`**: Abstract base class allowing you to plug in Face, Pose, or entirely custom ML models.

## 👋 Gesture System & Classification
*   **`GesturePack`**: A combinable collection of gestures (e.g., `numbers`, `static`, `asl`, `mudras`).
*   **`GestureDefinition`**: Represents a specific physical hand pose and fires an `on_detect` callback exactly once when triggered.
*   **`ClassificationResult`**: A standardized container output by any classifier, containing the predicted label and confidence score.
*   **`BaseGestureClassifier`**: An abstract interface that converts a `Features` snapshot into a `ClassificationResult`.
    *   **`RuleBasedClassifier`**: Evaluates `Features` using a dictionary of hardcoded python heuristics.
    *   **`MLGestureClassifier`**: Wraps traditional ML models (SVM, Random Forest) to evaluate static spatial `Features`.
    *   **`SequenceGestureClassifier`**: Wraps sequence models (LSTM, Transformers) to evaluate temporal `Features` over time.

## 📐 Data Types, Math & Features
*   **`HandLandmarks`**: A smart list that provides 21 beautifully named properties (e.g., `.index_tip`, `.thumb_mcp`) for a single hand.
*   **`FaceLandmarks`**: A smart list of 468/478 3D facial mesh points with named properties (`.nose_tip`, `.chin`, `.mouth_left`, `.left_eye_top`) and metric ratios (`.mouth_aspect_ratio()`, `.eye_aspect_ratio()`).
*   **`Landmark`**: A 3D spatial coordinate with a built-in `.distance_to()` method for effortless Pythagorean math.
*   **`BBox`**: A clean data structure representing normalized 2D bounding boxes.
*   **`Features`**: A comprehensive dataclass snapshot of spatial (distances, angles) and temporal (velocities) features.
*   **`FeatureExtractor`**: Transforms raw landmarks into the `Features` snapshot. Maintains a rolling history buffer to automatically compute dynamic velocities for temporal gestures.
*   **`TemporalGestureEngine`**: Maintains an independent feature sequence for every tracked object, so rules or sequence models can recognize swipes, waves, and other dynamic gestures safely.
*   **`RuleBasedTemporalClassifier`**: Runs ordered rules over a feature sequence; built-in `wave`, `swipe_left`, and `swipe_right` rules are available for quick experiments.

## 🎨 Object-Oriented UI System
*   **`OverlayManager`**: A rendering engine that iterates over injected UI components and draws them cleanly onto the video frame.
*   **`UIComponent`**: An extensible base class for creating custom OpenCV graphics and dashboard widgets.
*   **`TextComponent`**: Renders a static string with customizable fonts, colors, and scales.
*   **`DynamicTextComponent`**: Renders live-updating text every frame via a Python lambda callback.
*   **`DrawingStyle`**: Configures all visual properties (landmark color, connection colors, bbox style, annotation style) via a single dataclass.
*   *(Note: Colors can be passed directly as strings like `"red"` or `"cyan"`).*

## 🔌 Inputs & Utilities
*   **`Vision`**: A concise facade for the common path: configure a model, subscribe to events, and run a camera in a few lines while retaining direct access to the underlying pipeline.
*   **`ModelRegistry`**: Registers model factories, allowing custom models to be constructed by name without sharing loaded instances.
*   **`ModelLoader`**: Resolves bundled and local assets; remote models are opt-in and checksum-verified.
*   **`BasePreprocessor` / `BasePostprocessor`**: Composable hooks around model inference that keep backend-specific data at the edge of the library.
*   **`BaseInput`** (and `Video`, `Image`): Modular interfaces allowing the pipeline to process video files and static images, not just live cameras.
*   **`logger`**: A centralized, customizable logger (`enable_file_logging()`) that aggressively silences noisy C++ backend warnings.

## 💡 Lighting & Noise Reduction (Preprocessing)
*   **`ImageEnhancer`** (or **`LightingAndNoiseReducer`**): Unified preprocessor combining noise reduction followed by lighting correction for challenging webcam environments.
*   **`CLAHEEnhancer`** / **`apply_clahe`**: Contrast Limited Adaptive Histogram Equalization applied to the LAB luminance channel, boosting hand details in dark or backlit settings without color shift.
*   **`GammaCorrector`** / **`auto_gamma`** / **`adjust_gamma`**: Fast LUT gamma correction; auto-adapts gamma to bring average scene luminance toward target exposure.
*   **`NoiseReducer`** / **`reduce_noise_bilateral`**: Edge-preserving bilateral filtering that cleans up high-ISO sensor grain while preserving finger boundaries. Also supports Gaussian and median filtering.
*   **`auto_contrast`**: Dynamic range linear contrast stretching with percentile clipping.
*   **`VisionConfig(lighting_correction=True, noise_reduction=True)`**: Zero-code integration that automatically injects image enhancement into vision models.
