# Repository Structure

This document outlines the directory and file structure of the `gestures` library, a universal computer vision gesture recognition system based on MediaPipe.

```text
C:.
|   main.py                 # Example usage and entry point
|   pyproject.toml          # Build configuration (hatchling) and dependencies
|   requirements.txt        # Legacy dependency list
|   test_cameras.py         # Utility script to test active webcam IDs
|
+---gestures                # Main package directory
|   |   __init__.py         # Top-level API exports
|   |
|   +---core                # Core abstractions and data models
|   |       base_model.py   # Base classes for vision models
|   |       capabilities.py # Capability mixins (Landmarks, BBox, Gesture)
|   |       config.py       # Configuration dataclasses
|   |       detector.py     # Base detector logic
|   |       enums.py        # Enums for gestures, actions, expressions
|   |       exceptions.py   # Custom exception hierarchy with troubleshooting
|   |       landmark.py     # Landmark logic
|   |       logger.py       # Centralized logging system (Console & File output)
|   |       result.py       # Standardized VisionResult dataclass
|   |       types.py        # Generic types (Landmark, BBox)
|   |       __init__.py
|   |
|   +---drawing             # (Deprecated) Old drawing module
|   |       ...
|   |
|   +---face                # Face detection and expression logic (WIP)
|   |       face_detector.py
|   |       face_gestures.py
|   |       face_landmarks.py
|   |       face_model.py
|   |       face_utils.py
|   |       __init__.py
|   |
|   +---gesture             # (Deprecated) Old gesture logic
|   |       ...
|   |
|   +---hand                # Core hand detection and gesture recognition
|   |       hand_detector.py  # MediaPipe HandLandmarker wrapper
|   |       hand_drawing.py   # Pure cv2 visualization
|   |       hand_gesture.py   # Core gesture classification logic
|   |       hand_landmarks.py # Hand landmark extraction
|   |       hand_model.py     # Main HandModel API class with Trigger logic
|   |       hand_utils.py     # Bounding box utilities
|   |       __init__.py
|   |
|   +---input               # Generic Input Source Handlers
|   |       base.py         # Abstract BaseInput class
|   |       camera.py       # Live webcam handler with Auto-Detection
|   |       image.py        # Static image handler
|   |       video.py        # Video file handler
|   |       __init__.py
|   |
|   +---models              # Bundled machine learning models
|   |       hand_landmarker.task  # Bundled MediaPipe hand task file
|   |       __init__.py           # Model resolver (get_model_path)
|   |
|   +---packs               # Modular gesture pack system
|   |   |   base.py         # GestureDefinition and GesturePack classes
|   |   |   numbers.py      # Number gestures (0-9)
|   |   |   static.py       # Basic everyday gestures (Thumbs up, Open hand, etc.)
|   |   |   _helpers.py     # Shared geometry helpers
|   |   |
|   |   +---alphabets       # Sign language alphabets
|   |   |       asl.py      # ASL alphabet
|   |   |
|   |   \---mudras          # Classical Indian dance mudras
|   |           basic.py    # Basic Asamyukta Hasta mudras
|   |
|   +---pipeline            # Multi-model execution pipeline
|   |       pipeline.py
|   |       __init__.py
|   |
|   \---pose                # Pose detection and action logic (WIP)
|           pose_detector.py
|           ...
```

## Key Architectural Highlights

*   **Modular Input Subsystem:** Video, Image, and Camera ingestion are separated into a cleanly abstracted `input/` folder implementing a standard `BaseInput` protocol, removing tight coupling.
*   **Action Triggers (Event-Driven):** The `GestureDefinition` class supports `on_detect` callbacks, and the `HandModel` automatically tracks state transitions across frames to fire your Python functions exactly once when a gesture occurs.
*   **Normalized Data Flow:** The system abstracts away MediaPipe specific data structures early on. All downstream processing, including gesture logic and drawing, operates on standard library-owned Python `dataclass` types.
*   **Centralized Logging:** `core/logger.py` handles all logging without cluttering `stdout` via raw `print()` statements. Environment variables in `__init__.py` automatically suppress noisy C++ internal warnings from TensorFlow and MediaPipe.
*   **Gesture Pack System:** In `gestures/packs/`, gestures are organized into combinable "packs" (e.g., ASL, mudras, static gestures), allowing users to easily load and compose specific domains of gestures they want to detect.
