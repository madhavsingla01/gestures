# ADR 0001 — Layered Architecture and Universal Backend Contracts

- **Status:** Accepted
- **Date:** 2026-12-12

## Context

`gestures` grew organically across MediaPipe landmark detectors, gesture packs, OpenCV drawers, input capture adapters, and reference applications. Extending the library with custom backends, multi-camera/network inputs, temporal recognition, training, and integrations risked circular imports, tight coupling to MediaPipe/OpenCV internals, and duplicated geometry/lifecycle code.

## Decision

1. **Strict layered DAG enforced by AST tests (`tests/test_architecture.py`):**
   - `gestures.core` holds backend-neutral types, geometry, filters, serialization, tracking, orchestration, observability, device selection, and backend protocols/ABCs. It cannot import domain models, rendering, inputs, pipelines, or CLI modules.
   - Detectors (`*_detector.py`, `mediapipe_detector.py`), classifiers/temporal/packs, rendering (`gestures.drawing`), and orchestration (`gestures.pipeline`) remain isolated by responsibility.
   - Every module declares a top-level `__all__` and avoids dynamic imports (`import_module`/`__import__`).
2. **Universal backend contract (`gestures/core/backend.py`, `gestures/core/custom_model.py`):**
   - `MediaPipeBackend` wraps bundled MediaPipe Tasks behind `BaseBackend` / `BackendProtocol`.
   - `CustomBackend` and `CustomModel` enable third-party callables, predictors, and loaders without altering library internals.
   - Unimplemented optional runtimes (`ONNX`, `PyTorch`, `TFLite`, `OpenVINO`, `Remote`) are declared explicitly as non-available abstract/placeholder contracts rather than pulling mandatory ML frameworks into the core install.
3. **Inference isolation & lightweight optional modules:**
   - Exported custom model bundles load through `gestures.gesture.classifier.ExportedClassifierBundle` without importing `gestures.training`.
   - External integrations (`gestures.integrations`) use stdlib HTTP/JSON envelopes bound strictly to `127.0.0.1` by default.

## Consequences

- **Positive:** Safe incremental extension across 25 roadmap phases, deterministic hardware-free testing, zero circular imports, and clear public API boundaries.
- **Trade-offs:** Small amount of adapter boilerplate (`__all__`, protocol conformance) and explicit separation between core `VisionResult` and backend-native objects.
