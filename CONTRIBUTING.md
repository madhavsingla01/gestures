# Contributing to Gestures

Thank you for contributing to `gestures`.

## Setup

Requires **Python 3.10+**.

```powershell
python -m pip install -e ".[dev]"
```

Run the full test suite and non-camera smoke checks before submitting changes:

```powershell
run_tests.bat
# or cross-platform:
python -m pytest
python audit/smoke_checks.py
```

## Architecture & Code Rules

1. **Preserve backward compatibility:** Existing public imports in `gestures/__init__.py` and submodule signatures must continue working unless an approved deprecation path is documented.
2. **Respect layer boundaries:** Verified by `tests/test_architecture.py`:
   - Every `.py` module under `gestures/` must define a top-level `__all__` containing only public names.
   - Zero circular imports (including under `TYPE_CHECKING`) and no dynamic `__import__`/`import_module` calls.
   - `gestures.core.*` must not import domain models, `drawing`, `pipeline`, `vision`, `input`, `packs`, or `cli`.
   - `gestures.pipeline.*` must not import `cv2` or `mediapipe`.
   - Pure classifiers/temporal/packs must not import `mediapipe`, `cv2`, `drawing`, `input`, `pipeline`, or `vision`.
3. **Keep core dependencies lightweight:** Put optional runtimes (`onnxruntime`, `torch`, `openvino`, `ai-edge-litert`, `pillow`, `matplotlib`) under `[project.optional-dependencies]` in `pyproject.toml`.
4. **Hardware-free tests:** Prefer synthetic frames, fakes, mocks, and temporary directories (`tmp_path`). Do not require a physical webcam or personal recordings in CI.
5. **Privacy & safety defaults:** Never upload frames automatically, log secrets/raw image arrays, or execute OS keyboard/mouse actions inside core recognition modules.
6. **Evidence-based claims:** Update docs and tests in the same change as API updates; do not mark optional/untested runtimes as verified.

## Reporting Bugs & Security Issues

- For general bugs, include Python version, OS, minimal reproducible synthetic snippet, and full traceback.
- For security/privacy issues, follow [SECURITY.md](SECURITY.md).
