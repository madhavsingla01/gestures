# Improvement Report

**Reviewed:** 2026-10-29
**Scope:** Repository files outside the top-level `apps/` directory. The
application implementations were intentionally not reviewed. This is a
documentation and engineering-priorities report, not a security audit.

## Current state

The checked-in package currently provides:

- Hand, face, and pose detection backed by bundled MediaPipe task assets.
- A high-level `Vision` facade, a multi-model `VisionPipeline`, and camera,
  video, and image inputs.
- Package-level result, landmark, tracking, event, and drawing APIs.
- Composable hand, face, and pose packs, including hand two-hand
  definitions.
- Optional preprocessing, feature extraction, gesture classifiers, and
  temporal gesture utilities.
- A CLI with asset/pack diagnostics, camera testing, model demos, and a
  synthetic-frame benchmark.

### Baseline validation

- Before implementation: `python -m pytest -q` reported **64 passed**.
- Before implementation: `python audit/smoke_checks.py` reported **14
  passed, 0 failed**.
- Baseline CLI `info` reported all three model assets present in the source
  checkout.

## Execution plan and progress

1. **Fix and verify package installation — complete.** The CLI camera utility
   now lives in `gestures`, and Hatchling is configured to include ignored
   `.task` files. A rebuilt wheel installed outside the checkout, resolved
   all model assets, ran the generated `gestures info` console command, and
   invoked camera diagnostics with hardware scanning mocked. The initial
   wheel test failed and exposed the missing model assets, which were then
   fixed.
2. **Add hardware-independent input lifecycle coverage — complete.** Mocked
   tests cover failed starts, callback failures, end-of-video, requested
   camera dimensions, auto-detection candidate cleanup, and resource release.
   Capture cleanup was corrected for failed starts and stopped capture
   handles.
3. **Cover tracking and temporal boundaries — complete.** Tests cover
   temporary detection loss and expiry, nearest-centroid matching during
   crossings, per-track histories, timestamp-based velocities, empty
   sequences, threshold boundaries, and zero/negative buffer requests.
   `FrameBuffer.last(0)` and `TemporalBuffer.last(0)` now return empty
   collections; negative counts raise `ValueError`.
4. **Validate CLI boundaries and benchmark context — complete.** Camera
   dimensions and benchmark frame counts must be positive integers. CLI
   benchmarks report the five-frame warm-up, selected model options, and
   disabled preprocessing.
5. **Automate supported-platform checks — configured, awaiting hosted run.**
   Added Windows/Linux CI for Python 3.10/3.12 covering tests, smoke checks,
   wheel build, and installed-wheel verification.
6. **Document release and model provenance — blocked on authoritative data.**
   A `LICENSE` file and model source/revision/terms were not found in the
   reviewed files. Do not invent license or provenance details; obtain
   approved source information before publication.
7. **Align API examples with tests — substantially complete.** Updated the
   docs to match current APIs and added executable checks for facade event
   subscriptions, image/video runners, and custom preprocessing. Live
   camera/GUI execution cannot be validated in the hardware-independent
   suite.

### Validation after implementation

- Final `python -m pytest -q`: **88 passed**.
- Input lifecycle and input tests: **11 passed**.
- Tracking, temporal, and buffer tests: **12 passed**.
- CLI argument, camera scan, and asset tests: **9 passed**.
- Final `python audit/smoke_checks.py`: **14 passed, 0 failed**.
- Wheel rebuilt and installed outside the repository. The installed package
  found all three bundled models, the generated `gestures info` command
  passed, and camera diagnostics correctly reported no cameras when scanning
  was mocked.
- The hosted Windows/Linux CI matrix has not yet run. No physical camera or
  camera-to-display performance benchmark was validated.

### Local benchmark observations

Three consecutive `gestures benchmark --frames 60` runs were recorded on
2026-10-29:

| Run | Model | Throughput | Latency |
|---:|---|---:|---:|
| 1 | HandModel | 39.5 FPS | 25.3 ms/frame |
| 1 | FaceModel | 258.5 FPS | 3.9 ms/frame |
| 1 | PoseModel | 50.8 FPS | 19.7 ms/frame |
| 2 | HandModel | 52.1 FPS | 19.2 ms/frame |
| 2 | FaceModel | 251.6 FPS | 4.0 ms/frame |
| 2 | PoseModel | 45.9 FPS | 21.8 ms/frame |
| 3 | HandModel | 57.8 FPS | 17.3 ms/frame |
| 3 | FaceModel | 238.5 FPS | 4.2 ms/frame |
| 3 | PoseModel | 50.7 FPS | 19.7 ms/frame |

Across those runs, observed FPS ranges were 39.5–57.8 for HandModel,
238.5–258.5 for FaceModel, and 45.9–50.8 for PoseModel. The spread is
significant enough that these should be treated as preliminary observations,
not promised performance or a validated stable baseline.

Run context: Windows 11 x64, Python 3.12.10, Intel Core i5-1135G7 CPU,
OpenCV 5.0.0, MediaPipe 1.1.1, and NumPy 2.5.4. The CLI used a uniform
640x480 synthetic image, five warm-up frames per model, landmarks and gesture
processing enabled, and preprocessing disabled. These measurements do not
represent real-camera input, camera-to-display latency, or other hardware.
A prior pilot run produced different results and is not included in the
three-run table.

## Remaining work, in execution order

The local implementation milestones above are complete unless explicitly
marked blocked or pending. Continue in this order; do not treat configured
automation as a successful hosted run.

### 1. Confirm the CI matrix

- **Status:** Pending hosted execution
- **Priority:** High

Run the configured workflow on Windows and Linux with Python 3.10 and 3.12.
This checkout has no Git remote configured and only Python 3.12.10 is
confirmed locally; the Python launcher is unavailable. Therefore the hosted
workflow cannot be triggered from this environment. Configure/use the
project's GitHub remote and record the actual matrix results here. No
cross-platform support is claimed from the local suite or wheel smoke test.

**Done when:** all four matrix jobs pass the test suite, smoke checks, wheel
build, and installed-wheel verification.

### 2. Close the release-license and model-provenance gap

- **Status:** Blocked pending authoritative information
- **Priority:** Release blocker

The repository declares MIT but has no verified `LICENSE` file. No
authoritative source, revision, or third-party terms for the bundled models
were available in the reviewed files. Do not copy or infer license text or
asset terms. Obtain approved license material and model provenance, then add
the corresponding files and attribution.

**Done when:** the library license and each bundled model's source, revision,
and applicable terms are documented from authoritative sources.

### 3. Keep hardware checks separate from normal CI

- **Status:** Optional follow-up
- **Priority:** Medium

The mocked tests cover capture cleanup, frame dimensions, and camera
auto-detection behavior. Test actual camera discovery, capture, display, and
shutdown on supported hardware when available; keep these checks opt-in so
ordinary CI does not depend on a physical camera or GUI backend.

**Done when:** supported hardware/platform combinations and the manual test
procedure are recorded with observed results.

### 4. Establish repeatable performance baselines

- **Status:** Initial local observation recorded; repeatable baseline pending
- **Priority:** Medium

The CLI benchmark measures model inference on synthetic frames. Three runs
are recorded above and show notable variability. Repeat the measurement on
controlled hardware and define representative test images or video, runtime
versions, warm-up, model configuration, and preprocessing settings before
comparing results. Report camera-to-display latency separately from
synthetic inference FPS.

**Done when:** benchmark results can be reproduced and compared without
mixing different workloads or hardware.

### 5. Expand regression coverage as features evolve

- **Status:** Ongoing
- **Priority:** Ongoing

The current tests cover key boundary cases for tracking, temporal rules,
input lifecycle, CLI arguments, and documented API usage. Add randomized
association cases or more example checks when changing those components.
Centroid tracking remains inherently ambiguous when objects cross or overlap;
consider a different tracker only with a documented requirement and measured
tests.

## Current handoff

The next action is to configure/use a GitHub remote and run the hosted CI
matrix; this environment cannot do so without the remote. The user deferred
providing authoritative library-license and model-provenance information, so
release publication remains blocked. Repeated synthetic benchmarks provide
only preliminary local observations; physical-camera behavior and
end-to-end performance remain unverified. The top-level `apps/`
implementation remains outside this report's review scope.
