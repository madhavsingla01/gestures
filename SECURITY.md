# Security, Privacy, and Trust Model

## Supported Versions

Security fixes target the latest minor release on the `0.x` line (`0.1.0`). Because `gestures` is pre-`1.0`, review [CHANGELOG.md](CHANGELOG.md) when upgrading.

## Privacy Defaults

- **Local-first processing:** All capture, landmark detection, tracking, and classification run locally. No images, video, landmarks, or telemetry are uploaded automatically.
- **No biometric identification:** Tracking IDs are temporary spatial identifiers only; the library does not perform face recognition or create hidden identity profiles.
- **Opt-in remote downloads:** `ModelLoader` and `ModelAssetManager` never fetch remote files during import or normal local inference. Remote downloads require an explicit URL, cache directory, and 64-character SHA-256 digest.
- **Data minimization:** Call `strip_raw_frame_data(result)` when downstream consumers only need landmarks/gestures. Datasets default to `store_raw_video=False` and strip raw frame references unless explicitly opted in.

## Threat Model & Boundaries

| Boundary | Protection | Residual Trust / Operator Responsibility |
|---|---|---|
| Network streams (`RTSPStream`, `HTTPStream`, `IPCamera`) | URL credentials redacted from logs and `StreamError` messages; reconnect policies enforce timeouts/backoff. | Streams carry video over user-configured networks; prefer authenticated TLS/VPN endpoints. |
| Model files & managed cache (`ModelLoader`, `ModelAssetManager`) | SHA-256 verification before loading; cache paths confined strictly inside `cache_dir` via `ensure_within_directory`. | Model formats capable of executing arbitrary code (e.g., unsafe pickle files) must only be loaded from trusted sources. |
| In-process Python plugins & custom backends | Explicit registration via `PluginRegistry` / `BackendRegistry`; no automatic third-party imports on core startup. | **In-process Python plugins execute with full host process permissions** and are NOT sandboxed. Install only reviewed code. |
| Local REST integration (`gestures.integrations.LocalRESTService`) | Opt-in only; binds to `127.0.0.1` by default, validates payloads, supports bearer-token auth and per-client rate limiting. | Exposing listeners beyond loopback requires TLS, authentication, and network firewalling. |
| Action bridges (`ActionBridge`) | Recognition emits events only; external command mapping requires explicit opt-in and supports an emergency stop latch. | Review action mappings carefully before binding to keyboard, mouse, or physical devices. |

## Reporting a Vulnerability

Do not open public issues with sensitive exploit details, raw personal camera data, or credentials. Report vulnerabilities privately to the repository maintainer with steps to reproduce, affected version, and minimal synthetic fixtures.

## Dependency Hygiene

- Keep optional ML runtimes (`onnxruntime`, `torch`, `openvino`, `ai-edge-litert`) isolated under optional extras in `pyproject.toml`.
- Review and update dependencies periodically and verify changes against `run_tests.bat` and `audit/wheel_smoke.py`.
