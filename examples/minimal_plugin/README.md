# `gestures-minimal-plugin`

Standalone example package demonstrating how to extend `gestures` without modifying the core repository.

## Layout
- `pyproject.toml`: Declares the `[project.entry-points."gestures.plugins"]` hook (`minimal_hello = "minimal_plugin:create_plugin"`).
- `minimal_plugin/__init__.py`: Returns `(PluginManifest, build_pack)` using only public `gestures` APIs.
- `tests/test_plugin.py`: Validates the plugin via `gestures.plugins.testing`.

## Local Usage
```bash
pip install -e .
```
Then opt in explicitly from Python:
```python
from gestures.plugins import PluginRegistry, discover_entry_point_plugins

registry = PluginRegistry()
discover_entry_point_plugins(registry)
pack = registry.activate("minimal_hello")
```
Or inspect via CLI:
```bash
gestures plugins list --discover
gestures plugins check --discover
```
