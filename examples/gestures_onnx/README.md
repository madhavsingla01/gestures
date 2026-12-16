# `gestures-onnx` (Reference Backend Plugin)

Standalone reference plugin subclassing `gestures.core.backend.BaseONNXBackend`.

> **Verification note:** Offline tests use an injected `session_factory` fake session. Live `onnxruntime` inference execution is **not** runtime-verified in environments where `onnxruntime` is not installed.

## Install
```bash
pip install -e ".[onnx]"
```

## Offline Usage
```python
import numpy as np
from gestures_onnx import ONNXReferenceBackend

class FakeSession:
    def get_inputs(self):
        return [type("Inp", (), {"name": "images"})()]
    def run(self, _outputs, feed):
        return [np.array([[0.92]], dtype=np.float32)]

with ONNXReferenceBackend(
    model_path="model.onnx",
    session_factory=lambda path, providers, opts: FakeSession(),
) as backend:
    result = backend.detect(np.zeros((16, 16, 3), dtype=np.uint8))
    print(result.detected, result.confidence)
```
