import numpy as np
import pytest

from gestures import Frame, Model, ModelCapabilities, VisionConfig, VisionResult
from gestures.core.base_model import BaseVisionModel
from gestures.registry import model_registry


class _Backend:
    def __init__(self) -> None:
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


class _RuntimeModel(BaseVisionModel):
    task_name = "test"
    backend_name = "test-backend"
    supports_landmarks = True
    supports_tracking = True
    supports_gestures = True
    supports_temporal = True
    supports_multi_object = True
    supports_annotation = True

    def load_model(self) -> None:
        self.detector = _Backend()
        self.temporal_engine = object()

    def detect(self, image: np.ndarray) -> VisionResult:
        return VisionResult(detected=True, confidence=[float(image[0, 0, 0])])

    def draw(self, image: np.ndarray, _result: VisionResult) -> np.ndarray:
        return image.copy()


def test_model_load_infer_capabilities_and_annotation():
    model_registry.register("runtime-contract-test", _RuntimeModel)
    try:
        image = np.full((2, 2, 3), 7, dtype=np.uint8)
        frame = Frame.from_image(image)

        model = Model.load(
            "runtime-contract-test",
            config=VisionConfig(),
        )
        backend = model.raw
        result = model.infer(frame)

        assert model.task == "test"
        assert model.backend == "test-backend"
        assert model.raw is backend
        assert result.task == "test"
        assert result.confidence == [7.0]
        assert model.capabilities == ModelCapabilities(
            task="test",
            landmarks=True,
            tracking=True,
            gestures=True,
            temporal=True,
            multi_object=True,
            annotation=True,
        )
        np.testing.assert_array_equal(model.annotate(image, result), image)
    finally:
        model_registry.unregister("runtime-contract-test")


def test_model_context_manager_closes_backend_once_and_rejects_inference():
    model = _RuntimeModel(model_path=None, config=VisionConfig())
    backend = model.raw

    with model:
        assert model.raw is backend

    model.close()
    assert backend.close_calls == 1
    with pytest.raises(RuntimeError, match="closed vision model"):
        model.infer(np.zeros((1, 1, 3), dtype=np.uint8))


def test_model_load_fails_loudly_for_unregistered_tasks():
    with pytest.raises(KeyError, match="Unknown model"):
        Model.load("unregistered-runtime-contract-task")
