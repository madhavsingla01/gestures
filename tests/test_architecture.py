"""Tests for model construction, processor hooks, and model asset resolution."""

from pathlib import Path
from tempfile import TemporaryDirectory

from gestures.core.base_model import BaseVisionModel
from gestures.core.config import VisionConfig
from gestures.core.model_registry import ModelRegistry
from gestures.core.result import VisionResult
from gestures.models.loader import ModelAsset, ModelLoader
from gestures.registry import model_registry
from gestures.vision import Vision


class _TestModel(BaseVisionModel):
    def load_model(self):
        self.loaded = True

    def detect(self, value):
        return VisionResult(detected=True, confidence=[float(value)])


def test_processor_hooks_run_around_inference():
    model = _TestModel(
        model_path=None,
        config=VisionConfig(),
        preprocessors=[lambda value: value + 2],
        postprocessors=[lambda result: VisionResult(detected=result.detected, confidence=[result.confidence[0] * 3])],
    )

    result = model.process(4)

    assert result.confidence == [18.0]


def test_model_registry_creates_fresh_instances_and_validates_names():
    registry = ModelRegistry()
    registry.register("example", lambda value: {"value": value})

    assert registry.available == ("example",)
    assert registry.create("EXAMPLE", 1) == {"value": 1}
    assert registry.create("example", 2) == {"value": 2}


def test_model_loader_resolves_bundled_and_local_paths():
    with TemporaryDirectory() as temporary_directory:
        asset_dir = Path(temporary_directory)
        bundled = asset_dir / "demo.task"
        bundled.write_bytes(b"demo-model")
        loader = ModelLoader(asset_dir, assets=(ModelAsset("demo", "demo.task"),))

        assert loader.resolve("demo") == bundled.resolve()
        assert loader.resolve("ignored", model_path=bundled) == bundled.resolve()


def test_vision_facade_preserves_explicit_tracking_config():
    original_factory = model_registry.get_factory("hand")

    def fake_hand_model(*, config, **_kwargs):
        return type("FakeHandModel", (), {"config": config})()

    model_registry.register("hand", fake_hand_model, overwrite=True)
    try:
        vision = Vision.hand(config=VisionConfig(tracking=False))
        assert vision.model().config.tracking is False
    finally:
        model_registry.register("hand", original_factory, overwrite=True)
