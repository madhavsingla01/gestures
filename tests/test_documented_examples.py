"""Small executable checks for the documented public API patterns."""

import numpy as np

from gestures.core.events import EventManager, GestureEvent, GestureState
from gestures.core.result import VisionResult
from gestures.input.image import Image
from gestures.input.video import Video
from gestures.pipeline.pipeline import VisionPipeline
from gestures.preprocessing import ImageEnhancer
from gestures.registry import model_registry
from gestures.vision import Vision


def _register_fake_hand(monkeypatch):
    instances = []

    class FakeHandModel:
        def __init__(self, *, config, **_kwargs):
            self.config = config
            self.events = EventManager()
            instances.append(self)

        def process(self, _image):
            return VisionResult()

    original_create = model_registry.create

    def create(name, /, *args, **kwargs):
        if name == "hand":
            model = FakeHandModel(*args, **kwargs)
            return model
        return original_create(name, *args, **kwargs)

    monkeypatch.setattr(model_registry, "create", create)
    return instances


def test_vision_facade_event_and_file_input_examples(monkeypatch):
    instances = _register_fake_hand(monkeypatch)
    called = []
    vision = Vision.hand().on(
        "THUMBS_UP",
        GestureState.STARTED,
        lambda event: called.append(event.gesture_name),
    )

    instances[0].events.emit(
        GestureEvent(track_id=1, gesture_name="THUMBS_UP", state=GestureState.STARTED)
    )

    assert called == ["THUMBS_UP"]
    assert isinstance(vision.image("still.jpg").source, Image)
    assert isinstance(vision.video("recording.mp4").source, Video)


def test_custom_pipeline_preprocessor_example():
    class ImageModel:
        def process(self, image):
            return VisionResult(confidence=[float(image[0, 0, 0])])

    pipeline = VisionPipeline(
        models={"hand": ImageModel()},
        preprocessors=[ImageEnhancer(denoise=False, lighting=False)],
    )

    results = pipeline.process(np.full((2, 2, 3), 42, dtype=np.uint8))

    assert results["hand"].confidence == [42.0]
