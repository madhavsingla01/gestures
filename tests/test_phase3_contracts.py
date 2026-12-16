"""Contract tests for Phase 3 — Extension Protocols, Clock, and Lifecycle Rules."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gestures
from gestures.core import (
    AdvancedTracker,
    BaseVisionModel,
    BoundedEventBus,
    Clock,
    EventSinkProtocol,
    FeatureExtractorProtocol,
    FusionStrategyProtocol,
    GesturePackProtocol,
    InputSourceProtocol,
    MonotonicClock,
    OrchestratedEventBusProtocol,
    TemporalTrackerProtocol,
    VectorRendererProtocol,
    VisionConfig,
    VisionResult,
    WallClock,
    capabilities,
    default_clock,
    protocols,
)
from gestures.core.logger import enable_console_logging, logger
from gestures.core.types import Landmark
from gestures.fusion.engine import MultimodalFusionEngine
from gestures.gesture.feature_extractor import FeatureExtractor, Features
from gestures.hand.hand_landmarks import HandLandmarks
from gestures.input.camera import Camera
from gestures.input.image import Image
from gestures.input.video import Video
from gestures.models import FACE_LANDMARKER, HAND_LANDMARKER, POSE_LANDMARKER
import gestures.models as models_pkg
from gestures.packs.base import GesturePack
from gestures.pipeline.pipeline import VisionPipeline
from gestures.temporal.buffer import TemporalBuffer


class _FakeClock:
    def __init__(self, start: float = 10.0) -> None:
        self.t = start

    def now(self) -> float:
        return self.t


def test_clock_protocol_and_injection() -> None:
    assert isinstance(MonotonicClock(), Clock)
    assert isinstance(WallClock(), Clock)
    assert isinstance(default_clock, Clock)
    assert not isinstance(object(), Clock)

    clk = _FakeClock(100.0)
    assert isinstance(clk, Clock)

    buf = TemporalBuffer(max_size=10, window_seconds=5.0, clock=clk)
    f1 = buf.push(Features())
    clk.t = 102.5
    f2 = buf.push(Features())
    assert f1.timestamp == pytest.approx(100.0)
    assert f2.timestamp == pytest.approx(102.5)

    ext = FeatureExtractor(clock=clk)
    lms = HandLandmarks([Landmark(0.0, 0.0, 0.0) for _ in range(21)])
    ext.extract(lms)
    clk.t = 103.5
    lms2 = HandLandmarks([Landmark(0.0, 0.0, 0.0) for _ in range(21)])
    lms2[0] = Landmark(1.0, 0.0, 0.0)
    feats = ext.extract(lms2)
    assert feats.velocities.get("wrist_speed", 0.0) == pytest.approx(1.0)


def test_new_protocols_positive_and_negative_conformance() -> None:
    new_names = (
        "TemporalTrackerProtocol",
        "InputSourceProtocol",
        "GesturePackProtocol",
        "FusionStrategyProtocol",
        "OrchestratedEventBusProtocol",
        "EventSinkProtocol",
        "VectorRendererProtocol",
    )
    for name in new_names:
        proto = getattr(protocols, name)
        assert getattr(proto, "_is_runtime_protocol", False) is True
        assert getattr(capabilities, name) is proto
        assert not isinstance(object(), proto)

    # Concrete library types satisfy their corresponding Protocols
    assert isinstance(AdvancedTracker(), TemporalTrackerProtocol)
    assert isinstance(Camera(0), InputSourceProtocol)
    assert isinstance(Video("demo.mp4"), InputSourceProtocol)
    assert isinstance(Image("demo.png"), InputSourceProtocol)
    assert isinstance(GesturePack("demo", []), GesturePackProtocol)
    assert isinstance(MultimodalFusionEngine(), FusionStrategyProtocol)

    bus = BoundedEventBus()
    try:
        assert isinstance(bus, OrchestratedEventBusProtocol)
    finally:
        bus.close()

    class _Sink:
        def emit(self, event: Any) -> None:
            _ = event

    class _VectorRenderer:
        def render(self, result: Any, *, width: int = 0, height: int = 0, style: Any = None) -> dict[str, Any]:
            return {"result": result, "w": width, "h": height, "style": style}

    class _OldExtractor:
        def extract(self, landmarks: Any) -> Any:
            return landmarks

    assert isinstance(_Sink(), EventSinkProtocol)
    assert isinstance(_VectorRenderer(), VectorRendererProtocol)
    assert isinstance(_OldExtractor(), FeatureExtractorProtocol)
    assert len(gestures.__all__) == 135


def test_base_model_infer_without_draw_and_is_closed() -> None:
    draw_calls = 0

    class _DummyModel(BaseVisionModel):
        def load_model(self) -> None:
            self.loaded = True

        def detect(self, image: np.ndarray) -> VisionResult:
            return VisionResult(detected=True, confidence=[float(image.mean())])

        def draw(self, image: np.ndarray, result: VisionResult) -> np.ndarray:
            nonlocal draw_calls
            draw_calls += 1
            return image

    model = _DummyModel(model_path=None, config=VisionConfig())
    assert model.is_closed is False
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    res, target = model.infer_without_draw(img)
    assert res.detected is True and draw_calls == 0 and target is img

    pipe = VisionPipeline({"m": model})
    _rendered = pipe.process_frame(img)
    assert draw_calls == 1

    model.close()
    assert model.is_closed is True
    with pytest.raises(RuntimeError, match="closed"):
        model.infer_without_draw(img)


def test_models_lazy_task_resolution_and_console_logging() -> None:
    assert "HAND_LANDMARKER" not in models_pkg.__dict__
    assert "FACE_LANDMARKER" not in models_pkg.__dict__
    assert "POSE_LANDMARKER" not in models_pkg.__dict__
    assert isinstance(HAND_LANDMARKER, Path) and HAND_LANDMARKER.is_file()
    assert isinstance(FACE_LANDMARKER, Path) and FACE_LANDMARKER.is_file()
    assert isinstance(POSE_LANDMARKER, Path) and POSE_LANDMARKER.is_file()
    with pytest.raises(AttributeError):
        _ = models_pkg.DOES_NOT_EXIST  # type: ignore[attr-defined]

    before_count = sum(
        1 for h in logger.handlers if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
    )
    enable_console_logging(logging.WARNING)
    after_count = sum(
        1 for h in logger.handlers if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
    )
    assert after_count == max(1, before_count)
    # Restore default INFO level so subsequent tests stay consistent
    enable_console_logging(logging.INFO)
