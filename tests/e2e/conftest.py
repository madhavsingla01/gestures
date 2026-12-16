"""Shared pytest fixtures for opaque-box E2E tests.

Only external hardware/framework boundaries are patched here:
1. ``mediapipe.tasks.vision.{Hand,Face,Pose}Landmarker.create_from_options``
2. OpenCV VideoCapture and GUI window calls on input/diagnostics modules
3. ``model_registry`` snapshot/restore via public ``ModelRegistry`` methods
"""

from __future__ import annotations

from collections import deque
from typing import Any, Callable
import warnings

import mediapipe as mp
import pytest

from gestures.registry import model_registry
from tests.e2e.helpers import (
    FakeVideoCapture,
    mp_face_payload,
    mp_hand_payload,
    mp_pose_payload,
)


class FakeLandmarker:
    """Stub MediaPipe Landmarker task runner recording options and lifecycle calls."""

    def __init__(
        self,
        options: Any,
        sequence_provider: Callable[[int, Any], Any],
    ) -> None:
        self.options = options
        self._sequence_provider = sequence_provider
        self.detect_calls: list[Any] = []
        self.close_calls: int = 0

    def detect(self, mp_image: Any) -> Any:
        call_index = len(self.detect_calls)
        self.detect_calls.append(mp_image)
        return self._sequence_provider(call_index, mp_image)

    def close(self) -> None:
        self.close_calls += 1


class MediaPipeStubController:
    """Controls scripted payloads returned by MediaPipe Landmarker stubs."""

    def __init__(self) -> None:
        self.hand_instances: list[FakeLandmarker] = []
        self.face_instances: list[FakeLandmarker] = []
        self.pose_instances: list[FakeLandmarker] = []

        self._hand_queue: deque[Any] = deque()
        self._face_queue: deque[Any] = deque()
        self._pose_queue: deque[Any] = deque()

        self._hand_default: Any = mp_hand_payload()
        self._face_default: Any = mp_face_payload()
        self._pose_default: Any = mp_pose_payload()

        self._hand_fn: Callable[[int, Any], Any] | None = None
        self._face_fn: Callable[[int, Any], Any] | None = None
        self._pose_fn: Callable[[int, Any], Any] | None = None

    def set_hand_sequence(self, items: list[Any], *, default: Any = None) -> None:
        self._hand_fn = None
        self._hand_queue = deque(items)
        self._hand_default = mp_hand_payload() if default is None else default

    def set_face_sequence(self, items: list[Any], *, default: Any = None) -> None:
        self._face_fn = None
        self._face_queue = deque(items)
        self._face_default = mp_face_payload() if default is None else default

    def set_pose_sequence(self, items: list[Any], *, default: Any = None) -> None:
        self._pose_fn = None
        self._pose_queue = deque(items)
        self._pose_default = mp_pose_payload() if default is None else default

    def set_hand_callback(self, fn: Callable[[int, Any], Any]) -> None:
        self._hand_fn = fn

    def set_face_callback(self, fn: Callable[[int, Any], Any]) -> None:
        self._face_fn = fn

    def set_pose_callback(self, fn: Callable[[int, Any], Any]) -> None:
        self._pose_fn = fn

    def _next_hand(self, idx: int, mp_image: Any) -> Any:
        if self._hand_fn is not None:
            return self._hand_fn(idx, mp_image)
        if self._hand_queue:
            return self._hand_queue.popleft()
        return self._hand_default

    def _next_face(self, idx: int, mp_image: Any) -> Any:
        if self._face_fn is not None:
            return self._face_fn(idx, mp_image)
        if self._face_queue:
            return self._face_queue.popleft()
        return self._face_default

    def _next_pose(self, idx: int, mp_image: Any) -> Any:
        if self._pose_fn is not None:
            return self._pose_fn(idx, mp_image)
        if self._pose_queue:
            return self._pose_queue.popleft()
        return self._pose_default

    def create_hand(self, options: Any) -> FakeLandmarker:
        inst = FakeLandmarker(options, self._next_hand)
        self.hand_instances.append(inst)
        return inst

    def create_face(self, options: Any) -> FakeLandmarker:
        inst = FakeLandmarker(options, self._next_face)
        self.face_instances.append(inst)
        return inst

    def create_pose(self, options: Any) -> FakeLandmarker:
        inst = FakeLandmarker(options, self._next_pose)
        self.pose_instances.append(inst)
        return inst


@pytest.fixture
def fake_mediapipe_tasks(monkeypatch: pytest.MonkeyPatch) -> MediaPipeStubController:
    """Stub MediaPipe Landmarker.create_from_options while preserving real path checks."""
    controller = MediaPipeStubController()

    monkeypatch.setattr(
        mp.tasks.vision.HandLandmarker,
        "create_from_options",
        staticmethod(controller.create_hand),
    )
    monkeypatch.setattr(
        mp.tasks.vision.FaceLandmarker,
        "create_from_options",
        staticmethod(controller.create_face),
    )
    monkeypatch.setattr(
        mp.tasks.vision.PoseLandmarker,
        "create_from_options",
        staticmethod(controller.create_pose),
    )
    return controller


class HeadlessCv2Controller:
    """Captures OpenCV GUI calls and serves scripted VideoCapture instances."""

    def __init__(self) -> None:
        self.capture_factory: Callable[[Any], FakeVideoCapture] = (
            lambda src: FakeVideoCapture([], opened=False, source=src)
        )
        self.captures: list[FakeVideoCapture] = []
        self.named_windows: list[tuple[str, int]] = []
        self.imshow_frames: list[tuple[str, Any]] = []
        self.destroy_calls: int = 0
        self.wait_keys: deque[int] = deque()
        self.default_wait_key: int = 1

    def set_capture_factory(self, factory: Callable[[Any], FakeVideoCapture]) -> None:
        self.capture_factory = factory

    def set_wait_keys(self, keys: list[int], *, default: int = 1) -> None:
        self.wait_keys = deque(keys)
        self.default_wait_key = default

    def video_capture(self, source: Any) -> FakeVideoCapture:
        cap = self.capture_factory(source)
        self.captures.append(cap)
        return cap

    def named_window(self, name: str, flags: int = 0) -> None:
        self.named_windows.append((name, flags))

    def imshow(self, name: str, image: Any) -> None:
        self.imshow_frames.append((name, image.copy()))

    def wait_key(self, _delay: int = 0) -> int:
        if self.wait_keys:
            return self.wait_keys.popleft()
        return self.default_wait_key

    def destroy_all_windows(self) -> None:
        self.destroy_calls += 1


@pytest.fixture
def headless_cv2(monkeypatch: pytest.MonkeyPatch) -> HeadlessCv2Controller:
    """Patch OpenCV capture & GUI window primitives on input/diagnostics modules."""
    import gestures.camera_diagnostics as cam_diag
    import gestures.input.camera as cam_mod
    import gestures.input.image as img_mod
    import gestures.input.video as vid_mod

    ctrl = HeadlessCv2Controller()

    for mod in (cam_mod, vid_mod, img_mod, cam_diag):
        monkeypatch.setattr(mod.cv2, "namedWindow", ctrl.named_window)
        monkeypatch.setattr(mod.cv2, "imshow", ctrl.imshow)
        monkeypatch.setattr(mod.cv2, "waitKey", ctrl.wait_key)
        monkeypatch.setattr(mod.cv2, "destroyAllWindows", ctrl.destroy_all_windows)

    for mod in (cam_mod, vid_mod, cam_diag):
        monkeypatch.setattr(mod.cv2, "VideoCapture", ctrl.video_capture)

    return ctrl


@pytest.fixture(autouse=True)
def isolated_registry():
    """Snapshot and restore ``model_registry`` via public APIs around each test."""
    snapshot = {name: model_registry.get_factory(name) for name in model_registry.available}
    try:
        yield model_registry
    finally:
        for name in list(model_registry.available):
            if name not in snapshot:
                model_registry.unregister(name)
        for name, factory in snapshot.items():
            model_registry.register(name, factory, overwrite=True)


@pytest.fixture(autouse=True)
def suppress_mediapipe_deprecation_noise():
    """Keep test output readable if MediaPipe/protobuf emits unrelated deprecation warnings."""
    with warnings.catch_warnings():
        yield
