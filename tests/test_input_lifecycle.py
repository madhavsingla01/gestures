"""Hardware-independent input resource lifecycle tests."""

import numpy as np
import pytest
import cv2

from gestures.input.camera import Camera
from gestures.input.video import Video
from gestures.core.exceptions import CameraError


class _Capture:
    def __init__(self, *, opened=True, frames=()):
        self.opened = opened
        self.frames = iter(frames)
        self.released = False
        self.settings = []

    def isOpened(self):
        return self.opened and not self.released

    def set(self, *_args):
        self.settings.append(_args)
        return True

    def read(self):
        return next(self.frames, (False, None))

    def release(self):
        self.released = True


@pytest.fixture
def no_video_window(monkeypatch):
    destroyed = []
    monkeypatch.setattr("gestures.input.camera.cv2.namedWindow", lambda *_args: None)
    monkeypatch.setattr("gestures.input.video.cv2.namedWindow", lambda *_args: None)
    monkeypatch.setattr("gestures.input.camera.cv2.destroyAllWindows", lambda: destroyed.append(True))
    monkeypatch.setattr("gestures.input.video.cv2.destroyAllWindows", lambda: destroyed.append(True))
    monkeypatch.setattr("gestures.input.camera.cv2.imshow", lambda *_args: None)
    monkeypatch.setattr("gestures.input.video.cv2.imshow", lambda *_args: None)
    monkeypatch.setattr("gestures.input.camera.cv2.waitKey", lambda *_args: ord("q"))
    monkeypatch.setattr("gestures.input.video.cv2.waitKey", lambda *_args: ord("q"))
    return destroyed


@pytest.mark.parametrize("input_type", [Camera, Video])
def test_run_releases_capture_when_callback_fails(monkeypatch, no_video_window, input_type):
    capture = _Capture(frames=[(True, np.zeros((2, 2, 3), dtype=np.uint8))])
    monkeypatch.setattr("gestures.input.camera.cv2.VideoCapture", lambda *_args: capture)
    monkeypatch.setattr("gestures.input.video.cv2.VideoCapture", lambda *_args: capture)
    source = Camera(camera_id=0) if input_type is Camera else Video("sample.mp4")

    def fail_callback(_frame):
        raise ValueError("callback failed")

    with pytest.raises(ValueError, match="callback failed"):
        source.run(process_fn=fail_callback)

    assert capture.released
    assert no_video_window


def test_video_end_of_stream_releases_capture(monkeypatch, no_video_window):
    capture = _Capture()
    monkeypatch.setattr("gestures.input.video.cv2.VideoCapture", lambda *_args: capture)

    Video("sample.mp4").run()

    assert capture.released
    assert no_video_window


@pytest.mark.parametrize("input_type", [Camera, Video])
def test_failed_start_releases_capture(monkeypatch, input_type):
    capture = _Capture(opened=False)
    monkeypatch.setattr("gestures.input.camera.cv2.VideoCapture", lambda *_args: capture)
    monkeypatch.setattr("gestures.input.video.cv2.VideoCapture", lambda *_args: capture)
    source = Camera(camera_id=0) if input_type is Camera else Video("missing.mp4")
    expected_error = CameraError if input_type is Camera else FileNotFoundError

    with pytest.raises(expected_error):
        source.start()

    assert capture.released


def test_camera_start_applies_requested_frame_dimensions(monkeypatch):
    capture = _Capture()
    monkeypatch.setattr("gestures.input.camera.cv2.VideoCapture", lambda *_args: capture)
    camera = Camera(camera_id=4, width=1280, height=720, fps=60)

    camera.start()

    assert capture.settings == [
        (cv2.CAP_PROP_FRAME_WIDTH, 1280),
        (cv2.CAP_PROP_FRAME_HEIGHT, 720),
        (cv2.CAP_PROP_FPS, 60),
    ]
    camera.stop()
    assert capture.released


def test_auto_detection_releases_failed_candidates_and_keeps_selected_camera(monkeypatch):
    captures = {}

    class Candidate(_Capture):
        def __init__(self, index):
            super().__init__(opened=index != 0, frames=[(index == 2, None)])
            self.index = index
            captures[index] = self

    monkeypatch.setattr("gestures.input.camera.cv2.VideoCapture", Candidate)
    camera = Camera(camera_id="auto")

    camera.start()

    assert camera.camera_id == 2
    assert captures[0].released
    assert captures[1].released
    assert not captures[2].released
    camera.stop()
