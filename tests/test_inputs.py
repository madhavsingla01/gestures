"""Unit tests for Input subsystems (Frame, Camera, Video, Image)."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
import cv2
import numpy as np
import pytest

from gestures.core.frame import Frame
from gestures.core.frame_buffer import FrameBuffer
from gestures.input.image import Image
from gestures.input.video import Video


def test_frame_array_protocol_and_properties():
    img = np.zeros((100, 150, 3), dtype=np.uint8)
    frame = Frame(image=img, frame_id=1, fps=30.0, source="test")

    assert frame.shape == (100, 150, 3)
    assert frame.dtype == np.uint8
    assert frame.width == 150
    assert frame.height == 100

    # __array__ protocol
    arr = np.asarray(frame)
    assert arr.shape == (100, 150, 3)
    assert np.all(arr == 0)

    # copy
    copied = frame.copy()
    assert copied.frame_id == 1
    assert copied.shape == (100, 150, 3)
    copied.image[0, 0] = (255, 255, 255)
    assert frame.image[0, 0, 0] == 0  # Deep copy verified


def test_frame_buffer_last_count_boundaries():
    buffer = FrameBuffer()
    buffer.push(Frame.from_image(np.zeros((1, 1, 3), dtype=np.uint8)))

    assert buffer.last(0) == []
    with pytest.raises(ValueError, match="non-negative"):
        buffer.last(-1)


def test_image_input_processing():
    test_img = np.full((50, 50, 3), 120, dtype=np.uint8)
    with NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        cv2.imwrite(str(tmp_path), test_img)

    try:
        input_source = Image(str(tmp_path))
        input_source.start()
        assert input_source.frame is not None
        assert input_source.frame.shape == (50, 50, 3)
    finally:
        input_source.stop()
        if tmp_path.exists():
            tmp_path.unlink()


def test_video_file_not_found():
    with pytest.raises(FileNotFoundError):
        Video("non_existent_video_path.mp4").start()
