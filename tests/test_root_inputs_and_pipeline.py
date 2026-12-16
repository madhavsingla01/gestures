"""Root-level edge-case tests for gestures.input."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pytest

from gestures.core.frame import Frame
from gestures.input import batch as batch_mod
from gestures.input import camera as camera_mod
from gestures.input import screen as screen_mod
from gestures.input import stream as stream_mod
from gestures.input import video as video_mod
from gestures.input.async_capture import AsyncFrameCapture
from gestures.input.base import BaseInput
from gestures.input.batch import BatchVideoProcessor, ImageDirectory
from gestures.input.camera import Camera, _next_unique_path
from gestures.input.multi import TimestampSynchronizer
from gestures.input.policies import BoundedFrameQueue, DropPolicy, ReconnectPolicy, normalize_drop_policy
from gestures.input.screen import ScreenCapture, _default_screen_grabber, _to_bgr_array
from gestures.input.stream import NetworkStream, _redact_url
from gestures.input.synthetic import SyntheticInput
from gestures.input.video import Video


def test_input_base_policies_and_synthetic() -> None:
    class _BareInput(BaseInput):
        def start(self):
            return super().start()

        def stop(self):
            return super().stop()

        def run(self):
            return super().run()

    bi = _BareInput()
    assert bi.start() is None
    assert bi.stop() is None
    assert bi.run() is None
    assert bi.read_frame() is None

    with pytest.raises(ValueError):
        normalize_drop_policy("unknown_policy")

    rp = ReconnectPolicy(enabled=True, max_attempts=3, initial_delay=0.1, backoff_factor=2.0, max_delay=0.3)
    assert rp.delay_for_attempt(1) == pytest.approx(0.1)
    assert rp.delay_for_attempt(10) == pytest.approx(0.3)

    q = BoundedFrameQueue(max_size=2, drop_policy=DropPolicy.DROP_OLDEST)
    assert q.pop(timeout=0.0) is None

    syn = SyntheticInput(num_frames=1, width=8, height=8)
    syn.start()
    assert syn.read_frame() is not None
    assert syn.read_frame() is None
    syn.close()


def test_camera_video_and_stream_edge_cases(tmp_path: Path, monkeypatch) -> None:
    # _next_unique_path collision branch
    import time as _time
    ts_str = str(int(_time.time()))
    existing = tmp_path / f"shot_{ts_str}.png"
    existing.write_bytes(b"x")
    unique = _next_unique_path(str(tmp_path / "shot"), "png")
    assert unique.endswith(".png") and unique != str(existing)

    # Camera configure & DirectShow fallback branch
    cam = Camera(camera_id="auto", width=16, height=16, fps=10.0)
    cam.configure(width=32, height=24, fps=15.0, enforce_resolution=True, enforce_fps=True)
    assert (cam.width, cam.height, cam.fps) == (32, 24, 15.0)
    assert cam.enforce_resolution and cam.enforce_fps

    class _FakeCap:
        def __init__(self, open_ok: bool, read_ok: bool) -> None:
            self._open = open_ok
            self._read = read_ok
            self.released = False

        def isOpened(self) -> bool:
            return self._open

        def read(self):
            return (self._read, np.zeros((8, 8, 3), dtype=np.uint8) if self._read else None)

        def set(self, *_a) -> bool:
            return True

        def release(self) -> None:
            self.released = True

    monkeypatch.setattr(
        camera_mod.cv2,
        "VideoCapture",
        lambda idx: _FakeCap(True, True) if idx == camera_mod.cv2.CAP_DSHOW else _FakeCap(False, False),
    )
    cam._auto_detect_camera()
    assert cam.camera_id == camera_mod.cv2.CAP_DSHOW and cam.cap is not None
    cam.close()

    # Stream URL redaction for IPv6 & invalid port
    redacted_v6 = _redact_url("rtsp://user:secret@[::1]:554/stream")
    assert "secret" not in redacted_v6 and "[::1]" in redacted_v6
    assert "user:secret" not in _redact_url("rtsp://user:secret@host:badport/stream")

    with pytest.raises(ValueError, match="strings"):
        NetworkStream("rtsp://example.com/live", headers={"k": 123})  # type: ignore[dict-item]
    ns_user_only = NetworkStream("rtsp://example.com/live", username="alice")
    assert "alice@" in ns_user_only.effective_url
    ns_embedded = NetworkStream("rtsp://bob:pw@example.com/live", username="alice")
    assert ns_embedded.effective_url == "rtsp://bob:pw@example.com/live"

    class _BoomReadCap:
        def isOpened(self) -> bool:
            return True

        def read(self):
            raise RuntimeError("socket reset")

        def set(self, *_a) -> bool:
            return True

        def release(self) -> None:
            pass

    ns = NetworkStream(
        "rtsp://example.com/live",
        capture_factory=lambda _u: _BoomReadCap(),
        reconnect=False,
    )
    ns.start()
    assert ns.read_frame() is None
    ns.close()

    # Video invalid path type & restart releasing old cap & read exception
    with pytest.raises(TypeError):
        Video(123)  # type: ignore[arg-type]
    cap_a = _FakeCap(True, True)
    cap_b = _BoomReadCap()
    caps = [cap_a, cap_b]
    monkeypatch.setattr(video_mod.cv2, "VideoCapture", lambda _p: caps.pop(0))
    vid = Video(tmp_path / "v.mp4", enforce_fps=True)
    vid.start()
    vid.start()  # releases cap_a
    assert cap_a.released
    assert vid.read_frame() is None  # cap_b raises -> handled safely
    vid.close()


def test_screen_batch_async_and_multi_edges(tmp_path: Path, monkeypatch) -> None:
    # _to_bgr_array invalid shapes & RGBA
    with pytest.raises(ValueError):
        _to_bgr_array(np.zeros((0, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        _to_bgr_array(np.zeros((4,), dtype=np.uint8))
    assert _to_bgr_array(np.zeros((4, 4, 4), dtype=np.uint8)).shape == (4, 4, 3)

    # _default_screen_grabber without all_screens parameter
    import types as _types
    import sys as _sys

    class _FakeImgGrab:
        @staticmethod
        def grab(bbox=None):
            return np.zeros((4, 4, 3), dtype=np.uint8)

    fake_pil = _types.ModuleType("PIL")
    fake_pil.ImageGrab = _FakeImgGrab  # type: ignore[attr-defined]
    monkeypatch.setitem(_sys.modules, "PIL", fake_pil)
    assert _default_screen_grabber(None).shape == (4, 4, 3)

    sc = ScreenCapture(grabber=lambda _region: None)
    sc.start()
    assert sc.read_frame() is None
    sc.close()

    # ImageDirectory current_path & BatchVideoProcessor single file + unreadable skip
    img_dir = ImageDirectory(tmp_path)
    assert img_dir.current_path is None

    single_vid = tmp_path / "one.mp4"
    single_vid.write_bytes(b"fake")
    bvp = BatchVideoProcessor(single_vid, on_error="skip")
    assert bvp._resolve_files() == [single_vid.resolve()]
    bvp.start()
    bvp.close()

    # AsyncFrameCapture properties & close warning isolation
    class _BadCloseSource(BaseInput):
        def start(self):
            return self

        def read_frame(self):
            return None

        def run(self):
            return None

        def stop(self):
            raise RuntimeError("close boom")

    afc = AsyncFrameCapture(_BadCloseSource(), max_queue_size=4, drop_policy="drop_oldest")
    assert afc.drop_policy == DropPolicy.DROP_OLDEST and afc.max_queue_size == 4
    afc.start()
    afc.stop()

    # TimestampSynchronizer push_many & empty sync
    ts = TimestampSynchronizer(tolerance_ms=50.0)
    assert ts.sync(["a", "b"]) is None
    f = Frame.from_image(np.zeros((2, 2, 3), dtype=np.uint8), source="a")
    f.timestamp = 1.0
    ts.push_many({"a": f})
    assert ts.adjusted_timestamp("a", f) == 1.0
