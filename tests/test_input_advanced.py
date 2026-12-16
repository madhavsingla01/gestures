"""Comprehensive hardware-independent tests for advanced input capabilities."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image as PILImage
import pytest

import gestures
from gestures import (
    AsyncFrameCapture,
    BaseInput,
    BatchVideoProcessor,
    BoundedFrameQueue,
    Camera,
    DropPolicy,
    Frame,
    FrameRateLimiter,
    FrameRecorder,
    FrameReplay,
    HTTPStream,
    IPCamera,
    Image,
    ImageDirectory,
    MultiCamera,
    NetworkStream,
    RTSPStream,
    ReconnectPolicy,
    ScreenCapture,
    ScreenCaptureError,
    StreamConfig,
    StreamError,
    SyncedFrameBundle,
    SyntheticInput,
    TimestampSynchronizer,
    Video,
    VideoBatchItemResult,
    Vision,
    VisionConfig,
)
from gestures.core.exceptions import CameraError
from gestures.input.multi import synchronize_frames
from gestures.input.policies import normalize_frame_image


class _FakeCapture:
    """In-memory OpenCV VideoCapture substitute for deterministic stream/camera tests."""

    def __init__(self, *, opened: bool = True, frames: list[tuple[bool, np.ndarray | None]] | None = None):
        self.opened = opened
        self.frames = iter(frames or [])
        self.released = False
        self.settings: list[tuple[int, Any]] = []

    def isOpened(self) -> bool:
        return self.opened and not self.released

    def set(self, prop: int, value: object) -> bool:
        self.settings.append((prop, value))
        return True

    def read(self):
        return next(self.frames, (False, None))

    def release(self) -> None:
        self.released = True


class _ControllableInput(BaseInput):
    """Scriptable BaseInput for hot-swap, multi-cam, and async error tests."""

    def __init__(self, frames: list[Frame | None], *, camera_id: int | str | None = None, fail_on_start: bool = False):
        super().__init__()
        self.camera_id = camera_id
        self._frames = iter(frames)
        self.fail_on_start = fail_on_start
        self.started = False
        self.stopped = False

    def start(self):
        if self.fail_on_start:
            raise CameraError(self.camera_id or "fake")
        self._closed = False
        self.started = True
        return self

    def stop(self) -> None:
        self._closed = True
        self.stopped = True

    def read_frame(self) -> Frame | None:
        if self._closed or not self.started:
            return None
        return next(self._frames, None)

    def run(self, process_fn=None, **kwargs) -> None:
        self.start()
        try:
            for frame in self.iter_frames(auto_start=False):
                if process_fn is not None:
                    process_fn(frame)
        finally:
            self.stop()


# ---------------------------------------------------------------------------
# 1. Configurable resolution & FPS + Frame dropping policies
# ---------------------------------------------------------------------------


def test_stream_config_and_camera_configure_and_resize(monkeypatch: pytest.MonkeyPatch):
    img_big = np.full((240, 320, 3), 42, dtype=np.uint8)
    cap = _FakeCapture(opened=True, frames=[(True, img_big), (True, img_big), (True, img_big)])
    monkeypatch.setattr("gestures.input.camera.cv2.VideoCapture", lambda *_a: cap)
    now = [0.0]
    monkeypatch.setattr("gestures.input.policies.time.monotonic", lambda: now[0])

    cfg = StreamConfig(width=160, height=120, fps=15.0, enforce_resolution=True, enforce_fps=True)
    sleeps: list[float] = []
    cam = Camera(camera_id=0, config=cfg, sleeper=sleeps.append)
    cam.start()

    f1 = cam.read_frame()
    assert f1 is not None
    assert f1.image.shape == (120, 160, 3)

    cam.configure(width=80, height=60, fps=10.0)
    assert (cv2.CAP_PROP_FRAME_WIDTH, 80) in cap.settings
    assert (cv2.CAP_PROP_FRAME_HEIGHT, 60) in cap.settings
    assert (cv2.CAP_PROP_FPS, 10.0) in cap.settings

    # First read after configure() initializes the new FrameRateLimiter epoch;
    # second read after advancing clock by 0.02s must sleep 0.08s for 10.0 FPS.
    f2 = cam.read_frame()
    assert f2 is not None
    assert f2.image.shape == (60, 80, 3)
    assert sleeps == []

    now[0] += 0.02
    f3 = cam.read_frame()
    assert f3 is not None
    assert f3.image.shape == (60, 80, 3)
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(0.08, abs=1e-6)

    cam.close()
    assert cap.released


def test_frame_rate_limiter_enforces_target_fps():
    now = [0.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    limiter = FrameRateLimiter(10.0, clock=fake_clock, sleeper=fake_sleep)
    assert limiter.wait_if_needed() == 0.0
    now[0] += 0.02
    slept = limiter.wait_if_needed()
    assert pytest.approx(slept, abs=1e-6) == 0.08
    assert len(sleeps) == 1


@pytest.mark.parametrize("policy", [DropPolicy.DROP_OLDEST, DropPolicy.DROP_NEWEST])
def test_bounded_frame_queue_drop_policies(policy: DropPolicy):
    q = BoundedFrameQueue(max_size=2, drop_policy=policy)
    f0 = Frame.from_image(np.zeros((2, 2, 3), dtype=np.uint8), frame_id=0)
    f1 = Frame.from_image(np.zeros((2, 2, 3), dtype=np.uint8), frame_id=1)
    f2 = Frame.from_image(np.zeros((2, 2, 3), dtype=np.uint8), frame_id=2)

    assert q.push(f0) is True
    assert q.push(f1) is True
    accepted = q.push(f2)

    if policy is DropPolicy.DROP_OLDEST:
        assert accepted is True
        assert [q.pop(timeout=0.1).frame_id, q.pop(timeout=0.1).frame_id] == [1, 2]
    else:
        assert accepted is False
        assert [q.pop(timeout=0.1).frame_id, q.pop(timeout=0.1).frame_id] == [0, 1]
    assert q.stats["dropped"] == 1


def test_bounded_frame_queue_block_policy_timeout_and_wakeup():
    q = BoundedFrameQueue(max_size=1, drop_policy=DropPolicy.BLOCK)
    f0 = Frame.from_image(np.zeros((2, 2, 3), dtype=np.uint8), frame_id=0)
    f1 = Frame.from_image(np.zeros((2, 2, 3), dtype=np.uint8), frame_id=1)

    assert q.push(f0) is True
    assert q.push(f1, timeout=0.02) is False
    assert q.stats["dropped"] == 1

    push_starting = threading.Event()
    push_results: list[bool] = []

    def blocked_push() -> None:
        push_starting.set()
        push_results.append(q.push(f1, timeout=2.0))

    t = threading.Thread(target=blocked_push)
    t.start()
    assert push_starting.wait(timeout=2.0)
    deadline = time.monotonic() + 2.0
    while q.stats["captured"] < 2:
        assert time.monotonic() < deadline

    popped = q.pop(timeout=0.5)
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert popped is not None and popped.frame_id == 0
    assert push_results == [True]
    next_frame = q.pop(timeout=0.2)
    assert next_frame is not None and next_frame.frame_id == 1


# ---------------------------------------------------------------------------
# 2. RTSP, IP camera, HTTP streams & Automatic reconnection
# ---------------------------------------------------------------------------


def test_rtsp_http_ip_stream_validation_and_credentials():
    with pytest.raises(ValueError, match="Invalid stream URL"):
        RTSPStream("http://example.com/live")
    with pytest.raises(ValueError, match="Invalid stream URL"):
        HTTPStream("rtsp://example.com/live")

    rtsp = RTSPStream("rtsp://cam.local:554/stream1", username="admin", password="s ecret")
    assert rtsp.effective_url == "rtsp://admin:s%20ecret@cam.local:554/stream1"

    http = HTTPStream("https://example.com/video.mjpg")
    assert http.source_name == "http"

    ipcam = IPCamera("http://192.168.1.50:8080/video")
    assert ipcam.source_name == "ip_camera"


def test_network_stream_automatic_reconnection():
    img1 = np.full((16, 16, 3), 10, dtype=np.uint8)
    img2 = np.full((16, 16, 3), 20, dtype=np.uint8)
    attempts = {"count": 0}

    def factory(_url: str):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return _FakeCapture(opened=True, frames=[(True, img1), (False, None)])
        if attempts["count"] == 2:
            return _FakeCapture(opened=False)
        return _FakeCapture(opened=True, frames=[(True, img2)])

    reconnect_events: list[tuple[int, str]] = []
    disconnect_events: list[Exception | None] = []
    sleeps: list[float] = []
    policy = ReconnectPolicy(enabled=True, max_attempts=3, initial_delay=0.1, backoff_factor=2.0, max_delay=0.5)

    stream = NetworkStream(
        "rtsp://127.0.0.1:8554/cam",
        reconnect=policy,
        capture_factory=factory,
        on_reconnect=lambda n, u: reconnect_events.append((n, u)),
        on_disconnect=disconnect_events.append,
        sleeper=sleeps.append,
    )

    with stream:
        stream.start()
        f1 = stream.read_frame()
        f2 = stream.read_frame()
        assert f1 is not None and f1.image[0, 0, 0] == 10
        assert f2 is not None and f2.image[0, 0, 0] == 20
        assert stream.reconnect_count == 1
        assert reconnect_events == [(2, "rtsp://127.0.0.1:8554/cam")]
        assert len(disconnect_events) == 1
        assert sleeps == [0.1, 0.2]


def test_network_stream_raises_when_initial_open_fails():
    stream = HTTPStream("http://127.0.0.1:9999/bad", capture_factory=lambda _u: _FakeCapture(opened=False))
    with pytest.raises(StreamError):
        stream.start()


def test_camera_reconnects_automatically(monkeypatch: pytest.MonkeyPatch):
    img1 = np.full((12, 12, 3), 5, dtype=np.uint8)
    img2 = np.full((12, 12, 3), 99, dtype=np.uint8)
    calls = {"n": 0}

    def fake_vc(_id):
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeCapture(opened=True, frames=[(True, img1), (False, None)])
        return _FakeCapture(opened=True, frames=[(True, img2)])

    monkeypatch.setattr("gestures.input.camera.cv2.VideoCapture", fake_vc)
    sleeps: list[float] = []
    cam = Camera(
        camera_id=0,
        reconnect=ReconnectPolicy(enabled=True, max_attempts=2, initial_delay=0.05),
        sleeper=sleeps.append,
    )
    with cam:
        cam.start()
        assert cam.read_frame().image[0, 0, 0] == 5
        assert cam.read_frame().image[0, 0, 0] == 99
        assert cam.reconnect_count == 1
        assert sleeps == [0.05]


# ---------------------------------------------------------------------------
# 3. Multiple webcam support, Hot-swapping & Timestamp synchronization
# ---------------------------------------------------------------------------


def test_multi_camera_explicit_and_auto_hot_swap():
    f_a1 = Frame(image=np.full((20, 20, 3), 1, dtype=np.uint8), frame_id=0, timestamp=0.1, source="cam_0")
    f_a2 = Frame(image=np.full((20, 20, 3), 2, dtype=np.uint8), frame_id=1, timestamp=0.2, source="cam_0")
    f_b1 = Frame(image=np.full((20, 20, 3), 3, dtype=np.uint8), frame_id=0, timestamp=0.1, source="cam_1")
    f_swap_1 = Frame(image=np.full((20, 20, 3), 77, dtype=np.uint8), frame_id=0, timestamp=1.0, source="cam_2")
    f_swap_2 = Frame(image=np.full((20, 20, 3), 78, dtype=np.uint8), frame_id=1, timestamp=2.0, source="cam_2")
    f_swap_3 = Frame(image=np.full((20, 20, 3), 79, dtype=np.uint8), frame_id=2, timestamp=3.0, source="cam_2")
    f_swap_4 = Frame(image=np.full((20, 20, 3), 80, dtype=np.uint8), frame_id=3, timestamp=4.0, source="cam_2")
    f_swap_5 = Frame(image=np.full((20, 20, 3), 81, dtype=np.uint8), frame_id=4, timestamp=5.0, source="cam_2")

    src0 = _ControllableInput([f_a1, f_a2], camera_id=0)
    src1 = _ControllableInput([f_b1], camera_id=1)  # exhausts after 1 frame

    def factory(**kwargs):
        cid = kwargs["camera_id"]
        if cid == 2:
            return _ControllableInput([f_swap_1, f_swap_2, f_swap_3, f_swap_4, f_swap_5], camera_id=2)
        if cid == 3:
            return _ControllableInput(
                [
                    Frame(image=np.full((20, 20, 3), 88, dtype=np.uint8), frame_id=0, timestamp=1.0, source="cam_3"),
                    Frame(image=np.full((20, 20, 3), 89, dtype=np.uint8), frame_id=1, timestamp=2.0, source="cam_3"),
                    Frame(image=np.full((20, 20, 3), 90, dtype=np.uint8), frame_id=2, timestamp=3.0, source="cam_3"),
                    Frame(image=np.full((20, 20, 3), 91, dtype=np.uint8), frame_id=3, timestamp=4.0, source="cam_3"),
                ],
                camera_id=3,
            )
        raise AssertionError(f"Unexpected camera_id {cid}")

    swaps: list[tuple[str, Any, Any]] = []
    multi = MultiCamera(
        {"left": src0, "right": src1},
        auto_hot_swap=True,
        fallback_ids=[2],
        device_scanner=lambda: [0, 1, 2, 3],
        camera_factory=factory,
        sync_tolerance_ms=None,
        on_swap=lambda name, old_id, new_id: swaps.append((name, old_id, new_id)),
    )

    with multi:
        multi.start()
        batch1 = multi.read_frames()
        assert batch1["left"].image[0, 0, 0] == 1
        assert batch1["right"].image[0, 0, 0] == 3

        # On second read, src1 returns None -> auto hot-swaps slot "right" to camera 2
        batch2 = multi.read_frames()
        assert batch2["left"].image[0, 0, 0] == 2
        assert batch2["right"].image[0, 0, 0] == 77
        assert src1.stopped is True
        assert swaps == [("right", 1, 2)]

        # Explicit runtime hot-swap to camera 3
        multi.swap_camera("left", 3)
        batch3 = multi.read_frames()
        assert batch3["left"].image[0, 0, 0] == 88
        assert src0.stopped is True

        # Composite read_frame works before and after remove_source, and read_synced returns valid bundle
        extra_src = _ControllableInput(
            [
                Frame(image=np.zeros((20, 20, 3), dtype=np.uint8), frame_id=0, timestamp=1.0),
                Frame(image=np.zeros((20, 20, 3), dtype=np.uint8), frame_id=1, timestamp=2.0),
            ],
            camera_id=4,
        )
        multi.add_source("extra", extra_src)
        assert "extra" in multi.sources
        comp = multi.read_frame()
        assert comp is not None
        assert comp.source == "multi_camera"
        assert comp.image.shape == (20, 60, 3)

        multi.remove_source("extra")
        assert "extra" not in multi.sources
        assert extra_src.stopped is True

        comp2 = multi.read_frame()
        assert comp2 is not None
        assert comp2.source == "multi_camera"
        assert comp2.image.shape == (20, 40, 3)

        bundle = multi.read_synced()
        assert isinstance(bundle, SyncedFrameBundle)
        assert set(bundle.frames.keys()) == {"left", "right"}
        assert bundle.dropped_sources == ()


def test_timestamp_synchronizer_strategies_and_clock_offsets():
    sync = TimestampSynchronizer(tolerance_ms=30.0, strategy="nearest", clock_offsets={"right": 0.100})
    img = np.zeros((8, 8, 3), dtype=np.uint8)

    sync.push("left", Frame(image=img, frame_id=0, timestamp=10.000, source="left"))
    sync.push("left", Frame(image=img, frame_id=1, timestamp=10.050, source="left"))
    sync.push("right", Frame(image=img, frame_id=0, timestamp=9.940, source="right"))  # +0.100 -> 10.040

    bundle = sync.sync(["left", "right"])
    assert bundle is not None
    assert bundle.frames["left"].frame_id == 1  # 10.050 closest to 10.040 within 30ms
    assert bundle.frames["right"].frame_id == 0
    assert bundle.skew_ms == pytest.approx(10.0, abs=1e-3)

    # Stateless synchronize_frames helper
    out_of_sync = synchronize_frames(
        {
            "a": Frame(image=img, timestamp=1.0),
            "b": Frame(image=img, timestamp=1.2),
        },
        tolerance_ms=50.0,
    )
    assert out_of_sync is None

    # drop_stale strategy discards old frames and keeps aligned pair
    drop_sync = TimestampSynchronizer(tolerance_ms=20.0, strategy="drop_stale")
    drop_sync.push("a", Frame(image=img, frame_id=0, timestamp=1.000))
    drop_sync.push("a", Frame(image=img, frame_id=1, timestamp=2.000))
    drop_sync.push("b", Frame(image=img, frame_id=0, timestamp=2.005))
    aligned = drop_sync.sync(["a", "b"])
    assert aligned is not None
    assert aligned.frames["a"].frame_id == 1
    assert aligned.skew_ms == pytest.approx(5.0, abs=1e-3)


# ---------------------------------------------------------------------------
# 4. Screen capture, Image directory, Batch video processing
# ---------------------------------------------------------------------------


def test_screen_capture_region_and_resizing():
    regions_seen: list[Any] = []

    def fake_grabber(region):
        regions_seen.append(region)
        # Return RGBA array to test conversion to 3-channel BGR
        return np.full((100, 200, 4), 180, dtype=np.uint8)

    sc = ScreenCapture(
        region=(10, 20, 200, 100),
        width=100,
        height=50,
        fps=20.0,
        enforce_fps=False,
        grabber=fake_grabber,
    )
    with sc:
        frames = list(sc.iter_frames(max_frames=2))
        assert len(frames) == 2
        assert frames[0].image.shape == (50, 100, 3)
        assert frames[0].source == "screen"
    assert regions_seen == [(10, 20, 200, 100), (10, 20, 200, 100)]

    bad_sc = ScreenCapture(grabber=lambda _r: (_ for _ in ()).throw(RuntimeError("no display")))
    with pytest.raises(ScreenCaptureError):
        bad_sc.start()
        bad_sc.read_frame()


def test_image_directory_processing_and_filtering(tmp_path: Path):
    cv2.imwrite(str(tmp_path / "b.png"), np.full((30, 40, 3), 20, dtype=np.uint8))
    cv2.imwrite(str(tmp_path / "a.jpg"), np.full((30, 40, 3), 10, dtype=np.uint8))
    (tmp_path / "corrupt.png").write_bytes(b"not-an-image")
    sub = tmp_path / "nested"
    sub.mkdir()
    cv2.imwrite(str(sub / "c.png"), np.full((30, 40, 3), 30, dtype=np.uint8))

    dir_input = ImageDirectory(tmp_path, recursive=False, width=20, height=15, on_error="skip")
    outputs = dir_input.process_all(lambda f: (f.source, f.image.shape))
    assert outputs == [
        ("image_dir:a.jpg", (15, 20, 3)),
        ("image_dir:b.png", (15, 20, 3)),
    ]

    rec_input = ImageDirectory(tmp_path, recursive=True, on_error="skip")
    assert len(rec_input.process_all()) == 3

    strict_input = ImageDirectory(tmp_path, on_error="raise")
    with pytest.raises(OSError, match="Failed to decode"):
        strict_input.process_all()


def test_batch_video_processor(tmp_path: Path):
    for name, val in (("v1.mp4", 50), ("v2.mp4", 120)):
        writer = cv2.VideoWriter(
            str(tmp_path / name),
            cv2.VideoWriter_fourcc(*"mp4v"),
            10.0,
            (32, 24),
        )
        for _ in range(4):
            writer.write(np.full((24, 32, 3), val, dtype=np.uint8))
        writer.release()

    out_dir = tmp_path / "out"
    batch = BatchVideoProcessor(
        tmp_path,
        frame_step=2,
        max_frames_per_video=2,
        width=16,
        height=12,
    )
    results = batch.process_all(
        lambda f: Frame(image=f.image, frame_id=f.frame_id, fps=f.fps, source=f.source),
        output_dir=out_dir,
        save_annotated=True,
    )
    assert len(results) == 2
    assert all(r.frames_processed == 2 for r in results)
    assert all(r.output_path is not None and r.output_path.is_file() for r in results)

    # Also test read_frame sequential iteration across the batch
    batch_iter = BatchVideoProcessor([tmp_path / "v1.mp4", tmp_path / "v2.mp4"], frame_step=2)
    frames = list(batch_iter.iter_frames(auto_close=True))
    assert len(frames) == 4
    assert frames[0].source == "video_batch:v1.mp4"
    assert frames[2].source == "video_batch:v2.mp4"


# ---------------------------------------------------------------------------
# 5. Asynchronous capture, Recording & Replay, Synthetic input & Vision integration
# ---------------------------------------------------------------------------


def test_async_frame_capture_with_synthetic_source():
    syn = SyntheticInput(
        width=40,
        height=30,
        fps=60.0,
        num_frames=6,
        pattern="gradient",
        start_timestamp=100.0,
    )
    async_cap = AsyncFrameCapture(
        syn,
        max_queue_size=2,
        drop_policy=DropPolicy.BLOCK,
        read_timeout=1.0,
        push_timeout=2.0,
    )

    received: list[int] = []
    with async_cap:
        async_cap.run(process_fn=lambda f: received.append(f.frame_id))
    assert received == [0, 1, 2, 3, 4, 5]
    assert async_cap.stats["delivered"] == 6
    assert syn.is_closed

    # Verify DROP_OLDEST retains newest frames deterministically under slow consumer pressure
    pushed_enough = threading.Event()
    allow_exit = threading.Event()

    def _gated_generator(frame_id: int, _ts: float) -> np.ndarray:
        if frame_id == 4:
            pushed_enough.set()
            allow_exit.wait(timeout=5.0)
        return np.full((16, 16, 3), frame_id, dtype=np.uint8)

    syn_drop = SyntheticInput(
        width=16,
        height=16,
        num_frames=8,
        frame_generator=_gated_generator,
    )
    async_drop = AsyncFrameCapture(
        syn_drop,
        max_queue_size=2,
        drop_policy=DropPolicy.DROP_OLDEST,
        read_timeout=0.5,
    )
    with async_drop:
        async_drop.start()
        try:
            assert pushed_enough.wait(timeout=5.0)
            latest = async_drop.get_latest()
            assert latest is not None
            assert latest.frame_id >= 3
            assert async_drop.stats["captured"] >= 4
            assert async_drop.stats["dropped"] >= 2
        finally:
            allow_exit.set()


def test_frame_recorder_and_replay_all_formats(tmp_path: Path):
    syn = SyntheticInput(
        width=32,
        height=24,
        fps=25.0,
        num_frames=4,
        pattern="checkerboard",
        start_timestamp=500.0,
        timestamp_step=0.04,
    )
    syn.start()
    frames = [syn.read_frame() for _ in range(4)]
    syn.stop()
    assert all(f is not None for f in frames)

    # 1. Directory format (lossless .npy + manifest.json)
    dir_rec_path = tmp_path / "rec_dir"
    with FrameRecorder(dir_rec_path, format="directory") as rec:
        for f in frames:
            rec.write(f)
    assert (dir_rec_path / "manifest.json").is_file()

    with FrameReplay(dir_rec_path) as rep:
        replayed = list(rep.iter_frames())
    assert len(replayed) == 4
    assert replayed[2].frame_id == 2
    assert replayed[2].timestamp == pytest.approx(500.08)
    assert np.array_equal(replayed[2].image, frames[2].image)

    # 2. NPZ format
    npz_path = tmp_path / "rec.npz"
    with FrameRecorder(npz_path, format="npz") as rec:
        for f in frames:
            rec.write(f)
    with FrameReplay(npz_path) as rep:
        replayed_npz = list(rep.iter_frames())
    assert len(replayed_npz) == 4
    assert np.array_equal(replayed_npz[1].image, frames[1].image)

    # 3. Video + sidecar metadata format + realtime speed pacing
    vid_path = tmp_path / "rec.mp4"
    with FrameRecorder(vid_path, format="video", fps=25.0) as rec:
        for f in frames:
            rec.write(f)
    meta = json.loads((tmp_path / "rec.mp4.meta.json").read_text(encoding="utf-8"))
    assert len(meta["frames"]) == 4

    sleeps: list[float] = []
    with FrameReplay(vid_path, realtime=True, speed=2.0, sleeper=sleeps.append) as rep:
        replayed_vid = list(rep.iter_frames())
    assert len(replayed_vid) == 4
    assert [pytest.approx(s, abs=1e-6) for s in sleeps] == [0.02, 0.02, 0.02]


def test_synthetic_patterns_and_vision_facade_integration():
    for pattern in ("moving_box", "gradient", "checkerboard", "solid", "noise"):
        gen = SyntheticInput(width=32, height=24, num_frames=2, pattern=pattern, seed=42)
        frames = list(gen.iter_frames(auto_close=True))
        assert len(frames) == 2
        assert frames[0].image.shape == (24, 32, 3)

    # End-to-end Vision.custom() + Vision.synthetic() without camera hardware
    seen_ids: list[int] = []
    runner_calls: list[tuple[int, ...]] = []

    def _infer(img: np.ndarray) -> dict[str, Any]:
        runner_calls.append(img.shape)
        return {"detected": True, "confidence": [float(img.mean())]}

    with Vision.custom(
        task="synthetic_check",
        config=VisionConfig(),
        infer_fn=_infer,
    ) as vision:
        runner = vision.synthetic(width=32, height=24, num_frames=3, pattern="solid")
        runner.run(display=False)
        assert runner_calls == [(24, 32, 3), (24, 32, 3), (24, 32, 3)]

        # Also verify direct process via SyntheticInput
        with SyntheticInput(width=32, height=24, num_frames=3, pattern="moving_box") as syn:
            for frame in syn.iter_frames():
                res = vision.process(frame)
                assert res["synthetic_check"].detected is True
                seen_ids.append(frame.frame_id)
    assert seen_ids == [0, 1, 2]

    # Verify top-level gestures exports match
    assert gestures.MultiCamera is MultiCamera
    assert gestures.RTSPStream is RTSPStream
    assert gestures.HTTPStream is HTTPStream
    assert gestures.IPCamera is IPCamera
    assert gestures.ScreenCapture is ScreenCapture
    assert gestures.ImageDirectory is ImageDirectory
    assert gestures.BatchVideoProcessor is BatchVideoProcessor
    assert gestures.AsyncFrameCapture is AsyncFrameCapture
    assert gestures.TimestampSynchronizer is TimestampSynchronizer
    assert gestures.DropPolicy is DropPolicy
    assert gestures.ReconnectPolicy is ReconnectPolicy
    assert gestures.FrameRecorder is FrameRecorder
    assert gestures.FrameReplay is FrameReplay
    assert gestures.SyntheticInput is SyntheticInput



# ---------------------------------------------------------------------------
# 6. M1 & M2 Lifecycle, Policies, Camera, Video, Image Edge Cases
# ---------------------------------------------------------------------------


def test_base_input_concurrent_close_reopen_and_slots_fallback():
    class _ReopenableInput(BaseInput):
        def __init__(self) -> None:
            super().__init__()
            self.stop_calls = 0
            self.stop_lock = threading.Lock()
            self.entered = threading.Event()
            self.release = threading.Event()

        def start(self) -> _ReopenableInput:
            self._closed = False
            return self

        def stop(self) -> None:
            with self.stop_lock:
                self.stop_calls += 1
            self.entered.set()
            self.release.wait(timeout=2.0)

        def run(self, process_fn=None, **kwargs) -> None:
            _ = (process_fn, kwargs)

    src = _ReopenableInput()
    src.release.set()
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def _call_close() -> None:
        try:
            barrier.wait(timeout=2.0)
            src.close()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_call_close) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)

    assert not errors
    assert src.stop_calls == 1
    assert src.is_closed is True

    # Reopening resets _closed, allowing subsequent close() to invoke stop() once more
    src.start()
    assert src.is_closed is False
    src.close()
    assert src.stop_calls == 2
    assert src.is_closed is True

    # __slots__ subclass skipping super().__init__() still closes via fallback lock
    class _SlottedInput(BaseInput):
        __slots__ = ("_closed", "stopped")

        def __init__(self) -> None:
            self._closed = False
            self.stopped = False

        def start(self) -> _SlottedInput:
            self._closed = False
            return self

        def stop(self) -> None:
            self.stopped = True

        def run(self, process_fn=None, **kwargs) -> None:
            _ = (process_fn, kwargs)

    slotted = _SlottedInput()
    slotted.close()
    slotted.close()
    assert slotted.stopped is True
    assert slotted.is_closed is True


def test_base_input_iter_frames_max_frames_zero_and_validation():
    class _SpyInput(BaseInput):
        def __init__(self) -> None:
            super().__init__()
            self.start_calls = 0
            self.stop_calls = 0

        def start(self) -> _SpyInput:
            self._closed = False
            self.start_calls += 1
            return self

        def stop(self) -> None:
            self.stop_calls += 1

        def run(self, process_fn=None, **kwargs) -> None:
            _ = (process_fn, kwargs)

    src = _SpyInput()
    for bad in (-1, True, False, 1.5):
        with pytest.raises(ValueError, match="max_frames"):
            src.iter_frames(max_frames=bad)  # type: ignore[arg-type]

    assert list(src.iter_frames(max_frames=0, auto_start=True, auto_close=False)) == []
    assert src.start_calls == 0
    assert src.stop_calls == 0
    assert src.is_closed is False

    assert list(src.iter_frames(max_frames=0, auto_start=True, auto_close=True)) == []
    assert src.start_calls == 0
    assert src.stop_calls == 1
    assert src.is_closed is True


def test_bounded_frame_queue_block_close_get_latest_clear_reopen():
    q = BoundedFrameQueue(max_size=1, drop_policy=DropPolicy.BLOCK)
    f0 = Frame.from_image(np.zeros((2, 2, 3), dtype=np.uint8), frame_id=0)
    f1 = Frame.from_image(np.zeros((2, 2, 3), dtype=np.uint8), frame_id=1)
    assert q.push(f0) is True

    push_started = threading.Event()
    push_results: list[bool] = []

    def _producer() -> None:
        push_started.set()
        push_results.append(q.push(f1, timeout=5.0))

    t = threading.Thread(target=_producer)
    t.start()
    assert push_started.wait(timeout=2.0)
    deadline = time.monotonic() + 2.0
    while q.stats["captured"] < 2:
        assert time.monotonic() < deadline

    q.close()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert push_results == [False]
    assert q.stats == {"captured": 2, "delivered": 0, "dropped": 1, "queued": 1}
    assert q.stats["captured"] == q.stats["delivered"] + q.stats["dropped"] + q.stats["queued"]

    # Pushing after close returns False and leaves stats unchanged
    assert q.push(f1) is False
    assert q.stats == {"captured": 2, "delivered": 0, "dropped": 1, "queued": 1}

    # get_latest(), clear(), reopen()
    q2 = BoundedFrameQueue(max_size=4, drop_policy=DropPolicy.DROP_OLDEST)
    assert q2.get_latest() is None
    for idx in range(3):
        assert q2.push(Frame.from_image(np.zeros((2, 2, 3), dtype=np.uint8), frame_id=idx)) is True
    latest = q2.get_latest()
    assert latest is not None and latest.frame_id == 2
    assert q2.stats == {"captured": 3, "delivered": 1, "dropped": 2, "queued": 0}

    assert q2.push(f0) is True
    assert q2.push(f1) is True
    assert q2.clear() == 2
    assert len(q2) == 0
    assert q2.clear() == 0
    s2 = q2.stats
    assert s2["captured"] == s2["delivered"] + s2["dropped"] + s2["queued"]

    q2.close()
    assert q2.is_closed is True
    q2.reopen()
    assert q2.is_closed is False
    assert q2.push(f0) is True
    popped = q2.pop(timeout=0.1)
    assert popped is not None and popped.frame_id == 0


def test_policies_nan_inf_bool_subnormal_and_coercion():
    subnormal = sys.float_info.min / 2.0

    for bad_dim in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            StreamConfig(width=bad_dim)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            StreamConfig(height=bad_dim)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            StreamConfig(max_queue_size=bad_dim)  # type: ignore[arg-type]

    for bad_fps in (0.0, -5.0, float("nan"), float("inf"), float("-inf"), True, subnormal):
        with pytest.raises(ValueError):
            StreamConfig(fps=bad_fps)  # type: ignore[arg-type]

    coerced = StreamConfig(
        width=np.int64(100),  # type: ignore[arg-type]
        height=50,
        fps=15,
        drop_policy="drop_newest",
    )
    assert coerced.width == 100 and type(coerced.width) is int
    assert coerced.fps == 15.0 and type(coerced.fps) is float
    assert coerced.drop_policy is DropPolicy.DROP_NEWEST

    for bad_attempts in (-1, True, 1.5):
        with pytest.raises(ValueError):
            ReconnectPolicy(max_attempts=bad_attempts)  # type: ignore[arg-type]
    for bad_delay in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            ReconnectPolicy(initial_delay=bad_delay)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ReconnectPolicy(max_delay=bad_delay)  # type: ignore[arg-type]
    for bad_backoff in (0.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            ReconnectPolicy(backoff_factor=bad_backoff)  # type: ignore[arg-type]

    rp = ReconnectPolicy(enabled=True, max_attempts=5, initial_delay=0.1, backoff_factor=2.0, max_delay=3.5)
    assert rp.delay_for_attempt(0) == 0.0
    assert rp.delay_for_attempt(10_000) == 3.5
    assert ReconnectPolicy(enabled=False).delay_for_attempt(1) == 0.0

    for bad_size in (0, -1, True):
        with pytest.raises(ValueError):
            BoundedFrameQueue(max_size=bad_size)  # type: ignore[arg-type]
    q = BoundedFrameQueue(max_size=1)
    f = Frame.from_image(np.zeros((2, 2, 3), dtype=np.uint8))
    for bad_timeout in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            q.push(f, timeout=bad_timeout)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            q.pop(timeout=bad_timeout)  # type: ignore[arg-type]

    for bad_target in (0.0, -1.0, float("nan"), float("inf"), True, subnormal):
        with pytest.raises(ValueError):
            FrameRateLimiter(bad_target)  # type: ignore[arg-type]


def test_frame_rate_limiter_thread_safety_and_clamps(monkeypatch: pytest.MonkeyPatch):
    # Thread safety across 8 concurrent callers
    clock_lock = threading.Lock()
    shared_now = [0.0]

    def _clock() -> float:
        with clock_lock:
            return shared_now[0]

    def _sleeper(dt: float) -> None:
        with clock_lock:
            shared_now[0] += dt

    limiter = FrameRateLimiter(20.0, clock=_clock, sleeper=_sleeper)
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            barrier.wait(timeout=2.0)
            for _ in range(10):
                limiter.wait_if_needed()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)
    assert not errors
    limiter.reset()

    # Negative clock jump clamp
    ticks = iter([10.0, 5.0, 5.0])
    jump_sleeps: list[float] = []
    jump_limiter = FrameRateLimiter(10.0, clock=lambda: next(ticks), sleeper=jump_sleeps.append)
    assert jump_limiter.wait_if_needed() == 0.0
    assert jump_limiter.wait_if_needed() == pytest.approx(0.1, abs=1e-6)
    assert jump_sleeps == [pytest.approx(0.1, abs=1e-6)]

    # Native time.sleep clamp vs explicit custom sleeper
    native_sleeps: list[float] = []
    monkeypatch.setattr("gestures.input.policies.time.sleep", native_sleeps.append)
    native_ticks = iter([0.0, 0.0, 1.0])
    native_limiter = FrameRateLimiter(1e-10, clock=lambda: next(native_ticks))
    assert native_limiter.wait_if_needed() == 0.0
    native_limiter.wait_if_needed()
    assert native_sleeps == [86_400.0 * 30.0]

    custom_sleeps: list[float] = []
    custom_ticks = iter([0.0, 0.0, 1.0])
    custom_limiter = FrameRateLimiter(1e-10, clock=lambda: next(custom_ticks), sleeper=custom_sleeps.append)
    assert custom_limiter.wait_if_needed() == 0.0
    custom_limiter.wait_if_needed()
    assert custom_sleeps == [pytest.approx(1e10)]


def test_normalize_frame_image_validation_aspect_resize_and_flip():
    for bad_img in (
        None,
        np.array(1),
        np.zeros((4,), dtype=np.uint8),
        np.zeros((0, 4, 3), dtype=np.uint8),
        np.zeros((4, 0, 3), dtype=np.uint8),
        np.zeros((0, 0), dtype=np.uint8),
    ):
        with pytest.raises(ValueError):
            normalize_frame_image(bad_img)  # type: ignore[arg-type]

    valid = np.zeros((20, 40, 3), dtype=np.uint8)
    valid[:, 20:] = 200
    for bad_dim in (0, -2, True):
        with pytest.raises(ValueError):
            normalize_frame_image(valid, width=bad_dim)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            normalize_frame_image(valid, height=bad_dim)  # type: ignore[arg-type]

    resized = normalize_frame_image(valid, width=10, flip=True)
    assert resized.shape == (5, 10, 3)
    assert int(resized[0, 0, 0]) == 200
    assert int(resized[0, -1, 0]) == 0


def test_camera_concurrent_read_stop_and_async_interleave(monkeypatch: pytest.MonkeyPatch):
    img = np.full((12, 16, 3), 55, dtype=np.uint8)
    reading_started = threading.Event()
    allow_read_finish = threading.Event()

    class _BlockingCap:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return not self.released

        def set(self, _prop: int, _val: object) -> bool:
            return True

        def read(self):
            reading_started.set()
            allow_read_finish.wait(timeout=5.0)
            return True, img

        def release(self) -> None:
            self.released = True

    cap = _BlockingCap()
    monkeypatch.setattr("gestures.input.camera.cv2.VideoCapture", lambda *_a: cap)
    cam = Camera(0)
    cam.start()

    results: list[Frame | None] = []
    errors: list[BaseException] = []

    def _reader() -> None:
        try:
            results.append(cam.read_frame())
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=_reader)
    t.start()
    assert reading_started.wait(timeout=5.0)
    t_stop = threading.Thread(target=cam.stop)
    t_stop.start()
    allow_read_finish.set()
    t_stop.join(timeout=5.0)
    t.join(timeout=5.0)

    assert not errors
    assert len(results) == 1 and (results[0] is None or isinstance(results[0], Frame))
    assert cap.released is True
    assert cam.cap is None

    # Deterministically verify stop() mid-read during enforce_fps sleeper returns None
    in_sleep = threading.Event()
    allow_sleep_done = threading.Event()
    sleep_ticks = iter([0.0, 0.0, 0.0])

    def _blocking_sleeper(_dt: float) -> None:
        in_sleep.set()
        allow_sleep_done.wait(timeout=2.0)

    monkeypatch.setattr("gestures.input.policies.time.monotonic", lambda: next(sleep_ticks))
    cap_sleep = _FakeCapture(opened=True, frames=[(True, img), (True, img)])
    monkeypatch.setattr("gestures.input.camera.cv2.VideoCapture", lambda *_a: cap_sleep)
    cam_sleep = Camera(0, fps=10.0, enforce_fps=True, sleeper=_blocking_sleeper)
    cam_sleep.start()
    assert cam_sleep.read_frame() is not None
    sleep_results: list[Frame | None] = []
    t_sleep_read = threading.Thread(target=lambda: sleep_results.append(cam_sleep.read_frame()))
    t_sleep_read.start()
    assert in_sleep.wait(timeout=2.0)
    cam_sleep.stop()
    allow_sleep_done.set()
    t_sleep_read.join(timeout=2.0)
    assert sleep_results == [None]
    assert cap_sleep.released is True

    # Also test AsyncFrameCapture(cam) stopping while read() is blocked
    reading_started.clear()
    allow_read_finish.clear()
    cap2 = _BlockingCap()
    monkeypatch.setattr("gestures.input.camera.cv2.VideoCapture", lambda *_a: cap2)
    cam2 = Camera(0)
    async_cap = AsyncFrameCapture(cam2, read_timeout=0.1, auto_close_source=True)
    async_cap.start()
    assert reading_started.wait(timeout=5.0)
    concurrent_out: list[Frame | None] = []
    stop_thread = threading.Thread(target=async_cap.stop)
    concurrent_thread = threading.Thread(target=lambda: concurrent_out.append(cam2.read_frame()))
    stop_thread.start()
    concurrent_thread.start()
    allow_read_finish.set()
    stop_thread.join(timeout=5.0)
    concurrent_thread.join(timeout=5.0)
    assert len(concurrent_out) == 1 and (concurrent_out[0] is None or isinstance(concurrent_out[0], Frame))
    assert cap2.released is True


def test_camera_start_property_error_reconnect_count_atomic_configure_flip_and_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.chdir(tmp_path)

    # 1. apply_capture_properties() error releases cap and leaves cam.cap None
    class _BadPropCap(_FakeCapture):
        def set(self, prop: int, value: object) -> bool:
            raise RuntimeError("prop error")

    bad_cap = _BadPropCap(opened=True)
    monkeypatch.setattr("gestures.input.camera.cv2.VideoCapture", lambda *_a: bad_cap)
    cam_err = Camera(0)
    with pytest.raises(RuntimeError, match="prop error"):
        cam_err.start()
    assert bad_cap.released is True
    assert cam_err.cap is None

    # 2. _attempt_reconnect preserves _frame_count across >=2 failed attempts
    img = np.full((8, 8, 3), 7, dtype=np.uint8)
    attempts = {"n": 0}

    def _reconnect_vc(_id):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return _FakeCapture(opened=True, frames=[(True, img), (True, img), (False, None)])
        if attempts["n"] in (2, 3):
            return _FakeCapture(opened=False)
        return _FakeCapture(opened=True, frames=[(True, img)])

    monkeypatch.setattr("gestures.input.camera.cv2.VideoCapture", _reconnect_vc)
    sleeps: list[float] = []
    cam_rc = Camera(
        0,
        reconnect=ReconnectPolicy(enabled=True, max_attempts=3, initial_delay=0.01),
        sleeper=sleeps.append,
    )
    with cam_rc:
        cam_rc.start()
        f0 = cam_rc.read_frame()
        f1 = cam_rc.read_frame()
        f2 = cam_rc.read_frame()
        assert [f0.frame_id, f1.frame_id, f2.frame_id] == [0, 1, 2]  # type: ignore[union-attr]
        assert cam_rc.reconnect_count == 1
        assert len(sleeps) == 3

    # 3. Atomic configure()
    cam_cfg = Camera(0, width=640, height=480, fps=30.0, enforce_fps=True)
    with pytest.raises(ValueError):
        cam_cfg.configure(width=1280, height=720, fps=float("nan"))
    assert cam_cfg.width == 640
    assert cam_cfg.height == 480
    assert cam_cfg.fps == 30.0
    assert cam_cfg._rate_limiter.target_fps == 30.0

    # 4. StreamConfig.flip in read_frame() and run()
    asym = np.zeros((4, 6, 3), dtype=np.uint8)
    asym[:, 3:] = 255
    monkeypatch.setattr(
        "gestures.input.camera.cv2.VideoCapture",
        lambda *_a: _FakeCapture(opened=True, frames=[(True, asym), (True, asym), (True, asym)]),
    )
    cam_flip = Camera(0, config=StreamConfig(flip=True))
    with cam_flip:
        cam_flip.start()
        flipped = cam_flip.read_frame()
        unflipped = cam_flip.read_frame(flip=False)
        assert flipped is not None and int(flipped.image[0, 0, 0]) == 255 and int(flipped.image[0, -1, 0]) == 0
        assert unflipped is not None and int(unflipped.image[0, 0, 0]) == 0 and int(unflipped.image[0, -1, 0]) == 255

    seen_run_imgs: list[np.ndarray] = []
    monkeypatch.setattr(
        "gestures.input.camera.cv2.VideoCapture",
        lambda *_a: _FakeCapture(opened=True, frames=[(True, asym)]),
    )
    cam_flip_run = Camera(0, config=StreamConfig(flip=True))
    cam_flip_run.run(
        process_fn=lambda f: seen_run_imgs.append(f.image.copy()) or f,
        display=False,
        max_frames=1,
    )
    assert len(seen_run_imgs) == 1
    assert int(seen_run_imgs[0][0, 0, 0]) == 255 and int(seen_run_imgs[0][0, -1, 0]) == 0

    # 5. Scoped _display_active, run() validation, None/empty display output, unopened VideoWriter
    destroyed: list[bool] = []
    imshow_calls: list[str] = []
    wait_calls: list[int] = []
    monkeypatch.setattr("gestures.input.camera.cv2.destroyAllWindows", lambda: destroyed.append(True))
    monkeypatch.setattr("gestures.input.camera.cv2.namedWindow", lambda *_a: None)
    monkeypatch.setattr("gestures.input.camera.cv2.imshow", lambda name, _img: imshow_calls.append(name))

    with pytest.raises(ValueError):
        Camera(0, fps=float("nan"))
    with pytest.raises(ValueError):
        Camera(0).run(max_frames=-1, display=False)
    with pytest.raises(ValueError):
        Camera(0).run(max_frames=True, display=False)  # type: ignore[arg-type]

    monkeypatch.setattr(
        "gestures.input.camera.cv2.VideoCapture",
        lambda *_a: _FakeCapture(opened=True, frames=[(True, img), (True, img)]),
    )
    cam_headless = Camera(0)
    cam_headless.start()
    cam_headless.read_frame()
    cam_headless.stop()
    assert len(destroyed) == 0

    monkeypatch.setattr(
        "gestures.input.camera.cv2.VideoCapture",
        lambda *_a: _FakeCapture(opened=True, frames=[(True, img)]),
    )
    Camera(0).run(display=False, max_frames=1)
    assert len(destroyed) == 0

    keys = iter([ord("q")])
    monkeypatch.setattr("gestures.input.camera.cv2.waitKey", lambda ms: (wait_calls.append(ms) or next(keys)))
    monkeypatch.setattr(
        "gestures.input.camera.cv2.VideoCapture",
        lambda *_a: _FakeCapture(opened=True, frames=[(True, img), (True, img)]),
    )
    Camera(0).run(process_fn=lambda _f: None, display=True, max_frames=2)
    assert imshow_calls == []
    assert wait_calls == [1]
    assert len(destroyed) == 1

    # Empty ndarray return also skips imshow
    keys2 = iter([ord("q")])
    monkeypatch.setattr("gestures.input.camera.cv2.waitKey", lambda ms: (wait_calls.append(ms) or next(keys2)))
    monkeypatch.setattr(
        "gestures.input.camera.cv2.VideoCapture",
        lambda *_a: _FakeCapture(opened=True, frames=[(True, img)]),
    )
    Camera(0).run(process_fn=lambda _f: np.empty((0, 0, 3), dtype=np.uint8), display=True, max_frames=1)
    assert imshow_calls == []
    assert len(destroyed) == 2

    # VideoWriter.isOpened() == False releases writer cleanly
    class _UnopenedWriter:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return False

        def write(self, _frame: Any) -> None:
            raise AssertionError("Should not write to unopened writer")

        def release(self) -> None:
            self.released = True

    unopened_writer = _UnopenedWriter()
    rec_keys = iter([ord("r"), ord("q")])
    monkeypatch.setattr("gestures.input.camera.cv2.VideoWriter", lambda *_a: unopened_writer)
    monkeypatch.setattr("gestures.input.camera.cv2.waitKey", lambda _ms: next(rec_keys))
    monkeypatch.setattr(
        "gestures.input.camera.cv2.VideoCapture",
        lambda *_a: _FakeCapture(opened=True, frames=[(True, img), (True, img)]),
    )
    Camera(0).run(display=True, max_frames=2)
    assert unopened_writer.released is True
    assert len(destroyed) == 3


def test_video_validation_loop_and_scoped_display(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    sample = tmp_path / "sample.mp4"
    v_path = Video(sample)
    assert v_path.filepath == str(sample)

    for bad_path in ("", "   "):
        with pytest.raises(ValueError):
            Video(bad_path)
    with pytest.raises(TypeError):
        Video(123)  # type: ignore[arg-type]

    subnormal = sys.float_info.min / 2.0
    for bad_dim in (0, -1, True):
        with pytest.raises(ValueError):
            Video("x.mp4", width=bad_dim)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Video("x.mp4", height=bad_dim)  # type: ignore[arg-type]
    for bad_fps in (-1.0, float("nan"), float("inf"), subnormal, True):
        with pytest.raises(ValueError):
            Video("x.mp4", max_fps=bad_fps)  # type: ignore[arg-type]

    v_zero_fps = Video("x.mp4", max_fps=0)
    assert v_zero_fps.max_fps == 0.0
    with pytest.raises(ValueError):
        v_zero_fps.run(max_frames=-1, display=False)
    with pytest.raises(ValueError):
        v_zero_fps.run(max_frames=True, display=False)  # type: ignore[arg-type]

    destroyed: list[bool] = []
    imshow_calls: list[Any] = []
    wait_calls: list[int] = []
    monkeypatch.setattr("gestures.input.video.cv2.destroyAllWindows", lambda: destroyed.append(True))
    monkeypatch.setattr("gestures.input.video.cv2.namedWindow", lambda *_a: None)
    monkeypatch.setattr("gestures.input.video.cv2.imshow", lambda *_a: imshow_calls.append(True))
    monkeypatch.setattr("gestures.input.video.cv2.waitKey", lambda ms: (wait_calls.append(ms) or ord("q")))

    img1 = np.full((8, 8, 3), 10, dtype=np.uint8)
    img2 = np.full((8, 8, 3), 20, dtype=np.uint8)

    class _LoopCap:
        def __init__(self) -> None:
            self.seq = [(True, img1), (True, img2), (False, None)]
            self.idx = 0
            self.released = False

        def isOpened(self) -> bool:
            return not self.released

        def set(self, prop: int, val: object) -> bool:
            if prop == cv2.CAP_PROP_POS_FRAMES and val == 0:
                self.idx = 0
            return True

        def read(self):
            if self.idx >= len(self.seq):
                return False, None
            item = self.seq[self.idx]
            self.idx += 1
            return item

        def release(self) -> None:
            self.released = True

    monkeypatch.setattr("gestures.input.video.cv2.VideoCapture", lambda *_a: _LoopCap())
    vid_loop = Video("loop.mp4", loop=True)
    frames = list(vid_loop.iter_frames(max_frames=3, auto_close=True))
    assert [int(f.image[0, 0, 0]) for f in frames] == [10, 20, 10]
    assert len(destroyed) == 0

    monkeypatch.setattr("gestures.input.video.cv2.VideoCapture", lambda *_a: _LoopCap())
    Video("headless.mp4").run(display=False, max_frames=1)
    assert len(destroyed) == 0

    monkeypatch.setattr("gestures.input.video.cv2.VideoCapture", lambda *_a: _LoopCap())
    Video("disp.mp4").run(process_fn=lambda _f: None, display=True, max_frames=2)
    assert imshow_calls == []
    assert len(wait_calls) == 1
    assert len(destroyed) == 1


def test_image_input_validation_resize_and_scoped_display(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    pic = tmp_path / "pic.png"
    cv2.imwrite(str(pic), np.full((24, 32, 3), 77, dtype=np.uint8))

    img_src = Image(pic, width=16, height=12)
    img_src.start()
    assert img_src.frame is not None and img_src.frame.shape == (12, 16, 3)

    destroyed: list[bool] = []
    imshow_calls: list[Any] = []
    wait_calls: list[int] = []
    monkeypatch.setattr("gestures.input.image.cv2.destroyAllWindows", lambda: destroyed.append(True))
    monkeypatch.setattr("gestures.input.image.cv2.namedWindow", lambda *_a: None)
    monkeypatch.setattr("gestures.input.image.cv2.imshow", lambda *_a: imshow_calls.append(True))
    monkeypatch.setattr("gestures.input.image.cv2.waitKey", lambda ms: (wait_calls.append(ms) or 0))

    img_src.stop()
    assert destroyed == []

    for bad_path in ("", "  "):
        with pytest.raises(ValueError):
            Image(bad_path)
    with pytest.raises(TypeError):
        Image(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Image(pic, width=0)
    with pytest.raises(ValueError):
        Image(pic, height=True)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        Image(tmp_path / "missing.png").start()
    corrupt = tmp_path / "bad.png"
    corrupt.write_bytes(b"corrupt")
    with pytest.raises(FileNotFoundError):
        Image(corrupt).start()

    Image(pic).run(display=False)
    assert destroyed == []

    seen: list[int] = []
    Image(pic).run(process_fn=lambda f: seen.append(1) or f, display=False, max_frames=0)
    assert seen == []

    Image(pic).run(process_fn=lambda _f: None, display=True, wait_ms=5)
    assert imshow_calls == []
    assert wait_calls == [5]
    assert len(destroyed) == 1

    with pytest.raises(ValueError):
        Image(pic).run(max_frames=-1, display=False)
    with pytest.raises(ValueError):
        Image(pic).run(wait_ms=-1, display=False)


# ---------------------------------------------------------------------------
# 7. NetworkStream (RTSPStream, HTTPStream, IPCamera) Edge Cases
# ---------------------------------------------------------------------------


def test_network_stream_validation_redaction_and_password_only(caplog: pytest.LogCaptureFixture):
    subnormal = sys.float_info.min / 2.0
    for bad_url in ("", "   ", "rtsp://:554/stream", "http:///path", "rtsp://host:99999/live"):
        with pytest.raises(ValueError):
            NetworkStream(bad_url)

    with pytest.raises(ValueError):
        NetworkStream("rtsp://cam.local/live", allowed_schemes=())
    for bad_fps in (0, -1, float("nan"), float("inf"), subnormal, True):
        with pytest.raises(ValueError):
            NetworkStream("rtsp://cam.local/live", fps=bad_fps)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        NetworkStream("rtsp://cam.local/live", width=0)
    with pytest.raises(ValueError):
        NetworkStream("rtsp://cam.local/live", height=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        NetworkStream("rtsp://cam.local/live", transport="sctp")
    for bad_key in ("X:Bad", "X|Bad", "X\rBad", "X\nBad", ""):
        with pytest.raises(ValueError):
            NetworkStream("rtsp://cam.local/live", headers={bad_key: "val"})
    for bad_val in ("v|1", "v\r1", "v\n1"):
        with pytest.raises(ValueError):
            NetworkStream("rtsp://cam.local/live", headers={"X-Test": bad_val})
    with pytest.raises(ValueError):
        NetworkStream("rtsp://cam.local/live").run(max_frames=-1, display=False)

    pw_only = NetworkStream("rtsp://cam.local:554/live", password="s ecret")
    assert pw_only.effective_url == "rtsp://:s%20ecret@cam.local:554/live"

    # Credential redaction in ValueError, StreamError, warning logs, while on_reconnect gets full URL
    with pytest.raises(ValueError) as scheme_exc:
        NetworkStream("ftp://alice:supersecret@cam.local:554/live")
    assert "alice" not in str(scheme_exc.value)
    assert "supersecret" not in str(scheme_exc.value)
    assert "***:***@cam.local:554" in str(scheme_exc.value)

    secret_url = "rtsp://alice:supersecret@cam.local:554/live"
    bad_start = NetworkStream(secret_url, capture_factory=lambda _u: _FakeCapture(opened=False))
    with pytest.raises(StreamError) as start_exc:
        bad_start.start()
    assert "alice" not in start_exc.value.url and "supersecret" not in start_exc.value.url
    assert "alice" not in str(start_exc.value) and "supersecret" not in str(start_exc.value)
    assert "***:***@cam.local:554" in start_exc.value.url

    img = np.full((8, 8, 3), 12, dtype=np.uint8)
    attempts = {"n": 0}
    reconnected_urls: list[tuple[int, str]] = []

    def _factory(_u: str):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return _FakeCapture(opened=True, frames=[(False, None)])
        if attempts["n"] == 2:
            return _FakeCapture(opened=False)
        return _FakeCapture(opened=True, frames=[(True, img)])

    stream = NetworkStream(
        secret_url,
        reconnect=ReconnectPolicy(enabled=True, max_attempts=2, initial_delay=0.0),
        capture_factory=_factory,
        on_reconnect=lambda n, u: reconnected_urls.append((n, u)),
        sleeper=lambda _d: None,
    )
    with caplog.at_level(logging.WARNING, logger="gestures.input.stream"):
        with stream:
            stream.start()
            frame = stream.read_frame()
            assert frame is not None
    warn_text = "\n".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert "supersecret" not in warn_text and "alice" not in warn_text
    assert "***:***@cam.local:554" in warn_text
    assert reconnected_urls == [(2, secret_url)]


def test_network_stream_reconnect_callbacks_exceptions_and_concurrency():
    img = np.full((8, 8, 3), 33, dtype=np.uint8)

    # 1. cap.read() raising triggers _reconnect(last_error)
    class _RaisingCap(_FakeCapture):
        def read(self):
            raise RuntimeError("socket reset")

    attempts = {"n": 0}
    disconnect_errors: list[Exception | None] = []

    def _err_factory(_u: str):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return _RaisingCap(opened=True)
        return _FakeCapture(opened=True, frames=[(True, img)])

    s_err = NetworkStream(
        "rtsp://cam.local/live",
        reconnect=ReconnectPolicy(enabled=True, max_attempts=2, initial_delay=0.0),
        capture_factory=_err_factory,
        on_disconnect=disconnect_errors.append,
        sleeper=lambda _d: None,
    )
    with s_err:
        s_err.start()
        f = s_err.read_frame()
        assert f is not None and int(f.image[0, 0, 0]) == 33
        assert s_err.reconnect_count == 1
        assert len(disconnect_errors) == 1
        assert isinstance(disconnect_errors[0], RuntimeError) and "socket reset" in str(disconnect_errors[0])

    # 2. on_reconnect raising propagates without retrying again
    factory_calls = {"n": 0}

    def _boom_factory(_u: str):
        factory_calls["n"] += 1
        if factory_calls["n"] == 1:
            return _FakeCapture(opened=True, frames=[(False, None)])
        return _FakeCapture(opened=True, frames=[(True, img)])

    def _boom_cb(_attempt: int, _url: str) -> None:
        raise RuntimeError("callback boom")

    s_boom = NetworkStream(
        "rtsp://cam.local/live",
        reconnect=ReconnectPolicy(enabled=True, max_attempts=3, initial_delay=0.0),
        capture_factory=_boom_factory,
        on_reconnect=_boom_cb,
        sleeper=lambda _d: None,
    )
    with s_boom:
        s_boom.start()
        with pytest.raises(RuntimeError, match="callback boom"):
            s_boom.read_frame()
        assert factory_calls["n"] == 2
        assert s_boom.reconnect_count == 1
        assert s_boom.cap is not None and s_boom.cap.isOpened()

    # 3. _closed skips _on_disconnect, plus concurrent read_frame/stop without AttributeError
    disc_on_close: list[Exception | None] = []
    stream_ref: list[NetworkStream] = []

    class _StopDuringReadCap(_FakeCapture):
        def read(self):
            stream_ref[0].stop()
            return False, None

    bcap = _StopDuringReadCap(opened=True)
    s_close = NetworkStream(
        "rtsp://cam.local/live",
        capture_factory=lambda _u: bcap,
        on_disconnect=disc_on_close.append,
    )
    stream_ref.append(s_close)
    s_close.start()
    assert s_close.read_frame() is None
    assert disc_on_close == []
    assert bcap.released is True

    reading_started = threading.Event()
    allow_return = threading.Event()

    class _BlockingStreamCap:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return not self.released

        def set(self, _p: int, _v: object) -> bool:
            return True

        def read(self):
            reading_started.set()
            allow_return.wait(timeout=5.0)
            return False, None

        def release(self) -> None:
            self.released = True

    bcap2 = _BlockingStreamCap()
    s_conc = NetworkStream(
        "rtsp://cam.local/live",
        reconnect=False,
        capture_factory=lambda _u: bcap2,
    )
    s_conc.start()
    out: list[Frame | None] = []
    errs: list[BaseException] = []

    def _reader() -> None:
        try:
            out.append(s_conc.read_frame())
        except BaseException as exc:
            errs.append(exc)

    t = threading.Thread(target=_reader)
    t.start()
    assert reading_started.wait(timeout=5.0)
    t_stop = threading.Thread(target=s_conc.stop)
    t_stop.start()
    allow_return.set()
    t_stop.join(timeout=5.0)
    t.join(timeout=5.0)
    assert not errs
    assert out == [None]
    assert bcap2.released is True
    assert s_conc.cap is None

    # 4. apply_capture_properties() exception releases cap and leaves stream.cap None
    class _BadSetCap(_FakeCapture):
        def set(self, prop: int, value: object) -> bool:
            raise RuntimeError("bad prop")

    bad_cap = _BadSetCap(opened=True)
    s_bad_prop = NetworkStream("rtsp://cam.local/live", capture_factory=lambda _u: bad_cap)
    with pytest.raises(RuntimeError, match="bad prop"):
        s_bad_prop.start()
    assert bad_cap.released is True
    assert s_bad_prop.cap is None


def test_network_stream_ffmpeg_env_flip_reset_and_scoped_display(monkeypatch: pytest.MonkeyPatch):
    # 1. OPENCV_FFMPEG_CAPTURE_OPTIONS restoration (pre-set, unset, raising, unopened)
    observed_opts: list[str | None] = []
    monkeypatch.setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "probesize;32")
    monkeypatch.setattr(
        "gestures.input.stream.cv2.VideoCapture",
        lambda _u: (observed_opts.append(os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")) or _FakeCapture(opened=True)),
    )
    rtsp = RTSPStream("rtsp://cam.local/live", transport="tcp", headers={"User-Agent": "TestCam"})
    rtsp.start()
    rtsp.stop()
    assert observed_opts == ["probesize;32|rtsp_transport;tcp|headers;User-Agent: TestCam\r\n"]
    assert os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS") == "probesize;32"

    # Originally unset, VideoCapture raises -> env must stay absent
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)

    def _raise_vc(_u: str):
        observed_opts.append(os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS"))
        raise RuntimeError("vc boom")

    monkeypatch.setattr("gestures.input.stream.cv2.VideoCapture", _raise_vc)
    with pytest.raises(RuntimeError, match="vc boom"):
        RTSPStream("rtsp://cam.local/live", transport="udp").start()
    assert "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ
    assert observed_opts[-1] == "rtsp_transport;udp"

    # Originally unset, unopened capture -> StreamError and env stays absent
    monkeypatch.setattr("gestures.input.stream.cv2.VideoCapture", lambda _u: _FakeCapture(opened=False))
    with pytest.raises(StreamError):
        RTSPStream("rtsp://cam.local/live", transport="tcp").start()
    assert "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ

    # 2. StreamConfig.flip, start() resetting _frame_count, scoped _display_active
    asym = np.zeros((4, 6, 3), dtype=np.uint8)
    asym[:, 3:] = 255
    s_flip = NetworkStream(
        "http://cam.local/live",
        config=StreamConfig(flip=True),
        capture_factory=lambda _u: _FakeCapture(opened=True, frames=[(True, asym), (True, asym)]),
    )
    s_flip.start()
    f0 = s_flip.read_frame()
    f1 = s_flip.read_frame(flip=False)
    assert f0 is not None and f0.frame_id == 0 and int(f0.image[0, 0, 0]) == 255
    assert f1 is not None and f1.frame_id == 1 and int(f1.image[0, 0, 0]) == 0
    s_flip.stop()
    s_flip.start()
    f_reset = s_flip.read_frame()
    assert f_reset is not None and f_reset.frame_id == 0
    s_flip.stop()

    destroyed: list[bool] = []
    imshow_calls: list[Any] = []
    wait_calls: list[int] = []
    monkeypatch.setattr("gestures.input.stream.cv2.destroyAllWindows", lambda: destroyed.append(True))
    monkeypatch.setattr("gestures.input.stream.cv2.namedWindow", lambda *_a: None)
    monkeypatch.setattr("gestures.input.stream.cv2.imshow", lambda *_a: imshow_calls.append(True))
    monkeypatch.setattr("gestures.input.stream.cv2.waitKey", lambda ms: (wait_calls.append(ms) or ord("q")))

    s_disp = NetworkStream(
        "http://cam.local/live",
        capture_factory=lambda _u: _FakeCapture(opened=True, frames=[(True, asym), (True, asym)]),
    )
    s_disp.run(display=False, max_frames=1)
    assert destroyed == []

    s_disp.run(process_fn=lambda _f: None, display=True, max_frames=2)
    assert imshow_calls == []
    assert wait_calls == [1]
    assert len(destroyed) == 1


# ---------------------------------------------------------------------------
# 8. TimestampSynchronizer, synchronize_frames, MultiCamera Edge Cases
# ---------------------------------------------------------------------------


def test_timestamp_synchronizer_validation_and_strategies():
    subnormal = sys.float_info.min / 2.0
    img = np.zeros((4, 4, 3), dtype=np.uint8)

    for bad_tol in (-1.0, float("nan"), float("inf"), True, subnormal):
        with pytest.raises(ValueError):
            TimestampSynchronizer(tolerance_ms=bad_tol)  # type: ignore[arg-type]
    for bad_strat in (123, "unknown"):
        with pytest.raises(ValueError):
            TimestampSynchronizer(strategy=bad_strat)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TimestampSynchronizer(max_buffer_per_source=0)
    for bad_off in (float("nan"), float("inf"), True, subnormal):
        with pytest.raises(ValueError):
            TimestampSynchronizer(clock_offsets={"a": bad_off})  # type: ignore[arg-type]

    sync = TimestampSynchronizer(tolerance_ms=30.0, strategy="nearest")
    for bad_ts in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            sync.adjusted_timestamp("a", Frame(image=img, timestamp=bad_ts))  # type: ignore[arg-type]
    sync.push("a", Frame(image=img, timestamp=float("nan")))
    sync.push("a", Frame(image=img, timestamp=float("inf")))
    assert sync.sync(["a"]) is None

    # synchronize_frames validation and extreme skew guard
    with pytest.raises(ValueError):
        synchronize_frames({}, tolerance_ms=float("nan"))
    with pytest.raises(ValueError):
        synchronize_frames({}, clock_offsets={"a": float("inf")})
    assert synchronize_frames({"a": Frame(image=img, timestamp=float("nan"))}) is None
    assert (
        synchronize_frames(
            {"a": Frame(image=img, timestamp=1e308), "b": Frame(image=img, timestamp=-1e308)},
            tolerance_ms=10.0,
        )
        is None
    )

    # "nearest" multi-candidate alignment + duplicate source deduplication
    sync_nearest = TimestampSynchronizer(tolerance_ms=30.0, strategy="nearest")
    sync_nearest.push("cam_a", Frame(image=img, frame_id=0, timestamp=1.00))
    sync_nearest.push("cam_a", Frame(image=img, frame_id=1, timestamp=1.05))
    sync_nearest.push("cam_b", Frame(image=img, frame_id=0, timestamp=1.01))
    sync_nearest.push("cam_b", Frame(image=img, frame_id=1, timestamp=1.10))
    bundle = sync_nearest.sync(["cam_a", "cam_a", "cam_b"])
    assert bundle is not None
    assert bundle.frames["cam_a"].frame_id == 0
    assert bundle.frames["cam_b"].frame_id == 0
    assert bundle.skew_ms == pytest.approx(10.0, abs=1e-6)

    # "latest" strategy
    sync_latest = TimestampSynchronizer(tolerance_ms=25.0, strategy="latest")
    sync_latest.push("a", Frame(image=img, frame_id=0, timestamp=1.00))
    sync_latest.push("a", Frame(image=img, frame_id=1, timestamp=1.05))
    sync_latest.push("b", Frame(image=img, frame_id=0, timestamp=1.00))
    sync_latest.push("b", Frame(image=img, frame_id=1, timestamp=1.06))
    latest_bundle = sync_latest.sync(["a", "b"])
    assert latest_bundle is not None
    assert latest_bundle.frames["a"].frame_id == 1
    assert latest_bundle.frames["b"].frame_id == 1
    assert sync_latest.sync(["a", "b"]) is None  # buffers cleared

    sync_latest.push("a", Frame(image=img, frame_id=2, timestamp=2.00))
    sync_latest.push("b", Frame(image=img, frame_id=2, timestamp=2.10))
    assert sync_latest.sync(["a", "b"]) is None

    # reference_source
    sync_ref = TimestampSynchronizer(tolerance_ms=30.0, strategy="nearest", reference_source="ref")
    sync_ref.push("ref", Frame(image=img, frame_id=0, timestamp=1.00))
    sync_ref.push("other", Frame(image=img, frame_id=0, timestamp=1.01))
    sync_ref.push("other", Frame(image=img, frame_id=1, timestamp=1.02))
    ref_bundle = sync_ref.sync(["ref", "other"])
    assert ref_bundle is not None
    assert ref_bundle.frames["ref"].timestamp == 1.00
    assert ref_bundle.frames["other"].timestamp == 1.01

    sync_ref.clear()
    sync_ref.push("ref", Frame(image=img, frame_id=1, timestamp=2.00))
    sync_ref.push("other", Frame(image=img, frame_id=2, timestamp=1.00))
    sync_ref.push("other", Frame(image=img, frame_id=3, timestamp=1.01))
    assert sync_ref.sync(["ref", "other"]) is None

    # clear_source / remove_source
    sync_ref.clear_source("ref")
    assert "ref" not in sync_ref._buffers
    assert len(sync_ref._buffers["other"]) == 2
    sync_ref.remove_source("other")
    assert "other" not in sync_ref._buffers

    # drop_stale dropped_sources
    drop_sync = TimestampSynchronizer(tolerance_ms=20.0, strategy="drop_stale")
    drop_sync.push("a", Frame(image=img, frame_id=0, timestamp=1.000))
    drop_sync.push("a", Frame(image=img, frame_id=1, timestamp=2.000))
    drop_sync.push("b", Frame(image=img, frame_id=0, timestamp=2.005))
    drop_bundle = drop_sync.sync(["a", "b"])
    assert drop_bundle is not None and drop_bundle.dropped_sources == ("a",)


def test_multi_camera_concurrent_swaps_and_auto_hot_swap():
    class _BlockingStartInput(_ControllableInput):
        def __init__(self, *, camera_id: Any = None) -> None:
            super().__init__([], camera_id=camera_id)
            self.in_start = threading.Event()
            self.allow_start = threading.Event()

        def start(self):
            self.in_start.set()
            self.allow_start.wait(timeout=5.0)
            return super().start()

    # 1. Swap vs stop()
    src0 = _ControllableInput([], camera_id=0)
    blocking_new = _BlockingStartInput(camera_id=1)
    multi1 = MultiCamera({"cam_0": src0}, sync_tolerance_ms=None)
    multi1.start()

    swap_errors: list[BaseException] = []

    def _do_swap() -> None:
        try:
            multi1.swap_camera("cam_0", blocking_new)
        except BaseException as exc:
            swap_errors.append(exc)

    t_swap = threading.Thread(target=_do_swap)
    t_swap.start()
    assert blocking_new.in_start.wait(timeout=5.0)
    t_stop = threading.Thread(target=multi1.stop)
    t_stop.start()
    blocking_new.allow_start.set()
    t_swap.join(timeout=5.0)
    t_stop.join(timeout=5.0)
    assert src0.stopped is True
    assert blocking_new.stopped is True
    assert multi1.is_closed is True
    assert not swap_errors

    # 2. Swap vs remove_source()
    src_r = _ControllableInput([], camera_id=0)
    blocking_r = _BlockingStartInput(camera_id=1)
    multi2 = MultiCamera({"cam_0": src_r}, sync_tolerance_ms=None)
    multi2.start()
    r_outcomes: list[str] = []

    def _swap_r() -> None:
        try:
            multi2.swap_camera("cam_0", blocking_r)
            r_outcomes.append("swapped")
        except KeyError:
            r_outcomes.append("key_error")

    t_s2 = threading.Thread(target=_swap_r)
    t_s2.start()
    assert blocking_r.in_start.wait(timeout=5.0)
    t_rm = threading.Thread(target=lambda: multi2.remove_source("cam_0"))
    t_rm.start()
    blocking_r.allow_start.set()
    t_s2.join(timeout=5.0)
    t_rm.join(timeout=5.0)
    assert r_outcomes in (["swapped"], ["key_error"])
    assert "cam_0" not in multi2.sources
    assert src_r.stopped is True
    assert blocking_r.stopped is True
    multi2.close()

    # 3. Concurrent same-slot swap
    src_base = _ControllableInput([], camera_id=0)
    new_1 = _ControllableInput([], camera_id=1)
    new_2 = _ControllableInput([], camera_id=2)
    multi3 = MultiCamera({"cam_0": src_base}, sync_tolerance_ms=None)
    multi3.start()
    barrier = threading.Barrier(2)

    def _slot_swap(target: BaseInput) -> None:
        barrier.wait(timeout=2.0)
        multi3.swap_camera("cam_0", target)

    ta = threading.Thread(target=_slot_swap, args=(new_1,))
    tb = threading.Thread(target=_slot_swap, args=(new_2,))
    ta.start()
    tb.start()
    ta.join(timeout=5.0)
    tb.join(timeout=5.0)
    winner = multi3.sources["cam_0"]
    loser = new_2 if winner is new_1 else new_1
    assert src_base.stopped is True
    assert loser.stopped is True
    assert winner.stopped is False
    multi3.close()

    # 4. Concurrent _try_auto_hot_swap assigns distinct camera IDs & handles stale failed_source
    src_l = _ControllableInput([], camera_id=0)
    src_r2 = _ControllableInput([], camera_id=1)
    created_ids: list[int] = []

    def _auto_factory(**kwargs):
        cid = kwargs["camera_id"]
        created_ids.append(cid)
        return _ControllableInput([], camera_id=cid)

    multi4 = MultiCamera(
        {"left": src_l, "right": src_r2},
        auto_hot_swap=True,
        fallback_ids=[10, 11],
        device_scanner=lambda: [],
        camera_factory=_auto_factory,
        sync_tolerance_ms=None,
    )
    multi4.start()
    hs_barrier = threading.Barrier(2)
    hs_results: list[BaseInput | None] = []

    def _auto_hs(slot: str, failed: BaseInput) -> None:
        hs_barrier.wait(timeout=2.0)
        hs_results.append(multi4._try_auto_hot_swap(slot, failed_source=failed))

    tl = threading.Thread(target=_auto_hs, args=("left", src_l))
    tr = threading.Thread(target=_auto_hs, args=("right", src_r2))
    tl.start()
    tr.start()
    tl.join(timeout=5.0)
    tr.join(timeout=5.0)
    assert len(hs_results) == 2
    assert {multi4.sources["left"].camera_id, multi4.sources["right"].camera_id} == {10, 11}  # type: ignore[attr-defined]

    # Calling with stale failed_source returns current source without re-swapping
    before_calls = len(created_ids)
    assert multi4._try_auto_hot_swap("left", failed_source=src_l) is multi4.sources["left"]
    assert len(created_ids) == before_calls
    multi4.close()


def test_multi_camera_lifecycle_composites_sync_termination_and_display(
    monkeypatch: pytest.MonkeyPatch,
):
    for bad_w in (0, -1, True):
        with pytest.raises(ValueError):
            MultiCamera([], width=bad_w)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            MultiCamera([], height=bad_w)  # type: ignore[arg-type]
    for bad_fps in (0.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            MultiCamera([], fps=bad_fps)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MultiCamera([]).run(max_frames=-1, display=False)

    # Unstarted read_frames returns {}
    src_ok = _ControllableInput([Frame.from_image(np.zeros((8, 8, 3), dtype=np.uint8))], camera_id=0)
    src_bad = _ControllableInput([], camera_id=1, fail_on_start=True)
    m_unstarted = MultiCamera({"ok": src_ok, "bad": src_bad})
    assert m_unstarted.read_frames() == {}

    # start() rollback closes already-started sources
    with pytest.raises(CameraError):
        m_unstarted.start()
    assert src_ok.stopped is True and src_ok.is_closed is True
    assert m_unstarted.read_frames() == {}

    # Failed start() of coerced Camera in add_source / swap_camera closes newly coerced Camera
    coerced_caps: list[_FakeCapture] = []

    def _bad_coerced_factory(**kwargs):
        cap = _FakeCapture(opened=False)
        coerced_caps.append(cap)
        cam = Camera(camera_id=kwargs["camera_id"])
        return cam

    monkeypatch.setattr("gestures.input.camera.cv2.VideoCapture", lambda *_a: coerced_caps[-1])
    s_live = _ControllableInput([], camera_id=0)
    m_coerce = MultiCamera({"c0": s_live}, camera_factory=_bad_coerced_factory)
    m_coerce.start()
    with pytest.raises(CameraError):
        m_coerce.add_source("c1", 99)
    assert coerced_caps[-1].released is True
    with pytest.raises(CameraError):
        m_coerce.swap_camera("c0", 98)
    assert coerced_caps[-1].released is True
    m_coerce.close()

    # swap_camera and remove_source clear stale frames from synchronizer
    s1 = _ControllableInput(
        [Frame(image=np.zeros((8, 8, 3), dtype=np.uint8), timestamp=1.0)],
        camera_id=0,
    )
    s2 = _ControllableInput([], camera_id=1)
    m_sync_clean = MultiCamera({"a": s1, "b": s2}, sync_tolerance_ms=50.0)
    m_sync_clean.start()
    m_sync_clean.read_frames()
    assert len(m_sync_clean.synchronizer._buffers["a"]) == 1  # type: ignore[union-attr]
    m_sync_clean.swap_camera("a", _ControllableInput([], camera_id=2))
    assert "a" not in m_sync_clean.synchronizer._buffers  # type: ignore[union-attr]
    m_sync_clean.synchronizer.push("b", Frame(image=np.zeros((8, 8, 3), dtype=np.uint8), timestamp=1.0))  # type: ignore[union-attr]
    m_sync_clean.remove_source("b")
    assert "b" not in m_sync_clean.synchronizer._buffers  # type: ignore[union-attr]
    m_sync_clean.close()

    # Composite with mismatched heights/channels/grayscale/BGRA + empty frame skipped
    comp_multi = MultiCamera(
        {
            "a": _ControllableInput([Frame.from_image(np.full((40, 30), 10, dtype=np.uint8))]),
            "b": _ControllableInput([Frame.from_image(np.full((20, 15, 1), 20, dtype=np.uint8))]),
            "c": _ControllableInput([Frame.from_image(np.full((30, 20, 4), 30, dtype=np.uint8))]),
            "d": _ControllableInput([Frame.from_image(np.full((40, 25, 3), 40, dtype=np.uint8))]),
            "e": _ControllableInput([Frame.from_image(np.empty((0, 0, 3), dtype=np.uint8))]),
        },
        sync_tolerance_ms=None,
    )
    with comp_multi:
        comp_multi.start()
        comp = comp_multi.read_frame()
        assert comp is not None
        assert comp.image.shape == (40, 112, 3)
        assert comp.image.dtype == np.uint8

    # read_synced _frame_count increment and dropped_sources with sync_tolerance_ms=None
    img8 = np.zeros((8, 8, 3), dtype=np.uint8)
    m_cnt = MultiCamera(
        {
            "left": _ControllableInput([
                Frame(image=img8, timestamp=1.0),
                Frame(image=img8, timestamp=2.0),
            ]),
            "right": _ControllableInput([
                Frame(image=img8, timestamp=1.01),
                Frame(image=img8, timestamp=2.01),
            ]),
        },
        sync_tolerance_ms=50.0,
    )
    with m_cnt:
        m_cnt.start()
        b0 = m_cnt.read_synced()
        b1 = m_cnt.read_synced()
        assert b0 is not None and b1 is not None
        assert m_cnt._frame_count == 2

    m_unsync = MultiCamera(
        {
            "left": _ControllableInput([Frame(image=img8, timestamp=1.0), Frame(image=img8, timestamp=2.0)]),
            "right": _ControllableInput([Frame(image=img8, timestamp=1.0)]),
        },
        sync_tolerance_ms=None,
    )
    with m_unsync:
        m_unsync.start()
        u0 = m_unsync.read_synced()
        u1 = m_unsync.read_synced()
        assert u0 is not None and u0.frame_id == 0 and u0.dropped_sources == ()
        assert u1 is not None and u1.frame_id == 1 and u1.dropped_sources == ("right",)

    # run(synced=True) termination on EOF and permanent skew
    m_eof = MultiCamera(
        {
            "a": _ControllableInput([Frame(image=img8, timestamp=1.0)]),
            "b": _ControllableInput([Frame(image=img8, timestamp=float(i)) for i in range(1, 51)]),
        },
        sync_tolerance_ms=50.0,
    )
    eof_bundles: list[SyncedFrameBundle] = []
    m_eof.run(process_fn=eof_bundles.append, synced=True, display=False)
    assert len(eof_bundles) == 1

    m_skew = MultiCamera(
        {
            "a": _ControllableInput([Frame(image=img8, timestamp=1.0) for _ in range(50)]),
            "b": _ControllableInput([Frame(image=img8, timestamp=10.0) for _ in range(50)]),
        },
        sync_tolerance_ms=50.0,
    )
    skew_bundles: list[SyncedFrameBundle] = []
    m_skew.run(process_fn=skew_bundles.append, synced=True, display=False)
    assert skew_bundles == []

    # Hot-swap during run(display=True) does not destroy active display window
    cam_destroyed: list[bool] = []
    multi_destroyed: list[bool] = []
    monkeypatch.setattr("gestures.input.camera.cv2.destroyAllWindows", lambda: cam_destroyed.append(True))
    monkeypatch.setattr("gestures.input.camera.cv2.VideoCapture", lambda *_a: _FakeCapture(opened=True, frames=[(True, img8)] * 5))
    monkeypatch.setattr("gestures.input.multi.cv2.destroyAllWindows", lambda: multi_destroyed.append(True))
    monkeypatch.setattr("gestures.input.multi.cv2.namedWindow", lambda *_a: None)
    monkeypatch.setattr("gestures.input.multi.cv2.imshow", lambda *_a: None)
    monkeypatch.setattr("gestures.input.multi.cv2.waitKey", lambda _ms: 0)

    m_hot_disp = MultiCamera([0], sync_tolerance_ms=None)
    destroy_during_swap: list[tuple[int, int]] = []

    def _swap_in_run(payload: dict[str, Frame]) -> np.ndarray:
        if len(destroy_during_swap) == 0:
            m_hot_disp.swap_camera("cam_0", 1)
            destroy_during_swap.append((len(cam_destroyed), len(multi_destroyed)))
        return next(iter(payload.values())).image

    m_hot_disp.run(process_fn=_swap_in_run, display=True, max_frames=3)
    assert destroy_during_swap == [(0, 0)]
    assert len(multi_destroyed) == 1
    assert cam_destroyed == []


# ---------------------------------------------------------------------------
# 9. ScreenCapture, ImageDirectory, BatchVideoProcessor M2 Edge Cases
# ---------------------------------------------------------------------------


def test_screen_capture_lazy_pillow_modes_multimonitor_and_validation(
    monkeypatch: pytest.MonkeyPatch,
):
    from PIL import ImageGrab

    # 1. Lazy PIL.ImageGrab blocking in-process + fresh subprocess import
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['PIL.ImageGrab'] = None; import gestures; assert gestures.ScreenCapture is not None",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    monkeypatch.setitem(sys.modules, "PIL.ImageGrab", None)  # type: ignore[arg-type]
    pil_pkg = sys.modules.get("PIL")
    if pil_pkg is not None:
        monkeypatch.delattr(pil_pkg, "ImageGrab", raising=False)

    custom_sc = ScreenCapture(
        enforce_fps=False,
        grabber=lambda _r: np.zeros((4, 4, 3), dtype=np.uint8),
    )
    with custom_sc:
        custom_sc.start()
        assert custom_sc.read_frame() is not None

    default_sc = ScreenCapture(enforce_fps=False)
    with default_sc:
        default_sc.start()
        with pytest.raises(ScreenCaptureError, match="Pillow"):
            default_sc.read_frame()

    monkeypatch.undo()

    # 2. Multi-monitor all_screens=True with negative coordinates + legacy grabber fallback
    grab_calls: list[tuple[Any, Any]] = []

    def _fake_grab(bbox=None, all_screens=False):
        grab_calls.append((bbox, all_screens))
        return np.zeros((4, 4, 3), dtype=np.uint8)

    monkeypatch.setattr(ImageGrab, "grab", _fake_grab)
    mm_sc = ScreenCapture(region=(-1920, -100, 800, 600), enforce_fps=False)
    with mm_sc:
        mm_sc.start()
        assert mm_sc.read_frame() is not None
    assert grab_calls == [((-1920, -100, -1120, 500), True)]

    legacy_calls: list[Any] = []

    def _legacy_grab(bbox=None):
        legacy_calls.append(bbox)
        return np.zeros((4, 4, 3), dtype=np.uint8)

    monkeypatch.setattr(ImageGrab, "grab", _legacy_grab)
    with ScreenCapture(region=(0, 0, 10, 10), enforce_fps=False) as leg_sc:
        leg_sc.start()
        assert leg_sc.read_frame() is not None
    assert legacy_calls == [(0, 0, 10, 10)]

    # 3. PIL modes, 4-ch BGRA ndarray, nested int list, and ValueError on invalid arrays/dtypes
    p_img = PILImage.new("P", (2, 2), color=0)
    p_img.putpalette([10, 20, 30] * 256)
    mode_inputs: list[tuple[Any, tuple[int, int, int]]] = [
        (PILImage.new("RGB", (2, 2), (10, 20, 30)), (30, 20, 10)),
        (PILImage.new("RGBA", (2, 2), (10, 20, 30, 255)), (30, 20, 10)),
        (PILImage.new("L", (2, 2), 42), (42, 42, 42)),
        (PILImage.new("LA", (2, 2), (42, 255)), (42, 42, 42)),
        (p_img, (30, 20, 10)),
        (np.full((4, 6, 4), [10, 20, 30, 255], dtype=np.uint8), (10, 20, 30)),
        ([[[10, 20, 30], [10, 20, 30]]], (30, 20, 10)),
    ]
    for raw_payload, expected_bgr in mode_inputs:
        sc_mode = ScreenCapture(enforce_fps=False, grabber=lambda _r, p=raw_payload: p)
        with sc_mode:
            sc_mode.start()
            fr = sc_mode.read_frame()
            assert fr is not None
            assert fr.image.dtype == np.uint8
            assert fr.image.shape[2] == 3
            assert tuple(int(c) for c in fr.image[0, 0]) == expected_bgr

    for bad_raw in (
        np.array(1),
        np.zeros((4,), dtype=np.uint8),
        np.zeros((1, 2, 2, 3), dtype=np.uint8),
        np.zeros((0, 4, 3), dtype=np.uint8),
        np.zeros((2, 2, 3), dtype=np.float64),
        np.zeros((2, 2, 3), dtype=np.bool_),
        [[[256, 0, 0]]],
    ):
        sc_bad = ScreenCapture(enforce_fps=False, grabber=lambda _r, b=bad_raw: b)
        with sc_bad:
            sc_bad.start()
            with pytest.raises(ValueError):
                sc_bad.read_frame()

    # 4. Region / fps / width / height / max_frames validation & scoped display
    subnormal = sys.float_info.min / 2.0
    for bad_reg in ("abcd", (0, 0, 10), (0, 0, 0, 10), (0, 0, 10, -1), (True, 0, 10, 10)):
        with pytest.raises(ValueError):
            ScreenCapture(region=bad_reg)  # type: ignore[arg-type]
    for bad_fps in (0, -1, float("nan"), float("inf"), subnormal, True):
        with pytest.raises(ValueError):
            ScreenCapture(fps=bad_fps)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ScreenCapture(width=0)
    with pytest.raises(ValueError):
        ScreenCapture(height=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ScreenCapture().run(max_frames=-1, display=False)

    destroyed: list[bool] = []
    imshow_calls: list[Any] = []
    wait_calls: list[int] = []
    monkeypatch.setattr("gestures.input.screen.cv2.destroyAllWindows", lambda: destroyed.append(True))
    monkeypatch.setattr("gestures.input.screen.cv2.namedWindow", lambda *_a: None)
    monkeypatch.setattr("gestures.input.screen.cv2.imshow", lambda *_a: imshow_calls.append(True))
    monkeypatch.setattr("gestures.input.screen.cv2.waitKey", lambda ms: (wait_calls.append(ms) or ord("q")))

    sc_disp = ScreenCapture(enforce_fps=False, grabber=lambda _r: np.zeros((4, 4, 3), dtype=np.uint8))
    sc_disp.start()
    sc_disp.stop()
    assert destroyed == []
    sc_disp.run(display=False, max_frames=1)
    assert destroyed == []
    sc_disp.run(process_fn=lambda _f: None, display=True, max_frames=2)
    assert imshow_calls == []
    assert wait_calls == [1]
    assert len(destroyed) == 1


def test_image_directory_loop_empty_validation_and_display(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # 1. All-corrupt directory with loop=True, on_error="skip" terminates immediately
    all_bad = tmp_path / "all_bad"
    all_bad.mkdir()
    (all_bad / "bad1.png").write_bytes(b"corrupt")
    (all_bad / "bad2.png").write_bytes(b"corrupt")
    d_bad = ImageDirectory(all_bad, loop=True, on_error="skip")
    assert list(d_bad.iter_frames(auto_close=True)) == []
    d_bad.start()
    assert d_bad.read_frame() is None
    d_bad.stop()

    # Mixed corrupt + valid with loop=True yields from valid repeatedly
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    (mixed / "01_bad.png").write_bytes(b"corrupt")
    cv2.imwrite(str(mixed / "02_ok.png"), np.full((6, 6, 3), 44, dtype=np.uint8))
    (mixed / "03_bad.png").write_bytes(b"corrupt")
    d_mixed = ImageDirectory(mixed, loop=True, on_error="skip")
    looped = list(d_mixed.iter_frames(max_frames=3, auto_close=True))
    assert len(looped) == 3
    assert all(f.source == "image_dir:02_ok.png" for f in looped)

    # 2. Empty dir, nonexistent dir, and validation
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    d_empty = ImageDirectory(empty_dir)
    d_empty.start()
    assert d_empty.files == []
    assert d_empty.read_frame() is None
    d_empty.stop()
    assert d_empty.process_all() == []

    with pytest.raises(FileNotFoundError):
        ImageDirectory(tmp_path / "does_not_exist").start()

    with pytest.raises(ValueError):
        ImageDirectory("")
    with pytest.raises(TypeError):
        ImageDirectory(123)  # type: ignore[arg-type]
    for bad_fps in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ImageDirectory(empty_dir, fps=bad_fps)
    with pytest.raises(ValueError):
        ImageDirectory(empty_dir, width=0)
    with pytest.raises(ValueError):
        ImageDirectory(empty_dir, on_error="ignore")

    # 3. process_all() and run(display=False/True) scoped destroyAllWindows
    destroyed: list[bool] = []
    imshow_calls: list[Any] = []
    wait_calls: list[int] = []
    monkeypatch.setattr("gestures.input.batch.cv2.destroyAllWindows", lambda: destroyed.append(True))
    monkeypatch.setattr("gestures.input.batch.cv2.namedWindow", lambda *_a: None)
    monkeypatch.setattr("gestures.input.batch.cv2.imshow", lambda *_a: imshow_calls.append(True))
    monkeypatch.setattr("gestures.input.batch.cv2.waitKey", lambda ms: (wait_calls.append(ms) or ord("q")))

    ImageDirectory(mixed, on_error="skip").process_all()
    ImageDirectory(mixed, on_error="skip").run(display=False)
    assert destroyed == []

    ImageDirectory(mixed, on_error="skip").run(process_fn=lambda _f: None, display=True)
    assert imshow_calls == []
    assert wait_calls == [1]
    assert len(destroyed) == 1


def test_batch_video_processor_parity_globs_errors_and_iter_videos(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # Create 2 videos with 6 distinct frames each
    vid_dir = tmp_path / "vids"
    vid_dir.mkdir()
    for name, base_val in (("v1.mp4", 10), ("v2.mp4", 100)):
        writer = cv2.VideoWriter(str(vid_dir / name), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (16, 12))
        assert writer.isOpened()
        for idx in range(6):
            writer.write(np.full((12, 16, 3), base_val + idx * 10, dtype=np.uint8))
        writer.release()

    # 1. Parity between process_all() and read_frame() with frame_step=2, max_frames_per_video=2
    bp_proc = BatchVideoProcessor(vid_dir, frame_step=2, max_frames_per_video=2)
    proc_results = bp_proc.process_all(lambda f: int(f.image.mean().round()))
    assert all(isinstance(r, VideoBatchItemResult) for r in proc_results)
    assert [r.frames_processed for r in proc_results] == [2, 2]

    bp_iter = BatchVideoProcessor(vid_dir, frame_step=2, max_frames_per_video=2)
    iter_frames = list(bp_iter.iter_frames(auto_close=True))
    assert len(iter_frames) == 4
    iter_means = [int(f.image.mean().round()) for f in iter_frames]
    assert iter_means == proc_results[0].outputs + proc_results[1].outputs

    # max_frames_per_video=0 invokes video_factory 0 times
    factory_calls: list[str] = []
    bp_zero = BatchVideoProcessor(
        vid_dir,
        max_frames_per_video=0,
        video_factory=lambda p, **_kw: factory_calls.append(p) or _ControllableInput([]),
    )
    bp_zero.start()
    assert bp_zero.read_frame() is None
    bp_zero.stop()
    zero_res = bp_zero.process_all()
    assert [r.frames_processed for r in zero_res] == [0, 0]
    assert factory_calls == []

    # 2. Absolute glob pattern ignoring directory named subdir.mp4/ & recursive non-colliding outputs
    (vid_dir / "subdir.mp4").mkdir()
    bp_glob = BatchVideoProcessor(str(vid_dir / "*.mp4"))
    bp_glob.start()
    assert [p.name for p in bp_glob.files] == ["v1.mp4", "v2.mp4"]
    bp_glob.stop()

    rec_dir = tmp_path / "rec_vids"
    (rec_dir / "sub1").mkdir(parents=True)
    (rec_dir / "sub2").mkdir(parents=True)
    for sub in ("sub1", "sub2"):
        w = cv2.VideoWriter(str(rec_dir / sub / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (16, 12))
        assert w.isOpened()
        w.write(np.full((12, 16, 3), 50, dtype=np.uint8))
        w.release()

    out_dir = tmp_path / "rec_out"
    rec_res = BatchVideoProcessor(rec_dir, recursive=True).process_all(
        output_dir=out_dir, save_annotated=True
    )
    assert len(rec_res) == 2
    out_names = sorted(r.output_path.name for r in rec_res if r.output_path is not None)
    assert out_names == ["clip_1_processed.mp4", "clip_processed.mp4"]
    assert all(r.output_path is not None and r.output_path.is_file() for r in rec_res)

    # 3. Validation
    for bad_src in ("", "   ", [], [""]):
        with pytest.raises(ValueError):
            BatchVideoProcessor(bad_src)
    with pytest.raises(TypeError):
        BatchVideoProcessor(123)  # type: ignore[arg-type]
    for kwargs in (
        {"frame_step": 0},
        {"max_frames_per_video": -1},
        {"max_fps": -1.0},
        {"max_fps": float("nan")},
        {"width": 0},
        {"on_error": "bad"},
    ):
        with pytest.raises(ValueError):
            BatchVideoProcessor(vid_dir, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BatchVideoProcessor(vid_dir).run(max_frames=-1, display=False)

    # 4. Mid-video read_frame() exception under on_error="skip" and "raise"
    img8 = np.zeros((8, 8, 3), dtype=np.uint8)

    class _MidFailVideo(BaseInput):
        def __init__(self) -> None:
            super().__init__()
            self.n = 0
            self.stopped = False

        def start(self):
            self._closed = False
            return self

        def stop(self):
            self._closed = True
            self.stopped = True

        def read_frame(self):
            if self.n == 0:
                self.n += 1
                return Frame.from_image(img8, frame_id=0)
            raise RuntimeError("corrupt packet")

        def run(self, process_fn=None, **kwargs):
            _ = (process_fn, kwargs)

    mid_videos: list[BaseInput] = []

    def _err_vid_factory(path: str, **_kw):
        if "v1" in path:
            v: BaseInput = _MidFailVideo()
        else:
            v = _ControllableInput([Frame.from_image(img8, frame_id=0), Frame.from_image(img8, frame_id=1)])
        mid_videos.append(v)
        return v

    bp_skip = BatchVideoProcessor(
        [vid_dir / "v1.mp4", vid_dir / "v2.mp4"],
        on_error="skip",
        video_factory=_err_vid_factory,
    )
    skip_frames = list(bp_skip.iter_frames(auto_close=True))
    assert len(skip_frames) == 3
    assert mid_videos[0].is_closed is True
    skip_proc = bp_skip.process_all()
    assert skip_proc[0].error == "corrupt packet"
    assert skip_proc[1].frames_processed == 2 and skip_proc[1].error is None

    bp_raise = BatchVideoProcessor(
        [vid_dir / "v1.mp4", vid_dir / "v2.mp4"],
        on_error="raise",
        video_factory=_err_vid_factory,
    )
    with pytest.raises(RuntimeError, match="corrupt packet"):
        list(bp_raise.iter_frames(auto_close=True))
    assert mid_videos[-1].is_closed is True

    # 5. iter_videos() skipping unreadable video and closing yielded video on early break
    yielded_vids: list[BaseInput] = []

    def _iter_factory(path: str, **_kw):
        if "v1" in path:
            return _ControllableInput([], fail_on_start=True)
        v = _ControllableInput([Frame.from_image(img8)])
        yielded_vids.append(v)
        return v

    bp_iv = BatchVideoProcessor(
        [vid_dir / "v1.mp4", vid_dir / "v2.mp4"],
        on_error="skip",
        video_factory=_iter_factory,
    )
    for p, vid in bp_iv.iter_videos():
        assert p.name == "v2.mp4"
        assert not vid.is_closed
        break
    assert len(yielded_vids) == 1 and yielded_vids[0].is_closed is True

    # 6. process_all() VideoWriter.isOpened() failure
    class _BadWriter:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return False

        def write(self, _img: Any) -> None:
            raise AssertionError("Should not write")

        def release(self) -> None:
            self.released = True

    bad_writers: list[_BadWriter] = []
    monkeypatch.setattr(
        "gestures.input.batch.cv2.VideoWriter",
        lambda *_a: (bad_writers.append(_BadWriter()) or bad_writers[-1]),
    )
    with pytest.raises(OSError, match="Failed to open VideoWriter"):
        BatchVideoProcessor([vid_dir / "v1.mp4"], on_error="raise").process_all(
            output_dir=tmp_path / "bad_out1", save_annotated=True
        )
    assert bad_writers[-1].released is True

    skip_writer_res = BatchVideoProcessor([vid_dir / "v1.mp4"], on_error="skip").process_all(
        output_dir=tmp_path / "bad_out2", save_annotated=True
    )
    assert skip_writer_res[0].error is not None and "Failed to open VideoWriter" in skip_writer_res[0].error
    assert bad_writers[-1].released is True


# ---------------------------------------------------------------------------
# 10. AsyncFrameCapture M3 Edge Cases
# ---------------------------------------------------------------------------


def test_async_capture_validation_concurrency_stop_restart_and_errors(
    monkeypatch: pytest.MonkeyPatch,
):
    img = np.full((8, 8, 3), 21, dtype=np.uint8)

    # 1. Validation and unstarted read_frame immediate return
    with pytest.raises(TypeError):
        AsyncFrameCapture("not_base_input")  # type: ignore[arg-type]
    dummy_src = _ControllableInput([])
    for bad_t in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            AsyncFrameCapture(dummy_src, read_timeout=bad_t)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            AsyncFrameCapture(dummy_src, push_timeout=bad_t)  # type: ignore[arg-type]

    unstarted = AsyncFrameCapture(dummy_src, read_timeout=5.0)
    for bad_t in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            unstarted.read_frame(timeout=bad_t)  # type: ignore[arg-type]
    t0 = time.monotonic()
    assert unstarted.read_frame() is None
    assert (time.monotonic() - t0) < 0.2

    # 2. Concurrent start() / stop() / stats
    rep_src = SyntheticInput(width=8, height=8, num_frames=None, pattern="solid")
    conc_cap = AsyncFrameCapture(rep_src, max_queue_size=2, read_timeout=0.05)
    stop_flag = threading.Event()
    stat_errors: list[BaseException] = []
    expected_stat_keys = {"captured", "delivered", "dropped", "queued", "eof", "running", "has_error"}

    def _stat_reader() -> None:
        try:
            for _ in range(100):
                s = conc_cap.stats
                assert set(s.keys()) == expected_stat_keys
                if stop_flag.is_set():
                    break
        except BaseException as exc:
            stat_errors.append(exc)

    st_thread = threading.Thread(target=_stat_reader)
    st_thread.start()
    for _ in range(25):
        conc_cap.start()
        conc_cap.stop()
    stop_flag.set()
    st_thread.join(timeout=5.0)
    assert not stat_errors
    assert conc_cap.stats["running"] is False

    # 3. stop() interrupting blocking source without 2s stall
    class _InterruptibleBlockingInput(BaseInput):
        def __init__(self) -> None:
            super().__init__()
            self.entered = threading.Event()
            self.closed_event = threading.Event()
            self.raise_on_exit = False

        def start(self):
            self._closed = False
            self.entered.clear()
            self.closed_event.clear()
            return self

        def stop(self) -> None:
            self._closed = True
            self.closed_event.set()

        def read_frame(self) -> Frame | None:
            self.entered.set()
            self.closed_event.wait(timeout=5.0)
            if self.raise_on_exit:
                raise RuntimeError("interrupted")
            return None

        def run(self, process_fn=None, **kwargs) -> None:
            _ = (process_fn, kwargs)

    blk_src = _InterruptibleBlockingInput()
    blk_cap = AsyncFrameCapture(blk_src, auto_close_source=True)
    blk_cap.start()
    assert blk_src.entered.wait(timeout=2.0)
    t_stop0 = time.monotonic()
    blk_cap.stop()
    assert (time.monotonic() - t_stop0) < 0.5
    assert blk_cap.stats["running"] is False

    # 4. Restart not inflating dropped + double start/stop/close idempotency
    f_list = [Frame.from_image(img, frame_id=0), Frame.from_image(img, frame_id=1)]
    restart_src = _ControllableInput(f_list)
    rcap = AsyncFrameCapture(restart_src, max_queue_size=4, read_timeout=0.5)
    rcap.start()
    deadline = time.monotonic() + 2.0
    while not rcap.eof:
        assert time.monotonic() < deadline
    assert rcap.stats["captured"] == 2
    rcap.stop()  # leave frames queued before restart

    restart_src._frames = iter(f_list)
    rcap.start()
    assert rcap.stats["dropped"] == 0
    rcap.stop()
    rcap.stop()
    rcap.close()
    rcap.close()
    assert rcap.stats["dropped"] == 0

    # Double start() on an active running capture thread returns self with identical _thread
    active_cap = AsyncFrameCapture(SyntheticInput(width=8, height=8, num_frames=None, pattern="solid"))
    active_cap.start()
    t_first = active_cap._thread
    assert t_first is not None and t_first.is_alive()
    assert active_cap.start() is active_cap
    assert active_cap._thread is t_first
    active_cap.stop()

    # 5. Startup failure rollback & stuck-thread restart guard
    fail_src = _ControllableInput([], fail_on_start=True)
    fail_cap = AsyncFrameCapture(fail_src)
    with pytest.raises(CameraError):
        fail_cap.start()
    assert fail_cap.is_closed is True
    assert fail_cap.stats["running"] is False
    assert fail_cap.read_frame() is None

    for auto_close in (True, False):
        spawn_src = _ControllableInput([])
        spawn_cap = AsyncFrameCapture(spawn_src, auto_close_source=auto_close)
        with monkeypatch.context() as mp:
            mp.setattr("gestures.input.async_capture.threading.Thread.start", lambda _self: (_ for _ in ()).throw(RuntimeError("spawn fail")))
            with pytest.raises(RuntimeError, match="spawn fail"):
                spawn_cap.start()
        assert spawn_cap.is_closed is True
        assert spawn_src.stopped is auto_close

    stuck_src = _InterruptibleBlockingInput()
    stuck_cap = AsyncFrameCapture(stuck_src, auto_close_source=False)
    stuck_cap.start()
    assert stuck_src.entered.wait(timeout=2.0)
    old_thread = stuck_cap._thread
    assert old_thread is not None
    try:
        monkeypatch.setattr(old_thread, "join", lambda timeout=None: None)
        stuck_cap.stop()
        with pytest.raises(RuntimeError, match="Previous capture thread is still running"):
            stuck_cap.start()
    finally:
        stuck_src.closed_event.set()
        threading.Thread.join(old_thread, timeout=2.0)

    # 6. Producer exception propagation (read_frame, get_latest, shutdown suppression)
    class _ExplodingInput(BaseInput):
        def __init__(self, *, yield_first: bool) -> None:
            super().__init__()
            self.yield_first = yield_first
            self.count = 0

        def start(self):
            self._closed = False
            self.count = 0
            return self

        def stop(self) -> None:
            self._closed = True

        def read_frame(self) -> Frame | None:
            if self.yield_first and self.count == 0:
                self.count += 1
                return Frame.from_image(img, frame_id=0)
            raise ValueError("sensor failure")

        def run(self, process_fn=None, **kwargs) -> None:
            _ = (process_fn, kwargs)

    exp_cap_a = AsyncFrameCapture(_ExplodingInput(yield_first=True), read_timeout=0.5)
    with exp_cap_a:
        exp_cap_a.start()
        first = exp_cap_a.read_frame()
        assert first is not None and first.frame_id == 0
        with pytest.raises(RuntimeError, match="sensor failure") as exc_info:
            exp_cap_a.read_frame()
        assert isinstance(exc_info.value.__cause__, ValueError)
        assert isinstance(exp_cap_a.error, ValueError)
        assert exp_cap_a.stats["has_error"] is True

    exp_cap_b = AsyncFrameCapture(_ExplodingInput(yield_first=False), read_timeout=0.5)
    with exp_cap_b:
        exp_cap_b.start()
        deadline = time.monotonic() + 2.0
        while not exp_cap_b.eof:
            assert time.monotonic() < deadline
        with pytest.raises(RuntimeError, match="sensor failure"):
            exp_cap_b.get_latest()

    suppressed_src = _InterruptibleBlockingInput()
    suppressed_src.raise_on_exit = True
    suppressed_cap = AsyncFrameCapture(suppressed_src, auto_close_source=True)
    suppressed_cap.start()
    assert suppressed_src.entered.wait(timeout=2.0)
    suppressed_cap.stop()
    assert suppressed_cap.error is None
    assert suppressed_cap.stats["has_error"] is False

    # 7. DROP_NEWEST, auto_close_source=False, stop() while blocked on DropPolicy.BLOCK
    dn_src = _ControllableInput([Frame.from_image(img, frame_id=i) for i in range(4)])
    dn_cap = AsyncFrameCapture(dn_src, max_queue_size=2, drop_policy=DropPolicy.DROP_NEWEST, read_timeout=0.5)
    with dn_cap:
        dn_cap.start()
        deadline = time.monotonic() + 2.0
        while not dn_cap.eof:
            assert time.monotonic() < deadline
        popped_ids = [dn_cap.read_frame().frame_id, dn_cap.read_frame().frame_id]  # type: ignore[union-attr]
        assert popped_ids == [0, 1]
        assert dn_cap.stats["dropped"] == 2

    keep_src = _ControllableInput([Frame.from_image(img, frame_id=0)])
    with AsyncFrameCapture(keep_src, auto_close_source=False, read_timeout=0.5) as keep_cap:
        keep_cap.start()
        assert keep_cap.read_frame() is not None
    assert keep_src.stopped is False and not keep_src.is_closed

    second_read = threading.Event()
    allow_third = threading.Event()

    class _BlockPushSource(BaseInput):
        def __init__(self) -> None:
            super().__init__()
            self.n = 0

        def start(self):
            self._closed = False
            self.n = 0
            return self

        def stop(self) -> None:
            self._closed = True
            allow_third.set()

        def read_frame(self) -> Frame | None:
            idx = self.n
            self.n += 1
            if idx == 1:
                second_read.set()
            elif idx >= 2:
                allow_third.wait(timeout=5.0)
                return None
            return Frame.from_image(img, frame_id=idx)

        def run(self, process_fn=None, **kwargs) -> None:
            _ = (process_fn, kwargs)

    bp_cap = AsyncFrameCapture(
        _BlockPushSource(),
        max_queue_size=1,
        drop_policy=DropPolicy.BLOCK,
        push_timeout=None,
    )
    bp_cap.start()
    assert second_read.wait(timeout=2.0)
    deadline = time.monotonic() + 2.0
    while bp_cap.stats["captured"] < 2:
        assert time.monotonic() < deadline
    t_blk0 = time.monotonic()
    bp_cap.stop()
    assert (time.monotonic() - t_blk0) < 0.5
    assert bp_cap.stats["running"] is False

    # 8. run(latest_only=True), read_timeout=0 non-spinning, run(display=True/False), max_frames=-1
    first_seen = threading.Event()
    pushed_5 = threading.Event()

    class _LatestRunSource(BaseInput):
        def __init__(self) -> None:
            super().__init__()
            self.idx = 0

        def start(self):
            self._closed = False
            self.idx = 0
            return self

        def stop(self) -> None:
            self._closed = True
            first_seen.set()
            pushed_5.set()

        def read_frame(self) -> Frame | None:
            if self.idx == 1:
                first_seen.wait(timeout=2.0)
            if self.idx >= 5:
                pushed_5.set()
                return None
            f = Frame.from_image(img, frame_id=self.idx)
            self.idx += 1
            return f

        def run(self, process_fn=None, **kwargs) -> None:
            _ = (process_fn, kwargs)

    seen_latest: list[int] = []
    l_cap = AsyncFrameCapture(
        _LatestRunSource(),
        max_queue_size=1,
        drop_policy=DropPolicy.DROP_OLDEST,
        read_timeout=0.5,
    )

    def _l_process(f: Frame) -> None:
        seen_latest.append(f.frame_id)
        if f.frame_id == 0:
            first_seen.set()
            assert pushed_5.wait(timeout=2.0)

    l_cap.run(process_fn=_l_process, latest_only=True, display=False)
    assert seen_latest[0] == 0 and seen_latest[-1] == 4
    assert len(seen_latest) < 5

    # read_timeout=0 non-spinning
    allow_one = threading.Event()

    class _DelayedOneInput(BaseInput):
        def __init__(self) -> None:
            super().__init__()
            self.sent = False

        def start(self):
            self._closed = False
            self.sent = False
            return self

        def stop(self) -> None:
            self._closed = True
            allow_one.set()

        def read_frame(self) -> Frame | None:
            if self.sent:
                return None
            allow_one.wait(timeout=2.0)
            self.sent = True
            return Frame.from_image(img, frame_id=0)

        def run(self, process_fn=None, **kwargs) -> None:
            _ = (process_fn, kwargs)

    spin_cap = AsyncFrameCapture(_DelayedOneInput(), read_timeout=0.0)
    orig_wait = spin_cap._stop_event.wait
    wait_timeouts: list[float | None] = []

    def _spy_wait(timeout: float | None = None) -> bool:
        wait_timeouts.append(timeout)
        allow_one.set()
        return orig_wait(timeout)

    monkeypatch.setattr(spin_cap._stop_event, "wait", _spy_wait)
    spin_seen: list[int] = []
    spin_cap.run(process_fn=lambda f: spin_seen.append(f.frame_id), display=False)
    assert spin_seen == [0]
    assert len(wait_timeouts) >= 1 and wait_timeouts[0] == 0.001

    # Display gating & max_frames validation
    destroyed: list[bool] = []
    imshow_calls: list[Any] = []
    monkeypatch.setattr("gestures.input.async_capture.cv2.destroyAllWindows", lambda: destroyed.append(True))
    monkeypatch.setattr("gestures.input.async_capture.cv2.namedWindow", lambda *_a: None)
    monkeypatch.setattr("gestures.input.async_capture.cv2.imshow", lambda *_a: imshow_calls.append(True))
    monkeypatch.setattr("gestures.input.async_capture.cv2.waitKey", lambda _ms: ord("q"))

    disp_cap = AsyncFrameCapture(SyntheticInput(width=8, height=8, num_frames=2))
    with pytest.raises(ValueError):
        disp_cap.run(max_frames=-1, display=False)
    disp_cap.run(display=False, max_frames=1)
    assert destroyed == []
    disp_cap.run(display=True, max_frames=2)
    assert len(imshow_calls) == 1
    assert len(destroyed) == 1


def test_async_capture_run_stop_breaks_immediately_while_eof_drains_all():
    img = np.full((8, 8, 3), 33, dtype=np.uint8)

    # 1. Explicit stop() inside process_fn must break immediately without draining remaining buffered frames
    for use_latest in (False, True):
        first_seen = threading.Event()
        buffered_four = threading.Event()
        release_producer = threading.Event()

        class _BufferedSource(BaseInput):
            def __init__(self) -> None:
                super().__init__()
                self.idx = 0

            def start(self):
                self._closed = False
                self.idx = 0
                return self

            def stop(self) -> None:
                self._closed = True
                first_seen.set()
                release_producer.set()

            def read_frame(self) -> Frame | None:
                cur = self.idx
                self.idx += 1
                if cur == 1:
                    first_seen.wait(timeout=2.0)
                if cur == 4:
                    buffered_four.set()
                    release_producer.wait(timeout=5.0)
                    return None
                return Frame.from_image(img, frame_id=cur)

            def run(self, process_fn=None, **kwargs) -> None:
                _ = (process_fn, kwargs)

        cap = AsyncFrameCapture(
            _BufferedSource(),
            max_queue_size=4,
            drop_policy=DropPolicy.DROP_OLDEST,
            read_timeout=0.5,
        )
        seen_on_stop: list[int] = []

        def _stop_on_first(frame: Frame) -> None:
            seen_on_stop.append(frame.frame_id)
            first_seen.set()
            assert buffered_four.wait(timeout=2.0)
            cap.stop()

        cap.run(process_fn=_stop_on_first, latest_only=use_latest, display=False)
        assert seen_on_stop == [0]
        assert cap.is_closed is True
        assert cap.stats["running"] is False

    # 2. Producer EOF (stop() NOT called) must still drain all remaining buffered frames
    eof_returned = threading.Event()

    class _FiniteEofSource(BaseInput):
        def __init__(self) -> None:
            super().__init__()
            self.idx = 0

        def start(self):
            self._closed = False
            self.idx = 0
            return self

        def stop(self) -> None:
            self._closed = True

        def read_frame(self) -> Frame | None:
            cur = self.idx
            self.idx += 1
            if cur >= 4:
                eof_returned.set()
                return None
            return Frame.from_image(img, frame_id=cur)

        def run(self, process_fn=None, **kwargs) -> None:
            _ = (process_fn, kwargs)

    eof_cap = AsyncFrameCapture(
        _FiniteEofSource(),
        max_queue_size=8,
        drop_policy=DropPolicy.DROP_OLDEST,
        read_timeout=0.5,
    )
    seen_eof: list[int] = []

    def _drain_after_eof(frame: Frame) -> None:
        if frame.frame_id == 0:
            assert eof_returned.wait(timeout=2.0)
            deadline = time.monotonic() + 2.0
            while not eof_cap.eof:
                assert time.monotonic() < deadline
        seen_eof.append(frame.frame_id)

    eof_cap.run(process_fn=_drain_after_eof, latest_only=False, display=False)
    assert seen_eof == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# 11. FrameRecorder & FrameReplay M3 Edge Cases
# ---------------------------------------------------------------------------


def test_frame_recorder_validation_write_errors_and_concurrency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    subnormal = sys.float_info.min / 2.0

    # 1. Validation
    for bad_fps in (0, -1, float("nan"), float("inf"), True, subnormal):
        with pytest.raises(ValueError):
            FrameRecorder(tmp_path / "r", fps=bad_fps)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FrameRecorder(tmp_path / "r", format="unknown")
    for bad_auto in (tmp_path / "r.tar", tmp_path / "r.png"):
        with pytest.raises(ValueError):
            FrameRecorder(bad_auto, format="auto")
    with pytest.raises(ValueError):
        FrameRecorder(tmp_path / "r", image_format="jpeg")
    for bad_codec in ("mp4", "mp4va", "m\u00e9pg", 123):
        with pytest.raises(ValueError):
            FrameRecorder(tmp_path / "r.mp4", format="video", codec=bad_codec)  # type: ignore[arg-type]
    for bad_out in ("", "  ", None):
        with pytest.raises(ValueError):
            FrameRecorder(bad_out)  # type: ignore[arg-type]

    rec_alias = FrameRecorder(tmp_path / "frames_alias", format="frames")
    assert rec_alias.format == "directory"
    rec_alias.close()

    for bad_spd in (0, -1, float("nan"), float("inf"), True, subnormal):
        with pytest.raises(ValueError):
            FrameReplay(tmp_path / "frames_alias", speed=bad_spd)  # type: ignore[arg-type]
    for bad_in in ("", "  ", None):
        with pytest.raises(ValueError):
            FrameReplay(bad_in)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        FrameReplay(tmp_path / "missing_rec").start()
    empty_rec_dir = tmp_path / "no_manifest"
    empty_rec_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        FrameReplay(empty_rec_dir).start()

    # 2. write(np.ndarray) / write(Frame), error guards, write-after-close
    rec_w = FrameRecorder(tmp_path / "w_test", format="directory")
    written = rec_w.write(np.zeros((8, 8, 3), dtype=np.uint8))
    assert written.source == "recorded" and written.frame_id == 0
    for bad_payload in (
        None,
        Frame(image=None),
        np.zeros((4,), dtype=np.uint8),
        np.zeros((0, 4, 3), dtype=np.uint8),
    ):
        with pytest.raises(ValueError):
            rec_w.write(bad_payload)  # type: ignore[arg-type]
    rec_w.close()
    rec_w.close()  # idempotent
    with pytest.raises(RuntimeError):
        rec_w.write(np.zeros((8, 8, 3), dtype=np.uint8))

    # 3. Concurrent write() across all 3 formats & concurrent write() + close()
    for fmt, suffix in (("directory", "cdir"), ("npz", "c.npz"), ("video", "c.mp4")):
        rec_c = FrameRecorder(tmp_path / suffix, format=fmt)
        barrier = threading.Barrier(4)
        errs: list[BaseException] = []

        def _write_worker(tid: int) -> None:
            try:
                barrier.wait(timeout=2.0)
                for j in range(10):
                    rec_c.write(np.full((16, 16, 3), tid * 10 + j, dtype=np.uint8))
            except BaseException as exc:
                errs.append(exc)

        workers = [threading.Thread(target=_write_worker, args=(i,)) for i in range(4)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=5.0)
        assert not errs
        out_p = rec_c.close()
        with FrameReplay(out_p) as rep:
            replayed = list(rep.iter_frames())
            assert len(replayed) == 40
            assert [f.frame_id for f in replayed] == list(range(40))

    rec_race = FrameRecorder(tmp_path / "race_dir", format="directory")
    race_barrier = threading.Barrier(5)
    race_outcomes: list[str] = []
    race_lock = threading.Lock()

    def _race_writer() -> None:
        race_barrier.wait(timeout=2.0)
        for _ in range(5):
            try:
                rec_race.write(np.zeros((8, 8, 3), dtype=np.uint8))
                with race_lock:
                    race_outcomes.append("ok")
            except RuntimeError as exc:
                assert "closed FrameRecorder" in str(exc)
                with race_lock:
                    race_outcomes.append("closed")

    def _race_closer() -> None:
        race_barrier.wait(timeout=2.0)
        rec_race.close()

    r_threads = [threading.Thread(target=_race_writer) for _ in range(4)] + [threading.Thread(target=_race_closer)]
    for t in r_threads:
        t.start()
    for t in r_threads:
        t.join(timeout=5.0)
    assert len(race_outcomes) == 20
    with FrameReplay(tmp_path / "race_dir") as rep_race:
        assert len(list(rep_race.iter_frames())) == rec_race.frame_count

    # 4. VideoWriter validation, channel normalization, dim mismatch, isOpened() failure
    rec_vid = FrameRecorder(tmp_path / "vid_norm.mp4", format="video")
    for bad_arr in (
        np.zeros((8, 8, 3), dtype=np.float32),
        np.zeros((8, 8, 3), dtype=np.uint16),
        np.zeros((8, 8, 2), dtype=np.uint8),
        np.zeros((1, 8, 8, 3), dtype=np.uint8),
    ):
        with pytest.raises(ValueError):
            rec_vid.write(bad_arr)
    rec_vid.write(np.zeros((8, 8), dtype=np.uint8))
    rec_vid.write(np.zeros((8, 8, 1), dtype=np.uint8))
    rec_vid.write(np.zeros((8, 8, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="do not match initial dimensions"):
        rec_vid.write(np.zeros((12, 8, 3), dtype=np.uint8))
    rec_vid.close()

    class _UnopenedRecWriter:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            self.released = True

    uw = _UnopenedRecWriter()
    with monkeypatch.context() as mp:
        mp.setattr("gestures.input.recording.cv2.VideoWriter", lambda *_a: uw)
        rec_uw = FrameRecorder(tmp_path / "uw.mp4", format="video")
        with pytest.raises(OSError, match="Failed to open VideoWriter"):
            rec_uw.write(np.zeros((8, 8, 3), dtype=np.uint8))
        assert uw.released is True
        rec_uw.close()

    # 5. image_format="png"
    png_dir = tmp_path / "png_rec"
    rec_png = FrameRecorder(png_dir, format="directory", image_format="png")
    for bad_png in (np.zeros((8, 8, 3), dtype=np.float32), np.zeros((8, 8, 2), dtype=np.uint8)):
        with pytest.raises(ValueError):
            rec_png.write(bad_png)
    exact_bgr = np.full((8, 8, 3), [10, 20, 30], dtype=np.uint8)
    rec_png.write(exact_bgr)
    rec_png.write(np.full((8, 8), 42, dtype=np.uint8))
    rec_png.write(np.full((8, 8, 4), 99, dtype=np.uint8))
    rec_png.write(np.full((8, 8, 3), 500, dtype=np.uint16))
    rec_png.close()
    with FrameReplay(png_dir) as rep_png:
        png_frames = list(rep_png.iter_frames())
    assert len(png_frames) == 4
    assert np.array_equal(png_frames[0].image, exact_bgr)
    assert all(f.image.shape == (8, 8, 3) and f.image.dtype == np.uint8 for f in png_frames)

    # .npy and .npz preserve uint16 and 4 channels identically
    u16_4ch = np.full((6, 6, 4), 1234, dtype=np.uint16)
    with FrameRecorder(tmp_path / "u16_dir", format="directory", image_format="npy") as r_npy:
        r_npy.write(u16_4ch)
    with FrameReplay(tmp_path / "u16_dir") as rep_npy:
        got_npy = list(rep_npy.iter_frames())[0]
        assert got_npy.image.dtype == np.uint16 and np.array_equal(got_npy.image, u16_4ch)

    with FrameRecorder(tmp_path / "u16.npz", format="npz") as r_npz:
        r_npz.write(u16_4ch)
    with FrameReplay(tmp_path / "u16.npz") as rep_npz:
        got_npz = list(rep_npz.iter_frames())[0]
        assert got_npz.image.dtype == np.uint16 and np.array_equal(got_npz.image, u16_4ch)


def test_frame_replay_empty_corrupt_plain_mp4_loop_and_display(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # 1. 0-frame recordings across all 3 formats (including loop=True)
    for fmt, name in (("directory", "empty_dir"), ("npz", "empty.npz"), ("video", "empty.mp4")):
        rec = FrameRecorder(tmp_path / name, format=fmt)
        rec.close()
        with FrameReplay(tmp_path / name, loop=True) as rep:
            assert list(rep.iter_frames()) == []

    # 2. Corrupt .npz manifest_json closes NpzFile; corrupt .meta.json releases VideoCapture
    bad_json_npz = tmp_path / "bad_json.npz"
    np.savez_compressed(bad_json_npz, manifest_json=np.array("{bad-json"))
    missing_key_npz = tmp_path / "missing_key.npz"
    np.savez_compressed(missing_key_npz, other=np.array([1]))

    npz_closed: list[bool] = []
    real_np_load = np.load

    def _spy_np_load(*args, **kwargs):
        archive = real_np_load(*args, **kwargs)
        orig_close = archive.close

        def _close():
            npz_closed.append(True)
            return orig_close()

        monkeypatch.setattr(archive, "close", _close)
        return archive

    with monkeypatch.context() as mp:
        mp.setattr("gestures.input.recording.np.load", _spy_np_load)
        with pytest.raises(json.JSONDecodeError):
            FrameReplay(bad_json_npz).start()
        with pytest.raises(KeyError):
            FrameReplay(missing_key_npz).start()
    assert npz_closed == [True, True]

    valid_mp4 = tmp_path / "corrupt_meta.mp4"
    w = cv2.VideoWriter(str(valid_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (16, 12))
    assert w.isOpened()
    w.write(np.zeros((12, 16, 3), dtype=np.uint8))
    w.release()
    Path(f"{valid_mp4}.meta.json").write_text("{bad-meta", encoding="utf-8")

    cap_released: list[bool] = []
    real_vc = cv2.VideoCapture

    def _spy_vc(*args, **kwargs):
        cap = real_vc(*args, **kwargs)

        class _CapProxy:
            def isOpened(self) -> bool:
                return cap.isOpened()

            def get(self, prop: int):
                return cap.get(prop)

            def read(self):
                return cap.read()

            def set(self, prop: int, val: object):
                return cap.set(prop, val)

            def release(self) -> None:
                cap_released.append(True)
                cap.release()

        return _CapProxy()

    with monkeypatch.context() as mp:
        mp.setattr("gestures.input.recording.cv2.VideoCapture", _spy_vc)
        with pytest.raises(json.JSONDecodeError):
            FrameReplay(valid_mp4).start()
    assert cap_released == [True]

    # 3. Plain .mp4 replay without .meta.json pacing by CAP_PROP_FPS + NaN/0.0 fallback to 30.0
    plain_mp4 = tmp_path / "plain.mp4"
    pw = cv2.VideoWriter(str(plain_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (16, 12))
    assert pw.isOpened()
    for _ in range(4):
        pw.write(np.full((12, 16, 3), 80, dtype=np.uint8))
    pw.release()

    plain_sleeps: list[float] = []
    with FrameReplay(plain_mp4, realtime=True, speed=2.0, sleeper=plain_sleeps.append) as rep_plain:
        assert len(list(rep_plain.iter_frames())) == 4
    assert len(plain_sleeps) == 3
    assert all(s == pytest.approx(0.025, abs=1e-3) for s in plain_sleeps)

    for bad_prop_fps in (float("nan"), 0.0):
        img8 = np.zeros((8, 8, 3), dtype=np.uint8)

        class _NaNFpsCap(_FakeCapture):
            def get(self, _prop: int) -> float:
                return bad_prop_fps

        with monkeypatch.context() as mp:
            mp.setattr(
                "gestures.input.recording.cv2.VideoCapture",
                lambda *_a: _NaNFpsCap(opened=True, frames=[(True, img8), (True, img8)]),
            )
            fb_sleeps: list[float] = []
            with FrameReplay(plain_mp4, realtime=True, speed=1.0, sleeper=fb_sleeps.append) as rep_fb:
                assert len(list(rep_fb.iter_frames())) == 2
            assert fb_sleeps == [pytest.approx(1.0 / 30.0, abs=1e-6)]

    # 4. loop=True across all 3 formats with wraparound sleep
    syn2 = SyntheticInput(width=16, height=12, fps=25.0, num_frames=2, start_timestamp=10.0, timestamp_step=0.04)
    syn2.start()
    two_frames = [syn2.read_frame(), syn2.read_frame()]
    syn2.stop()
    for fmt, name in (("directory", "loop_dir"), ("npz", "loop.npz"), ("video", "loop.mp4")):
        p = tmp_path / name
        with FrameRecorder(p, format=fmt, fps=25.0) as rec:
            for fr in two_frames:
                assert fr is not None
                rec.write(fr)
        loop_sleeps: list[float] = []
        with FrameReplay(p, loop=True, realtime=True, speed=2.0, sleeper=loop_sleeps.append) as rep_l:
            got = list(rep_l.iter_frames(max_frames=4, auto_close=True))
        assert [f.frame_id for f in got] == [0, 1, 0, 1]
        assert [pytest.approx(s, abs=1e-3) for s in loop_sleeps] == [0.02, 0.02, 0.02]

    # 5. FrameReplay.run(display=False/True) and max_frames validation
    destroyed: list[bool] = []
    imshow_calls: list[Any] = []
    monkeypatch.setattr("gestures.input.recording.cv2.destroyAllWindows", lambda: destroyed.append(True))
    monkeypatch.setattr("gestures.input.recording.cv2.namedWindow", lambda *_a: None)
    monkeypatch.setattr("gestures.input.recording.cv2.imshow", lambda *_a: imshow_calls.append(True))
    monkeypatch.setattr("gestures.input.recording.cv2.waitKey", lambda _ms: ord("q"))

    dir_path = tmp_path / "loop_dir"
    with pytest.raises(ValueError):
        FrameReplay(dir_path).run(max_frames=-1, display=False)
    seen_run: list[int] = []
    FrameReplay(dir_path).run(process_fn=lambda f: seen_run.append(f.frame_id), display=False, max_frames=2)
    assert seen_run == [0, 1]
    assert destroyed == []

    FrameReplay(dir_path).run(display=True, max_frames=2)
    assert len(imshow_calls) == 1
    assert len(destroyed) == 1


def test_frame_recorder_rejects_non_finite_and_bool_timestamps(tmp_path: Path):
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    bad_timestamps: tuple[Any, ...] = (
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "1.0",
        None,
    )

    for fmt, name in (("directory", "bad_ts_dir"), ("npz", "bad_ts.npz"), ("video", "bad_ts.mp4")):
        target = tmp_path / name
        rec = FrameRecorder(target, format=fmt)
        for bad_ts in bad_timestamps:
            with pytest.raises(ValueError, match="timestamp"):
                rec.write(Frame(image=img, frame_id=0, timestamp=bad_ts))
            assert rec.frame_count == 0
            assert rec._manifest == []
            assert rec._npz_frames == []
            assert rec._writer is None
            if fmt == "directory":
                assert not (target / "frame_000000.npy").exists()

        # Valid 0.0 and negative finite timestamps are accepted
        rec.write(Frame(image=img, frame_id=0, timestamp=0.0))
        rec.write(Frame(image=img, frame_id=1, timestamp=-1.5))
        assert rec.frame_count == 2

        # Subsequent invalid timestamp does not advance frame_count or corrupt manifest
        with pytest.raises(ValueError, match="timestamp"):
            rec.write(Frame(image=img, frame_id=2, timestamp=float("nan")))
        assert rec.frame_count == 2
        out_path = rec.close()

        with FrameReplay(out_path) as rep:
            replayed = list(rep.iter_frames())
        assert [f.timestamp for f in replayed] == [0.0, -1.5]

        if fmt == "directory":
            def _reject_nonstandard(constant: str) -> Any:
                raise ValueError(f"Non-standard JSON constant {constant!r}")

            json.loads(
                (target / "manifest.json").read_text(encoding="utf-8"),
                parse_constant=_reject_nonstandard,
            )


def test_frame_replay_handles_non_finite_and_overflow_manifest_timestamps(tmp_path: Path):
    img = np.full((8, 8, 3), 12, dtype=np.uint8)

    def _make_dir_manifest(folder_name: str, raw_entries: list[dict[str, Any]], manifest_text: str | None = None) -> Path:
        d = tmp_path / folder_name
        d.mkdir()
        for idx in range(len(raw_entries)):
            np.save(d / f"frame_{idx:06d}.npy", img)
        if manifest_text is not None:
            (d / "manifest.json").write_text(manifest_text, encoding="utf-8")
        else:
            (d / "manifest.json").write_text(
                json.dumps({"format": "directory", "frames": raw_entries}),
                encoding="utf-8",
            )
        return d

    # 1. [1.0, NaN, 1.2]: NaN must not poison _prev_ts; 1.2 - 1.0 = 0.2s sleep
    nan_dir = _make_dir_manifest(
        "nan_manifest",
        [{}, {}, {}],
        manifest_text=(
            '{"format": "directory", "frames": ['
            '{"index": 0, "frame_id": 0, "timestamp": 1.0, "filename": "frame_000000.npy"},'
            '{"index": 1, "frame_id": 1, "timestamp": NaN, "filename": "frame_000001.npy"},'
            '{"index": 2, "frame_id": 2, "timestamp": 1.2, "filename": "frame_000002.npy"}'
            "]}"
        ),
    )
    nan_sleeps: list[float] = []
    with FrameReplay(nan_dir, realtime=True, speed=1.0, sleeper=nan_sleeps.append) as rep_nan:
        nan_frames = list(rep_nan.iter_frames())
    assert len(nan_frames) == 3
    assert nan_sleeps == [pytest.approx(0.2, abs=1e-6)]

    # 2. [-1e308, 1e308, 1.0]: delta overflow must not pass inf to sleeper
    ovf_dir = _make_dir_manifest(
        "overflow_manifest",
        [
            {"index": 0, "frame_id": 0, "timestamp": -1e308, "filename": "frame_000000.npy"},
            {"index": 1, "frame_id": 1, "timestamp": 1e308, "filename": "frame_000001.npy"},
            {"index": 2, "frame_id": 2, "timestamp": 1.0, "filename": "frame_000002.npy"},
        ],
    )
    ovf_sleeps: list[float] = []
    with FrameReplay(ovf_dir, realtime=True, speed=1.0, sleeper=ovf_sleeps.append) as rep_ovf:
        ovf_frames = list(rep_ovf.iter_frames())
    assert len(ovf_frames) == 3
    assert ovf_sleeps == []

    # 3. [0.0, -Infinity, Infinity, true, null, 0.5] at speed=2.0 -> single 0.25s sleep
    mixed_dir = _make_dir_manifest(
        "mixed_bad_manifest",
        [{}, {}, {}, {}, {}, {}],
        manifest_text=(
            '{"format": "directory", "frames": ['
            '{"index": 0, "frame_id": 0, "timestamp": 0.0, "filename": "frame_000000.npy"},'
            '{"index": 1, "frame_id": 1, "timestamp": -Infinity, "filename": "frame_000001.npy"},'
            '{"index": 2, "frame_id": 2, "timestamp": Infinity, "filename": "frame_000002.npy"},'
            '{"index": 3, "frame_id": 3, "timestamp": true, "filename": "frame_000003.npy"},'
            '{"index": 4, "frame_id": 4, "timestamp": null, "filename": "frame_000004.npy"},'
            '{"index": 5, "frame_id": 5, "timestamp": 0.5, "filename": "frame_000005.npy"}'
            "]}"
        ),
    )
    mixed_sleeps: list[float] = []
    with FrameReplay(mixed_dir, realtime=True, speed=2.0, sleeper=mixed_sleeps.append) as rep_mixed:
        mixed_frames = list(rep_mixed.iter_frames())
    assert len(mixed_frames) == 6
    assert mixed_sleeps == [pytest.approx(0.25, abs=1e-6)]
    assert math.isfinite(mixed_frames[3].timestamp) and math.isfinite(mixed_frames[4].timestamp)

    # 4. Video .meta.json with [1.0, NaN, 1.2] also preserves _prev_ts safely
    vid_path = tmp_path / "nan_meta.mp4"
    with FrameRecorder(vid_path, format="video", fps=30.0) as rec_v:
        for i in range(3):
            rec_v.write(Frame(image=img, frame_id=i, timestamp=float(i)))
    Path(f"{vid_path}.meta.json").write_text(
        '{"format": "video", "frames": ['
        '{"index": 0, "frame_id": 0, "timestamp": 1.0},'
        '{"index": 1, "frame_id": 1, "timestamp": NaN},'
        '{"index": 2, "frame_id": 2, "timestamp": 1.2}'
        "]}",
        encoding="utf-8",
    )
    vid_sleeps: list[float] = []
    with FrameReplay(vid_path, realtime=True, speed=1.0, sleeper=vid_sleeps.append) as rep_vid:
        vid_frames = list(rep_vid.iter_frames())
    assert len(vid_frames) == 3
    assert vid_sleeps == [pytest.approx(0.2, abs=1e-6)]


# ---------------------------------------------------------------------------
# 12. SyntheticInput M3 Edge Cases
# ---------------------------------------------------------------------------


def test_synthetic_input_validation_determinism_concurrency_and_display(
    monkeypatch: pytest.MonkeyPatch,
):
    subnormal = sys.float_info.min / 2.0

    # 1. Parameter validation
    for bad_dim in (0, -1, True, 10.5):
        with pytest.raises(ValueError):
            SyntheticInput(width=bad_dim)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            SyntheticInput(height=bad_dim)  # type: ignore[arg-type]
    for bad_fps in (0, -1, float("nan"), float("inf"), True, subnormal):
        with pytest.raises(ValueError):
            SyntheticInput(fps=bad_fps)  # type: ignore[arg-type]
    for bad_nf in (-1, True, 1.5):
        with pytest.raises(ValueError):
            SyntheticInput(num_frames=bad_nf)  # type: ignore[arg-type]
    for bad_pat in (123, "unknown"):
        with pytest.raises(ValueError):
            SyntheticInput(pattern=bad_pat)  # type: ignore[arg-type]
    for bad_step in (-0.1, float("nan"), float("inf"), True, subnormal):
        with pytest.raises(ValueError):
            SyntheticInput(timestamp_step=bad_step)  # type: ignore[arg-type]
    for bad_start in (float("nan"), float("inf"), True, "1.0"):
        with pytest.raises(ValueError):
            SyntheticInput(start_timestamp=bad_start)  # type: ignore[arg-type]
    for bad_color in ("rgb", b"rgb", (1, 2), (1, 2, 3, 4), (-1, 0, 0), (256, 0, 0), (True, 0, 0), (1.5, 0, 0)):
        with pytest.raises(ValueError):
            SyntheticInput(color=bad_color)  # type: ignore[arg-type]

    # 2. PRNG seed determinism & start() reset
    s_a = SyntheticInput(width=16, height=16, num_frames=3, pattern="noise", seed=99)
    s_b = SyntheticInput(width=16, height=16, num_frames=3, pattern="noise", seed=99)
    s_c = SyntheticInput(width=16, height=16, num_frames=3, pattern="noise", seed=100)
    fa1 = list(s_a.iter_frames())
    fb1 = list(s_b.iter_frames())
    fc1 = list(s_c.iter_frames())
    assert all(np.array_equal(x.image, y.image) for x, y in zip(fa1, fb1))
    assert not all(np.array_equal(x.image, z.image) for x, z in zip(fa1, fc1))
    s_a.start()
    fa2 = list(s_a.iter_frames(auto_start=False))
    assert fa2[0].frame_id == 0
    assert all(np.array_equal(x.image, y.image) for x, y in zip(fa1, fa2))

    # 3. num_frames=0, num_frames=None, start_timestamp / timestamp_step, unstarted read_frame()
    assert SyntheticInput().read_frame() is None
    assert list(SyntheticInput(num_frames=0).iter_frames()) == []
    inf_syn = SyntheticInput(width=8, height=8, num_frames=None, start_timestamp=10.0, timestamp_step=0.25)
    got5 = list(inf_syn.iter_frames(max_frames=5, auto_close=True))
    assert [f.frame_id for f in got5] == [0, 1, 2, 3, 4]
    assert [f.timestamp for f in got5[:3]] == [pytest.approx(10.0), pytest.approx(10.25), pytest.approx(10.5)]

    const_ts = list(SyntheticInput(width=8, height=8, num_frames=2, start_timestamp=10.0, timestamp_step=0.0).iter_frames())
    assert [f.timestamp for f in const_ts] == [10.0, 10.0]

    zero_run_calls: list[int] = []
    SyntheticInput(width=8, height=8, num_frames=3).run(process_fn=lambda f: zero_run_calls.append(f.frame_id), max_frames=0)
    assert zero_run_calls == []

    # 4. realtime=True fake sleeper
    rt_sleeps: list[float] = []
    rt_syn = SyntheticInput(width=8, height=8, fps=10.0, num_frames=3, realtime=True, sleeper=rt_sleeps.append)
    assert len(list(rt_syn.iter_frames())) == 3
    assert len(rt_sleeps) == 2
    assert all(0.0 < s <= 0.1 for s in rt_sleeps)

    # 5. frame_generator normalization & small-dim moving_box
    payloads = iter([
        np.full((6, 8), 11, dtype=np.uint8),
        np.full((6, 8, 1), 22, dtype=np.uint8),
        np.full((6, 8, 4), 33, dtype=np.uint8),
    ])
    fg_syn = SyntheticInput(width=16, height=12, num_frames=3, frame_generator=lambda _i, _t: next(payloads))
    fg_frames = list(fg_syn.iter_frames())
    assert all(f.image.shape == (12, 16, 3) and f.image.dtype == np.uint8 for f in fg_frames)

    for bad_gen in (
        None,
        np.zeros((4,), dtype=np.uint8),
        np.zeros((0, 4, 3), dtype=np.uint8),
        np.zeros((6, 8, 2), dtype=np.uint8),
    ):
        bad_fg = SyntheticInput(width=8, height=8, num_frames=1, frame_generator=lambda _i, _t, g=bad_gen: g)  # type: ignore[arg-type, return-value]
        bad_fg.start()
        with pytest.raises(ValueError):
            bad_fg.read_frame()

    for dim in (4, 1):
        small_frames = list(SyntheticInput(width=dim, height=dim, num_frames=3, pattern="moving_box").iter_frames())
        assert all(f.image.shape == (dim, dim, 3) for f in small_frames)

    # 6. Concurrent read_frame() across 4 threads
    conc_syn = SyntheticInput(width=16, height=16, num_frames=40, pattern="noise", seed=7)
    conc_syn.start()
    collected: list[Frame] = []
    col_lock = threading.Lock()
    barrier = threading.Barrier(4)

    def _read_worker() -> None:
        barrier.wait(timeout=2.0)
        while True:
            fr = conc_syn.read_frame()
            if fr is None:
                break
            with col_lock:
                collected.append(fr)

    threads = [threading.Thread(target=_read_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert len(collected) == 40
    assert sorted(f.frame_id for f in collected) == list(range(40))

    # 7. run(display=True/False)
    destroyed: list[bool] = []
    imshow_calls: list[Any] = []
    monkeypatch.setattr("gestures.input.synthetic.cv2.destroyAllWindows", lambda: destroyed.append(True))
    monkeypatch.setattr("gestures.input.synthetic.cv2.namedWindow", lambda *_a: None)
    monkeypatch.setattr("gestures.input.synthetic.cv2.imshow", lambda *_a: imshow_calls.append(True))
    monkeypatch.setattr("gestures.input.synthetic.cv2.waitKey", lambda _ms: ord("q"))

    SyntheticInput(width=8, height=8, num_frames=2).run(display=False)
    assert destroyed == []
    SyntheticInput(width=8, height=8, num_frames=2).run(display=True)
    assert len(imshow_calls) == 1
    assert len(destroyed) == 1


# ---------------------------------------------------------------------------
# 13. Vision Input Runners Integration (All 14 Features + source/video/image)
# ---------------------------------------------------------------------------


def test_vision_input_runners_all_sources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    infer_calls: list[tuple[int, ...]] = []

    def _infer(img: np.ndarray) -> dict[str, Any]:
        infer_calls.append(img.shape)
        return {"detected": True, "confidence": [1.0]}

    # Prepare temp assets: images, video, recording
    img_dir = tmp_path / "img_dir"
    img_dir.mkdir()
    cv2.imwrite(str(img_dir / "0.png"), np.full((12, 16, 3), 10, dtype=np.uint8))
    cv2.imwrite(str(img_dir / "1.png"), np.full((12, 16, 3), 20, dtype=np.uint8))

    vid_dir = tmp_path / "vid_dir"
    vid_dir.mkdir()
    for name in ("a.mp4", "b.mp4"):
        w = cv2.VideoWriter(str(vid_dir / name), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (16, 12))
        assert w.isOpened()
        w.write(np.full((12, 16, 3), 30, dtype=np.uint8))
        w.write(np.full((12, 16, 3), 40, dtype=np.uint8))
        w.release()

    rec_dir = tmp_path / "rec_dir"
    with FrameRecorder(rec_dir, format="directory") as rec:
        rec.write(np.full((12, 16, 3), 50, dtype=np.uint8))
        rec.write(np.full((12, 16, 3), 60, dtype=np.uint8))

    single_img_path = img_dir / "0.png"
    single_vid_path = vid_dir / "a.mp4"

    with Vision.custom(task="runner_check", config=VisionConfig(), infer_fn=_infer) as vision:
        # 1. multi_camera (synced=False, synced=True, display=True hstack, and direct MultiCamera raw payload)
        a1 = Frame(image=np.full((12, 16, 3), 1, dtype=np.uint8), timestamp=1.0)
        a2 = Frame(image=np.full((12, 16, 3), 2, dtype=np.uint8), timestamp=2.0)
        b1 = Frame(image=np.full((20, 20, 3), 3, dtype=np.uint8), timestamp=1.0)
        b2 = Frame(image=np.full((20, 20, 3), 4, dtype=np.uint8), timestamp=2.0)

        infer_calls.clear()
        vision.multi_camera(
            {"a": _ControllableInput([a1, a2]), "b": _ControllableInput([b1, b2])},
            sync_tolerance_ms=None,
        ).run(synced=False, max_frames=2)
        assert len(infer_calls) == 4

        infer_calls.clear()
        vision.multi_camera(
            {"a": _ControllableInput([a1, a2]), "b": _ControllableInput([b1, b2])},
            sync_tolerance_ms=50.0,
        ).run(synced=True, max_frames=2)
        assert len(infer_calls) == 4

        shown_multi: list[np.ndarray] = []
        with monkeypatch.context() as mp:
            mp.setattr("gestures.input.multi.cv2.namedWindow", lambda *_a: None)
            mp.setattr("gestures.input.multi.cv2.imshow", lambda _n, im: shown_multi.append(im.copy()))
            mp.setattr("gestures.input.multi.cv2.waitKey", lambda _ms: ord("q"))
            mp.setattr("gestures.input.multi.cv2.destroyAllWindows", lambda: None)
            vision.multi_camera(
                {"a": _ControllableInput([a1]), "b": _ControllableInput([b1])},
                sync_tolerance_ms=50.0,
            ).run(synced=True, display=True, max_frames=1)
        assert len(shown_multi) == 1
        assert shown_multi[0].shape == (12, 28, 3)

        # Direct MultiCamera.run() continues receiving raw dict / SyncedFrameBundle
        raw_dicts: list[Any] = []
        MultiCamera(
            {"a": _ControllableInput([a1]), "b": _ControllableInput([b1])},
            sync_tolerance_ms=None,
        ).run(process_fn=raw_dicts.append, synced=False, display=False, max_frames=1)
        assert isinstance(raw_dicts[0], dict) and set(raw_dicts[0].keys()) == {"a", "b"}

        raw_bundles: list[Any] = []
        MultiCamera(
            {"a": _ControllableInput([a1]), "b": _ControllableInput([b1])},
            sync_tolerance_ms=50.0,
        ).run(process_fn=raw_bundles.append, synced=True, display=False, max_frames=1)
        assert isinstance(raw_bundles[0], SyncedFrameBundle)

        # 2. async_capture + TypeError
        with pytest.raises(TypeError):
            vision.async_capture("not_input")  # type: ignore[arg-type]
        infer_calls.clear()
        vision.async_capture(SyntheticInput(width=16, height=12, num_frames=3)).run(display=False)
        assert len(infer_calls) == 3

        # 3. source + TypeError
        with pytest.raises(TypeError):
            vision.source("not_input")  # type: ignore[arg-type]
        infer_calls.clear()
        vision.source(_ControllableInput([a1, a2])).run()
        assert len(infer_calls) == 2

        # 4. rtsp, http_stream, ip_camera, stream
        img12 = np.full((12, 16, 3), 7, dtype=np.uint8)
        for runner_fn, url in (
            (vision.rtsp, "rtsp://cam.local/live"),
            (vision.http_stream, "http://cam.local/live.mjpg"),
            (vision.ip_camera, "http://192.168.1.10/video"),
            (vision.stream, "rtsp://cam.local/stream"),
        ):
            caps_made: list[_FakeCapture] = []

            def _mk_cap(_u: str, store: list[_FakeCapture] = caps_made) -> _FakeCapture:
                c = _FakeCapture(opened=True, frames=[(True, img12), (True, img12)])
                store.append(c)
                return c

            infer_calls.clear()
            runner_fn(url, capture_factory=_mk_cap, reconnect=False).run(display=False, max_frames=2)
            assert len(infer_calls) == 2
            assert caps_made[0].released is True

        # 5. screen
        infer_calls.clear()
        vision.screen(
            region=(0, 0, 16, 16),
            grabber=lambda _r: np.full((16, 16, 3), 50, dtype=np.uint8),
            enforce_fps=False,
        ).run(display=False, max_frames=2)
        assert len(infer_calls) == 2

        # 6. image_directory
        infer_calls.clear()
        vision.image_directory(img_dir).run(display=False)
        assert len(infer_calls) == 2

        # 7. batch_videos
        infer_calls.clear()
        vision.batch_videos(vid_dir).run(display=False)
        assert len(infer_calls) == 4

        # 8. replay
        infer_calls.clear()
        vision.replay(rec_dir).run(display=False)
        assert len(infer_calls) == 2

        # 9. synthetic
        infer_calls.clear()
        vision.synthetic(width=16, height=12, num_frames=3).run(display=False)
        assert len(infer_calls) == 3

        # 10. camera, video(Path), image(Path)
        with monkeypatch.context() as mp:
            mp.setattr(
                "gestures.input.camera.cv2.VideoCapture",
                lambda *_a: _FakeCapture(opened=True, frames=[(True, img12)]),
            )
            infer_calls.clear()
            vision.camera(camera_id=0).run(display=False, max_frames=1)
            assert len(infer_calls) == 1

        with monkeypatch.context() as mp:
            mp.setattr(
                "gestures.input.video.cv2.VideoCapture",
                lambda *_a: _FakeCapture(opened=True, frames=[(True, img12)]),
            )
            infer_calls.clear()
            vision.video(single_vid_path).run(display=False, max_frames=1)
            assert len(infer_calls) == 1

        infer_calls.clear()
        vision.image(single_img_path).run(display=False)
        assert len(infer_calls) == 1
