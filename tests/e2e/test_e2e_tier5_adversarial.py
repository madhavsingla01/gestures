"""Tier 5 adversarial hardening and regression E2E tests."""

from __future__ import annotations

from abc import ABC
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import pytest

from gestures import (
    BBox,
    BaseGestureClassifier,
    BaseTemporalClassifier,
    BaseVisionModel,
    Camera,
    ClassificationResult,
    DrawingStyle,
    EventManager,
    FeatureExtractor,
    Features,
    Frame,
    FrameBuffer,
    GestureEvent,
    GestureState,
    HandGesture,
    HandLandmarks,
    Image,
    ImageEnhancer,
    PoseAction,
    PoseModel,
    SequenceGestureClassifier,
    TemporalGestureEngine,
    Video,
    Vision,
    VisionConfig,
    VisionPipeline,
    VisionResult,
    cli,
)
from gestures.core.events import GestureEventTracker
from gestures.core.exceptions import CameraError, ModelLoadError
from gestures.core.geometry import BaseLandmarks, angle_2d, angle_3d, calculate_bbox
from gestures.core.processors import get_enhancer_factory, register_enhancer_factory
from gestures.core.types import Landmark
from gestures.drawing.face_drawer import FaceRenderer
from gestures.drawing.hand_drawer import HandRenderer
from gestures.drawing.pose_drawer import PoseRenderer, draw_pose_results
from gestures.hand.hand_geometry import get_fingers_state
from gestures.hand.hand_gesture import (
    classify_hand_gesture,
    is_call_me,
    is_closed_fist,
    is_four,
    is_ok_sign,
    is_open_hand,
    is_peace_sign,
    is_pinch,
    is_pointing,
    is_pointing_left,
    is_pointing_right,
    is_three,
    is_thumbs_down,
    is_thumbs_up,
    is_love_you,
)
from gestures.models.mediapipe_detector import MediaPipeLandmarkerDetector
from gestures.packs import asl, mudras, numbers, static
from gestures.preprocessing.lighting import (
    LightingEnhancer,
    adjust_gamma,
    apply_clahe,
    auto_contrast,
    auto_gamma,
)
from gestures.preprocessing.noise import (
    reduce_noise_bilateral,
    reduce_noise_gaussian,
    reduce_noise_median,
)
from gestures.temporal.classifier import RuleBasedTemporalClassifier
from tests.e2e.helpers import (
    FakeVideoCapture,
    make_bgr_frame,
    make_face_points,
    make_hand_points,
    make_pose_points,
    mp_pose_payload,
)


# ---------------------------------------------------------------------------
# Gap-01: Vision & VisionPipeline close resilience, dedup, and post-close guards
# ---------------------------------------------------------------------------


def test_t5_vision_and_pipeline_close_resilience_dedup_and_guards():
    """Gap-01: Pipeline close deduplicates shared models, keeps closing after error, clears buffer, and guards post-close."""
    with pytest.raises(ValueError):
        VisionPipeline(buffer_size=0)
    with pytest.raises(ValueError):
        VisionPipeline(buffer_size=-1)

    close_log: list[str] = []

    class _CountingModel(BaseVisionModel):
        def __init__(self, label: str, *, fail_on_close: bool = False) -> None:
            self.label = label
            self.fail_on_close = fail_on_close
            self.close_calls = 0
            super().__init__(None, VisionConfig())

        def load_model(self) -> None:
            self.loaded = True

        def detect(self, image: np.ndarray) -> VisionResult:
            return VisionResult(detected=False)

        def close(self) -> None:
            self.close_calls += 1
            close_log.append(self.label)
            super().close()
            if self.fail_on_close:
                raise OSError(f"{self.label} failed to close")

    shared = _CountingModel("shared")
    raising_model = _CountingModel("bad", fail_on_close=True)
    after_model = _CountingModel("after")
    buf = FrameBuffer(max_size=4)
    sample = make_bgr_frame(32, 32, value=80)
    buf.push(Frame.from_image(sample, source="test"))
    assert len(buf) == 1

    pipe = VisionPipeline(
        {"s1": shared, "bad": raising_model, "s2": shared, "after": after_model},
        buffer=buf,
    )

    with pytest.raises(OSError, match="bad failed to close"):
        pipe.close()

    assert close_log == ["shared", "bad", "after"]
    assert shared.close_calls == 1
    assert raising_model.close_calls == 1
    assert after_model.close_calls == 1
    assert len(buf) == 0
    assert pipe._closed is True

    # Idempotent second close must not re-raise or re-close models
    pipe.close()
    assert shared.close_calls == 1
    assert after_model.close_calls == 1

    with pytest.raises(RuntimeError):
        pipe.process(sample)
    with pytest.raises(RuntimeError):
        pipe.process_frame(sample)
    with pytest.raises(RuntimeError):
        pipe.__enter__()

    good_model = _CountingModel("good")
    with Vision({"m": good_model}) as v:
        assert good_model.close_calls == 0
        res = v.process(sample)
        assert "m" in res

    assert good_model.close_calls == 1
    v.close()  # idempotent
    assert good_model.close_calls == 1
    with pytest.raises(RuntimeError):
        v.process(sample)
    with pytest.raises(RuntimeError):
        v.process_frame(sample)
    with pytest.raises(RuntimeError):
        v.__enter__()


# ---------------------------------------------------------------------------
# Gap-02: VisionPipeline.process_frame() single-pass & draw_on_enhanced
# ---------------------------------------------------------------------------


def test_t5_pipeline_process_frame_single_pass_with_image_enhancer():
    """Gap-02: process_frame runs preprocess/detect/draw once and honors draw_on_enhanced."""
    raw = np.full((32, 32, 3), 30, dtype=np.uint8)
    raw_snapshot = raw.copy()

    class _CountingEnhancer(ImageEnhancer):
        def __init__(self) -> None:
            super().__init__(denoise=True, lighting=True, auto_gamma=True)
            self.calls = 0

        def process(self, image: Any) -> Any:
            self.calls += 1
            return super().process(image)

    class _TrackedModel(BaseVisionModel):
        def __init__(self, *, draw_on_enhanced: bool) -> None:
            self.enhancer = _CountingEnhancer()
            self.preprocess_calls = 0
            self.detect_calls = 0
            self.draw_calls = 0
            cfg = VisionConfig(draw_on_enhanced=draw_on_enhanced)
            super().__init__(None, cfg, preprocessors=[self.enhancer])

        def load_model(self) -> None:
            self.loaded = True

        def preprocess(self, image: np.ndarray) -> Any:
            self.preprocess_calls += 1
            return super().preprocess(image)

        def detect(self, image: np.ndarray) -> VisionResult:
            self.detect_calls += 1
            return VisionResult(detected=True)

        def draw(self, image: np.ndarray, result: VisionResult, copy: bool = True) -> np.ndarray:
            self.draw_calls += 1
            out = image.copy() if copy else image
            out[0, 0] = (0, 255, 0)
            return out

    # Case 1: draw_on_enhanced=True -> output canvas reflects enhanced brightness
    m_enh = _TrackedModel(draw_on_enhanced=True)
    pipe_enh = VisionPipeline({"m": m_enh})
    out_enh = pipe_enh.process_frame(raw)

    assert m_enh.preprocess_calls == 1
    assert m_enh.enhancer.calls == 1
    assert m_enh.detect_calls == 1
    assert m_enh.draw_calls == 1
    assert float(out_enh.mean()) > float(raw.mean())
    assert np.array_equal(raw, raw_snapshot)

    # Case 2: draw_on_enhanced=False -> undrawn pixels match raw input
    m_raw = _TrackedModel(draw_on_enhanced=False)
    pipe_raw = VisionPipeline({"m": m_raw})
    out_raw = pipe_raw.process_frame(raw)

    assert m_raw.preprocess_calls == 1
    assert m_raw.enhancer.calls == 1
    assert m_raw.detect_calls == 1
    assert m_raw.draw_calls == 1
    assert np.array_equal(out_raw[1:, 1:], raw[1:, 1:])
    assert tuple(out_raw[0, 0]) == (0, 255, 0)
    assert np.array_equal(raw, raw_snapshot)

    # Case 3: Subclass overriding infer() invokes infer once and draw once
    class _InferOverrideModel(BaseVisionModel):
        def __init__(self) -> None:
            self.infer_calls = 0
            self.draw_calls = 0
            super().__init__(None, VisionConfig())

        def load_model(self) -> None:
            self.loaded = True

        def detect(self, image: np.ndarray) -> VisionResult:
            return VisionResult(detected=False)

        def infer(self, frame: Frame | np.ndarray, **kwargs: Any) -> VisionResult:
            self.infer_calls += 1
            return VisionResult(detected=True)

        def draw(self, image: np.ndarray, result: VisionResult, copy: bool = True) -> np.ndarray:
            self.draw_calls += 1
            return image.copy() if copy else image

    m_inf = _InferOverrideModel()
    pipe_inf = VisionPipeline({"m": m_inf})
    out_inf = pipe_inf.process_frame(raw)
    assert out_inf.shape == raw.shape
    assert m_inf.infer_calls == 1
    assert m_inf.draw_calls == 1


# ---------------------------------------------------------------------------
# Gap-03: BaseVisionModel contract type errors & missing enhancer factory guard
# ---------------------------------------------------------------------------


def test_t5_base_vision_model_contract_type_and_enhancer_guards():
    """Gap-03: BaseVisionModel enforces list/ndarray return types and enhancer factory presence."""
    frame = make_bgr_frame(32, 32, value=50)

    class _BadDrawModel(BaseVisionModel):
        def load_model(self) -> None:
            self.loaded = True

        def detect(self, image: np.ndarray) -> VisionResult:
            return VisionResult(detected=True)

        def draw(self, image: np.ndarray, result: VisionResult, copy: bool = True) -> Any:
            return "not_an_array"

    bad_draw = _BadDrawModel(None, VisionConfig())
    with pytest.raises(TypeError, match="NumPy image"):
        bad_draw.annotate(frame, VisionResult(detected=True))
    with pytest.raises(TypeError, match="NumPy image"):
        bad_draw.process_frame(frame)

    class _BadBBoxModel(BaseVisionModel):
        def load_model(self) -> None:
            self.loaded = True

        def detect(self, image: np.ndarray) -> VisionResult:
            return VisionResult(detected=True)

        def get_bbox(self, result: VisionResult) -> Any:
            return (BBox(0.1, 0.1, 0.5, 0.5),)  # tuple instead of list

    bad_bbox = _BadBBoxModel(None, VisionConfig(bbox=True))
    with pytest.raises(TypeError, match="get_bbox"):
        bad_bbox.process(frame)

    class _BadGestureModel(BaseVisionModel):
        def load_model(self) -> None:
            self.loaded = True

        def detect(self, image: np.ndarray) -> VisionResult:
            return VisionResult(detected=True)

        def get_gesture(self, result: VisionResult) -> Any:
            return ("OK",)  # tuple instead of list

    bad_gesture = _BadGestureModel(None, VisionConfig(gesture=True))
    with pytest.raises(TypeError, match="get_gesture"):
        bad_gesture.process(frame)

    original_factory = get_enhancer_factory()
    register_enhancer_factory(None)
    try:
        with pytest.raises(RuntimeError, match="enhancer factory"):
            _BadDrawModel(None, VisionConfig(lighting_correction=True))
    finally:
        register_enhancer_factory(original_factory)


# ---------------------------------------------------------------------------
# Gap-04: BaseInput lifecycle across Image and Camera
# ---------------------------------------------------------------------------


def test_t5_input_lifecycle_image_error_cleanup_and_camera_auto_exhaustion(
    tmp_path: Path, headless_cv2
):
    """Gap-04: Image cleans up on callback error, BaseInput close is idempotent, Camera auto releases all failed probes."""
    img_path = tmp_path / "sample.png"
    assert cv2.imwrite(str(img_path), make_bgr_frame(64, 48, value=90))

    img_src = Image(str(img_path))

    def exploding_fn(_frame: Frame) -> np.ndarray:
        raise ValueError("callback exploded")

    with pytest.raises(ValueError, match="callback exploded"):
        img_src.run(process_fn=exploding_fn)

    assert img_src._closed is True
    assert img_src.frame is None
    assert headless_cv2.destroy_calls >= 1

    # Context manager + double close invokes stop() once; start() resets _closed
    stop_calls = 0
    orig_stop = img_src.stop

    def counted_stop() -> None:
        nonlocal stop_calls
        stop_calls += 1
        orig_stop()

    img_src.stop = counted_stop  # type: ignore[method-assign]
    img_src.start()
    assert img_src._closed is False
    assert img_src.frame is not None

    with img_src:
        pass
    img_src.close()
    assert stop_calls == 1
    assert img_src._closed is True

    img_src.start()
    assert img_src._closed is False
    img_src.close()

    # Camera(camera_id='auto') exhausts indices 0..4 + CAP_DSHOW and releases all 6 captures
    headless_cv2.set_capture_factory(lambda src: FakeVideoCapture([], opened=False, source=src))
    with pytest.raises(CameraError):
        Camera(camera_id="auto").start()

    assert len(headless_cv2.captures) == 6
    assert [cap.source for cap in headless_cv2.captures] == [0, 1, 2, 3, 4, cv2.CAP_DSHOW]
    assert all(cap.released for cap in headless_cv2.captures)


# ---------------------------------------------------------------------------
# BUG-T5-1 & BUG-T5-3 Regressions: Video empty loop & waitKey bounds
# ---------------------------------------------------------------------------


def test_t5_video_empty_loop_and_waitkey_bounds(headless_cv2, monkeypatch: pytest.MonkeyPatch):
    """BUG-T5-1 & BUG-T5-3: Video(loop=True) exits on empty stream and active waitKey is always >= 1."""
    import gestures.input.video as vid_mod

    # BUG-T5-1: Empty opened stream with loop=True terminates cleanly instead of looping forever.
    headless_cv2.set_capture_factory(lambda src: FakeVideoCapture([], opened=True, source=src))
    Video("empty.mp4", loop=True).run()

    assert len(headless_cv2.captures) == 1
    assert headless_cv2.captures[0].released is True
    assert headless_cv2.destroy_calls >= 1

    # Also guard loop=True when pass 1 reads frames, rewind yields empty pass 2.
    class _BrokenRewindCapture(FakeVideoCapture):
        def set(self, prop_id: int, value: float) -> bool:
            self.settings.append((int(prop_id), float(value)))
            # Do not reset self._index -> next pass immediately returns (False, None)
            return False

    headless_cv2.captures.clear()
    headless_cv2.set_capture_factory(
        lambda src: _BrokenRewindCapture([make_bgr_frame(32, 32)], opened=True, source=src)
    )
    headless_cv2.set_wait_keys([1])
    Video("broken_rewind.mp4", loop=True, max_fps=30).run()
    assert len(headless_cv2.captures) == 1
    assert headless_cv2.captures[0].released is True

    # BUG-T5-3: max_fps=0 and max_fps=2000 must never pass 0 to cv2.waitKey during playback.
    wait_delays: list[int] = []
    orig_wait_key = headless_cv2.wait_key

    def recording_wait_key(delay: int = 0) -> int:
        wait_delays.append(delay)
        return orig_wait_key(delay)

    monkeypatch.setattr(vid_mod.cv2, "waitKey", recording_wait_key)

    sample_frames = [make_bgr_frame(32, 32, value=70), make_bgr_frame(32, 32, value=90)]
    for fps in (0, 2000):
        wait_delays.clear()
        headless_cv2.set_capture_factory(lambda src: FakeVideoCapture(sample_frames, opened=True, source=src))
        headless_cv2.set_wait_keys([1, ord("q")])
        Video("clip.mp4", max_fps=fps).run()
        assert len(wait_delays) >= 1
        assert all(d >= 1 for d in wait_delays)


# ---------------------------------------------------------------------------
# Gap-05: PoseModel drawing_style, draw_pose_results fallback, & Renderers
# ---------------------------------------------------------------------------


def test_t5_pose_drawing_style_and_renderer_edge_cases(fake_mediapipe_tasks):
    """Gap-05: PoseModel/draw_pose_results honor DrawingStyle & result.action, and Renderers handle edge cases."""
    pose_pts = make_pose_points("hands_up")
    fake_mediapipe_tasks.set_pose_sequence([mp_pose_payload([pose_pts]), mp_pose_payload([pose_pts])])

    red_style = DrawingStyle(
        landmark_color=(0, 0, 255),
        connection_color=(0, 0, 255),
        bbox_color=(0, 0, 255),
        annotation_color=(0, 0, 255),
    )
    blue_style = DrawingStyle(
        landmark_color=(255, 0, 0),
        connection_color=(255, 0, 0),
        bbox_color=(255, 0, 0),
        annotation_color=(255, 0, 0),
    )
    cfg = VisionConfig(landmark=True, connections=True, bbox=True, annotations=True, gesture=True)

    blank = np.zeros((160, 160, 3), dtype=np.uint8)
    with (
        PoseModel(config=cfg, drawing_style=red_style) as red_model,
        PoseModel(config=cfg, drawing_style=blue_style) as blue_model,
    ):
        red_res = red_model.process(blank)
        blue_res = blue_model.process(blank)

    out_red = red_res.image
    out_blue = blue_res.image
    assert not np.array_equal(out_red, out_blue)
    # Red BGR pixels have channel 2 == 255 and channel 0 == 0; Blue BGR pixels have channel 0 == 255 and channel 2 == 0
    assert int(out_red[:, :, 2].sum()) > int(out_red[:, :, 0].sum())
    assert int(out_blue[:, :, 0].sum()) > int(out_blue[:, :, 2].sum())

    # draw_pose_results(..., drawing_style=...) honors result.action fallback when result.gesture is None
    action_only_res = VisionResult(
        detected=True,
        landmarks=[pose_pts],
        bbox=[BBox(0.1, 0.1, 0.9, 0.9)],
        gesture=None,
        track_ids=[7],
    )
    action_only_res.action = [PoseAction.HANDS_UP]  # type: ignore[attr-defined]
    rendered_action = draw_pose_results(blank, action_only_res, cfg, drawing_style=red_style)
    assert int(rendered_action[:, :, 2].sum()) > 0

    # Renderers edge cases: detected=False, landmarks=[[]], mismatched lengths, copy=True vs copy=False
    hand_pts = make_hand_points((True, True, True, True, True))
    face_pts = make_face_points()
    renderer_cases = [
        (HandRenderer(), hand_pts),
        (FaceRenderer(), face_pts),
        (PoseRenderer(), pose_pts),
    ]
    for renderer, pts in renderer_cases:
        canvas = np.zeros((120, 120, 3), dtype=np.uint8)
        canvas_copy = canvas.copy()

        # detected=False
        out_empty = renderer.draw(canvas, VisionResult(detected=False), copy=True)
        assert np.array_equal(out_empty, canvas_copy)
        assert out_empty is not canvas

        # landmarks=[[]]
        out_empty_lms = renderer.draw(
            canvas,
            VisionResult(detected=True, landmarks=[[]], bbox=[BBox(0.1, 0.1, 0.5, 0.5)]),
            copy=True,
        )
        assert out_empty_lms.shape == canvas.shape

        # Mismatched lengths (2 landmark sets, 1 bbox/gesture/track_id/handedness)
        mismatched = VisionResult(
            detected=True,
            landmarks=[pts, pts],
            bbox=[BBox(0.1, 0.1, 0.5, 0.5)],
            gesture=[HandGesture.OPEN_HAND],
            track_ids=[1],
            handedness=["Right"],
        )
        out_copy = renderer.draw(canvas, mismatched, copy=True)
        assert np.array_equal(canvas, canvas_copy)
        assert int(out_copy.sum()) > 0

        in_place_buf = np.zeros((120, 120, 3), dtype=np.uint8)
        out_inplace = renderer.draw(in_place_buf, mismatched, copy=False)
        assert out_inplace is in_place_buf
        assert int(in_place_buf.sum()) > 0


# ---------------------------------------------------------------------------
# Gap-06 & BUG-T5-2 Regression: Non-contiguous, read-only, BGRA, and (H, W, 1)
# ---------------------------------------------------------------------------


def test_t5_preprocessing_noncontiguous_readonly_bgra_and_hw1():
    """Gap-06 & BUG-T5-2: Preprocessing preserves alpha/shape/dtype on strided/readonly/BGRA and handles (H, W, 1)."""
    base_bgra = np.full((32, 32, 4), 60, dtype=np.uint8)
    base_bgra[8:24, 8:24, :3] = 140
    base_bgra[:, :, 3] = 177

    nc_bgra = base_bgra[::2, ::2, :]
    assert not nc_bgra.flags["C_CONTIGUOUS"]
    ro_bgra = nc_bgra.copy()
    ro_bgra.flags.writeable = False

    gray_2d = np.full((16, 16), 60, dtype=np.uint8)
    gray_2d[4:12, 4:12] = 140
    bgr_3d = np.full((16, 16, 3), 60, dtype=np.uint8)
    bgr_3d[4:12, 4:12] = 140

    enhancer = ImageEnhancer(denoise=True, lighting=True, auto_gamma=True)
    ops = [
        apply_clahe,
        lambda img: adjust_gamma(img, 1.5),
        auto_gamma,
        auto_contrast,
        reduce_noise_bilateral,
        reduce_noise_gaussian,
        reduce_noise_median,
        enhancer.process,
    ]

    for arr in (nc_bgra, ro_bgra, gray_2d, bgr_3d):
        for op in ops:
            out = op(arr)
            assert out.shape == arr.shape
            assert out.dtype == np.uint8
            if arr.ndim == 3 and arr.shape[2] == 4:
                assert np.array_equal(out[:, :, 3], arr[:, :, 3])

    # BUG-T5-2 regression: (16, 16, 1) 3D single-channel arrays
    hw1 = np.full((16, 16, 1), 60, dtype=np.uint8)
    hw1_nc = np.full((32, 32, 1), 60, dtype=np.uint8)[::2, ::2, :]
    hw1_ro = hw1.copy()
    hw1_ro.flags.writeable = False

    for sample_1ch in (hw1, hw1_nc, hw1_ro):
        for fn in (
            auto_gamma,
            LightingEnhancer(method="auto_gamma").process,
            LightingEnhancer(method="balanced").process,
            ImageEnhancer(denoise=False, lighting=True, auto_gamma=True).process,
        ):
            out = fn(sample_1ch)
            assert out.shape == (16, 16, 1)
            assert out.dtype == np.uint8
            assert float(out.mean()) > 60.0

        # With default denoise=True, ImageEnhancer also succeeds cleanly without cv2.error
        out_full = ImageEnhancer(auto_gamma=True).process(sample_1ch)
        assert out_full.dtype == np.uint8
        assert out_full.shape[:2] == (16, 16)

    # Unexpected channel count (H, W, 2) must not crash auto_gamma
    hw2 = np.full((16, 16, 2), 60, dtype=np.uint8)
    out_hw2 = auto_gamma(hw2)
    assert out_hw2.shape == (16, 16, 2)


# ---------------------------------------------------------------------------
# Gap-07: core.geometry degenerate/extreme inputs & BaseLandmarks bounds
# ---------------------------------------------------------------------------


def test_t5_core_geometry_degenerate_angles_and_base_landmarks():
    """Gap-07: angle_2d/3d handle coincident/1e-13/1e8 vectors, calculate_bbox consumes generators, BaseLandmarks bounds-checks."""
    zero = Landmark(0.0, 0.0, 0.0)
    tiny = Landmark(1e-13, 1e-13, 1e-13)

    assert angle_2d(zero, zero, zero) == 0.0
    assert angle_3d(zero, zero, zero) == 0.0
    assert angle_2d(tiny, zero, Landmark(1.0, 0.0, 0.0)) == 0.0
    assert angle_3d(tiny, zero, Landmark(1.0, 0.0, 1.0)) == 0.0

    # Large 1e8 collinear vectors: 180 deg and 0 deg without math domain error
    assert angle_2d(Landmark(1e8, 0.0, 0.0), zero, Landmark(-1e8, 0.0, 0.0)) == pytest.approx(180.0, abs=1e-5)
    assert angle_3d(Landmark(1e8, 0.0, 0.0), zero, Landmark(-1e8, 0.0, 0.0)) == pytest.approx(180.0, abs=1e-5)
    assert angle_2d(Landmark(1e8, 1e8, 0.0), zero, Landmark(2e8, 2e8, 0.0)) == pytest.approx(0.0, abs=1e-5)
    assert angle_3d(Landmark(1e8, 1e8, 0.0), zero, Landmark(2e8, 2e8, 0.0)) == pytest.approx(0.0, abs=1e-5)

    # 3D right angle across z-axis vs 2D zero-length projection
    assert angle_3d(Landmark(1.0, 0.0, 0.0), zero, Landmark(0.0, 0.0, 1.0)) == pytest.approx(90.0)
    assert angle_2d(Landmark(1.0, 0.0, 0.0), zero, Landmark(0.0, 0.0, 1.0)) == 0.0

    # calculate_bbox consumes generators & returns zero BBox on empty
    pts_gen = (pt for pt in (Landmark(0.2, 0.3, 0.0), Landmark(0.8, 0.9, 0.0)))
    assert calculate_bbox(pts_gen) == BBox(0.2, 0.3, 0.8, 0.9)
    assert calculate_bbox([]) == BBox(0.0, 0.0, 0.0, 0.0)

    blm = BaseLandmarks([Landmark(0.5, 0.5, 0.0)])
    assert blm._get_landmark(0) == Landmark(0.5, 0.5, 0.0)
    assert blm._get_landmark(-1) == Landmark(0.0, 0.0, 0.0)
    assert blm._get_landmark(5) == Landmark(0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Gap-08: GestureEventTracker rapid transitions & mode semantics
# ---------------------------------------------------------------------------


def test_t5_gesture_event_tracker_rapid_transitions_and_modes():
    """Gap-08: GestureEventTracker handles ignore_unknown and emit_started_on_change modes accurately."""
    emitted1: list[tuple[str, GestureState]] = []
    bus1 = EventManager()
    for st in GestureState:
        bus1.on_any(st, lambda ev: emitted1.append((ev.gesture_name, ev.state)))

    t1 = GestureEventTracker(bus1, ignore_unknown=True, emit_started_on_change=False)
    t1.update(1, "UNKNOWN")
    t1.update(1, "UNKNOWN")
    t1.update(1, "G1")
    t1.update(1, "G1")
    t1.update(1, "G2")
    t1.update(1, "G2")
    t1.update(1, "UNKNOWN")
    t1.cleanup(set())  # state is UNKNOWN, must not emit ENDED

    assert emitted1 == [
        ("G1", GestureState.STARTED),
        ("G1", GestureState.ACTIVE),
        ("G2", GestureState.CHANGED),
        ("G2", GestureState.ACTIVE),
        ("G2", GestureState.ENDED),
    ]

    emitted2: list[tuple[str, GestureState]] = []
    bus2 = EventManager()
    for st in GestureState:
        bus2.on_any(st, lambda ev: emitted2.append((ev.gesture_name, ev.state)))

    t2 = GestureEventTracker(bus2, ignore_unknown=False, emit_started_on_change=True)
    t2.update(2, "UNKNOWN")
    t2.update(2, "SMILE")
    t2.update(2, "SMILE")
    t2.update(2, "SAD")
    t2.cleanup(set())

    assert emitted2 == [
        ("UNKNOWN", GestureState.STARTED),
        ("UNKNOWN", GestureState.CHANGED),
        ("SMILE", GestureState.STARTED),
        ("SMILE", GestureState.ACTIVE),
        ("SMILE", GestureState.CHANGED),
        ("SAD", GestureState.STARTED),
        ("SAD", GestureState.ENDED),
    ]

    t2.update(3, "WAVE")
    before_clear = len(emitted2)
    t2.clear()
    assert t2.active_states == {}
    assert len(emitted2) == before_clear


# ---------------------------------------------------------------------------
# Gap-09: SequenceGestureClassifier MRO, track retirement, FeatureExtractor dt=0
# ---------------------------------------------------------------------------


def test_t5_temporal_mro_track_retirement_and_feature_extractor_dt0():
    """Gap-09: SequenceGestureClassifier MRO, validation, track retirement, and dt=0 clamping."""
    assert SequenceGestureClassifier.mro() == [
        SequenceGestureClassifier,
        BaseTemporalClassifier,
        BaseGestureClassifier,
        ABC,
        object,
    ]

    with pytest.raises(ValueError, match="min_frames"):
        SequenceGestureClassifier(object(), {}, min_frames=0)

    seq_clf = SequenceGestureClassifier(object(), {0: "SWIPE"}, min_frames=3)
    assert seq_clf.classify(Features()) == ClassificationResult(label="UNKNOWN", confidence=0.0)

    temporal_clf = RuleBasedTemporalClassifier({"WAVE": lambda _seq: True}, min_frames=3)
    with pytest.raises(ValueError, match="buffer_size"):
        TemporalGestureEngine(temporal_clf, buffer_size=0)

    engine = TemporalGestureEngine(temporal_clf, buffer_size=5)
    for idx in range(2):
        res = engine.update(1, Features(), timestamp=float(idx))
        assert res.label == "UNKNOWN"
    res3 = engine.update(1, Features(), timestamp=2.0)
    assert res3.label == "WAVE"

    # Retiring track 1 clears its history so re-entry needs min_frames again
    engine.cleanup(set())
    assert engine.sequence(1) == ()
    assert engine.update(1, Features(), timestamp=3.0).label == "UNKNOWN"
    assert engine.update(1, Features(), timestamp=4.0).label == "UNKNOWN"
    assert engine.update(1, Features(), timestamp=5.0).label == "WAVE"

    # FeatureExtractor dt=0 clamping and non-HandLandmarks fallback
    extractor = FeatureExtractor()
    hlm1 = HandLandmarks(make_hand_points((True, True, False, False, False)))
    hlm2 = HandLandmarks(make_hand_points((True, True, False, False, False), wrist=(0.6, 0.75, 0.0)))

    f1 = extractor.extract(hlm1, timestamp=5.0)
    f2 = extractor.extract(hlm2, timestamp=5.0)  # identical timestamp -> dt clamped to 1e-6
    assert math.isfinite(f1.velocities["wrist_speed"])
    assert math.isfinite(f2.velocities["wrist_speed"])
    assert f2.velocities["wrist_speed"] > 0.0

    fallback = extractor.extract(object(), timestamp=6.0)
    assert fallback.distances == {}
    assert fallback.angles == {}
    assert fallback.ratios == {}
    assert fallback.positions == {}


# ---------------------------------------------------------------------------
# Gap-10: packs.hand.static vs classify_hand_gesture & threshold boundaries
# ---------------------------------------------------------------------------


def test_t5_packs_static_vs_enum_classifier_and_threshold_boundaries():
    """Gap-10: All 18 static gestures match classify_hand_gesture, boundary inequalities hold, and packs share predicates."""
    # Custom generic POINTING (index extended, neither up/down/left/right)
    pointing_generic = make_hand_points((False, True, False, False, False))
    pointing_generic[6] = Landmark(0.44, 0.75, 0.0)
    pointing_generic[7] = Landmark(0.43, 0.75, 0.0)
    pointing_generic[8] = Landmark(0.42, 0.75, 0.0)  # dx = 0.02 <= 0.04, y == wrist.y

    ok_pts = make_hand_points((True, False, True, True, True))
    ok_pts[4] = Landmark(ok_pts[8].x - 0.01, ok_pts[8].y, 0.0)
    ok_pts[3] = Landmark((ok_pts[2].x + ok_pts[4].x) / 2.0, (ok_pts[2].y + ok_pts[4].y) / 2.0, 0.0)

    gesture_samples: dict[HandGesture, list[Landmark]] = {
        HandGesture.OK_SIGN: ok_pts,
        HandGesture.PINCH: make_hand_points((False, False, False, False, False), pinch=True),
        HandGesture.POINTING_UP: make_hand_points((False, True, False, False, False), index_dir="up"),
        HandGesture.POINTING_DOWN: make_hand_points((False, True, False, False, False), index_dir="down"),
        HandGesture.POINTING_LEFT: make_hand_points((False, True, False, False, False), index_dir="left"),
        HandGesture.POINTING_RIGHT: make_hand_points((False, True, False, False, False), index_dir="right"),
        HandGesture.THUMBS_UP: make_hand_points((True, False, False, False, False), thumb_up=True),
        HandGesture.THUMBS_DOWN: make_hand_points((True, False, False, False, False), thumb_up=False),
        HandGesture.LOVE_YOU: make_hand_points((True, True, False, False, True)),
        HandGesture.ROCK_ON: make_hand_points((False, True, False, False, True)),
        HandGesture.CALL_ME: make_hand_points((True, False, False, False, True)),
        HandGesture.MIDDLE_FINGER: make_hand_points((False, False, True, False, False)),
        HandGesture.THREE: make_hand_points((False, True, True, True, False)),
        HandGesture.FOUR: make_hand_points((False, True, True, True, True)),
        HandGesture.PEACE_SIGN: make_hand_points((False, True, True, False, False)),
        HandGesture.POINTING: pointing_generic,
        HandGesture.OPEN_HAND: make_hand_points((True, True, True, True, True)),
        HandGesture.CLOSED_FIST: make_hand_points((False, False, False, False, False)),
    }

    assert len(gesture_samples) == 18
    all_enums = list(HandGesture)
    for expected_enum, pts in gesture_samples.items():
        fs = get_fingers_state(pts)
        pack_match = static.pack.classify(pts, fs)
        enum_match = classify_hand_gesture(pts, all_enums)
        assert pack_match is not None, f"static.pack returned None for {expected_enum.name}"
        assert enum_match == expected_enum
        assert pack_match.name == enum_match.name

    # Strict < 0.07 boundary for is_ok_sign & is_pinch
    pts_ok_edge = list(ok_pts)
    idx_tip = pts_ok_edge[8]
    pts_ok_edge[4] = Landmark(idx_tip.x + 0.069, idx_tip.y, 0.0)
    assert is_ok_sign(pts_ok_edge, [True, False, True, True, True]) is True
    pts_ok_edge[4] = Landmark(idx_tip.x + 0.07, idx_tip.y, 0.0)
    assert is_ok_sign(pts_ok_edge, [True, False, True, True, True]) is False

    pts_pinch_edge = make_hand_points((False, False, False, False, False))
    pts_pinch_edge[4] = Landmark(pts_pinch_edge[8].x + 0.069, pts_pinch_edge[8].y, 0.0)
    assert is_pinch(pts_pinch_edge, [False, False, False, False, False]) is True
    pts_pinch_edge[4] = Landmark(pts_pinch_edge[8].x + 0.07, pts_pinch_edge[8].y, 0.0)
    assert is_pinch(pts_pinch_edge, [False, False, False, False, False]) is False

    # Strict > 0.04 boundary for is_pointing_left & is_pointing_right
    pts_dir = list(pointing_generic)
    pip = pts_dir[6]
    pts_dir[8] = Landmark(pip.x - 0.04, pip.y, 0.0)
    assert is_pointing_left(pts_dir, [False, True, False, False, False]) is False
    pts_dir[8] = Landmark(pip.x - 0.041, pip.y, 0.0)
    assert is_pointing_left(pts_dir, [False, True, False, False, False]) is True

    pts_dir[8] = Landmark(pip.x + 0.04, pip.y, 0.0)
    assert is_pointing_right(pts_dir, [False, True, False, False, False]) is False
    pts_dir[8] = Landmark(pip.x + 0.041, pip.y, 0.0)
    assert is_pointing_right(pts_dir, [False, True, False, False, False]) is True

    # Equal y boundary for is_thumbs_up & is_thumbs_down
    pts_thumb = make_hand_points((True, False, False, False, False), thumb_up=True)
    pts_thumb[4] = Landmark(pts_thumb[4].x, pts_thumb[2].y, 0.0)
    assert is_thumbs_up(pts_thumb, [True, False, False, False, False]) is False
    assert is_thumbs_down(pts_thumb, [True, False, False, False, False]) is False

    # Shared predicate equivalence across numbers, asl, and mudras.basic
    assert numbers.ZERO.detect is is_closed_fist
    assert numbers.ONE.detect is is_pointing
    assert numbers.TWO.detect is is_peace_sign
    assert numbers.THREE.detect is is_three
    assert numbers.FOUR.detect is is_four
    assert numbers.FIVE.detect is is_open_hand
    assert numbers.SIX.detect is is_call_me
    assert numbers.NINE.detect is is_pinch

    assert asl.B.detect is is_four
    assert asl.F.detect is is_ok_sign
    assert asl.W.detect is is_three
    assert asl.Y.detect is is_call_me

    assert mudras.MUSHTI.detect is is_closed_fist
    assert mudras.SIKHARA.detect is is_thumbs_up
    assert mudras.KAPITTHA.detect is is_pinch
    assert mudras.SIMHAMUKHA.detect is is_love_you


# ---------------------------------------------------------------------------
# Gap-11: cli.cmd_benchmark & cli.cmd_demo cleanup on mid-run error
# ---------------------------------------------------------------------------


def test_t5_cli_benchmark_and_demo_cleanup_on_error(
    fake_mediapipe_tasks, headless_cv2, monkeypatch: pytest.MonkeyPatch
):
    """Gap-11: CLI benchmark and demo close all created models even when mid-run errors occur."""
    monkeypatch.setattr(
        PoseModel,
        "process",
        lambda self, image: (_ for _ in ()).throw(RuntimeError("benchmark mid-run failure")),
    )
    with pytest.raises(RuntimeError, match="benchmark mid-run failure"):
        cli.cmd_benchmark(SimpleNamespace(frames=2))

    assert len(fake_mediapipe_tasks.hand_instances) == 1
    assert len(fake_mediapipe_tasks.face_instances) == 1
    assert len(fake_mediapipe_tasks.pose_instances) == 1
    assert fake_mediapipe_tasks.hand_instances[0].close_calls == 1
    assert fake_mediapipe_tasks.face_instances[0].close_calls == 1
    assert fake_mediapipe_tasks.pose_instances[0].close_calls == 1

    # Demo: failing camera inside Camera.run() triggers Vision.__exit__ -> closes hand model
    headless_cv2.set_capture_factory(lambda src: FakeVideoCapture([], opened=False, source=src))
    with pytest.raises(CameraError):
        cli.cmd_demo(
            SimpleNamespace(
                model="hand",
                pack="static",
                camera=0,
                width=320,
                height=240,
                enhance=False,
            )
        )

    assert len(fake_mediapipe_tasks.hand_instances) == 2
    assert fake_mediapipe_tasks.hand_instances[1].close_calls == 1


# ---------------------------------------------------------------------------
# Gap-12: MediaPipeLandmarkerDetector directory error, __cause__, mp_image, close error
# ---------------------------------------------------------------------------


def test_t5_mediapipe_detector_dir_cause_mp_image_and_close_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Gap-12: Detector handles directories, wraps OSError with __cause__, bypasses cvtColor for mp.Image, and recovers from close error."""
    import gestures.models.mediapipe_detector as det_mod

    class _DummyLandmarkerCls:
        @staticmethod
        def create_from_options(_options):
            return SimpleNamespace(detect=lambda img: img, close=lambda: None)

    # Directory path raises ModelLoadError
    with pytest.raises(ModelLoadError):
        MediaPipeLandmarkerDetector(
            tmp_path,
            landmarker_cls=_DummyLandmarkerCls,
            options_factory=lambda base, mode: (base, mode),
        )

    model_file = tmp_path / "model.task"
    model_file.write_bytes(b"weights")

    # create_from_options OSError wraps in ModelLoadError with __cause__
    class _FailingLandmarkerCls:
        @staticmethod
        def create_from_options(_options):
            raise OSError("corrupt asset")

    with pytest.raises(ModelLoadError) as exc_info:
        MediaPipeLandmarkerDetector(
            model_file,
            landmarker_cls=_FailingLandmarkerCls,
            options_factory=lambda base, mode: (base, mode),
        )
    assert isinstance(exc_info.value.__cause__, OSError)

    # mp_image / mp.Image direct pass-through bypasses cv2.cvtColor, and close error resilience
    cvt_calls = 0

    def spy_cvt_color(*args, **kwargs):
        nonlocal cvt_calls
        cvt_calls += 1
        return cv2.cvtColor(*args, **kwargs)

    monkeypatch.setattr(det_mod.cv2, "cvtColor", spy_cvt_color)

    class _CloseErrorLandmarker:
        def __init__(self) -> None:
            self.seen: list[Any] = []

        def detect(self, mp_img: Any) -> str:
            self.seen.append(mp_img)
            return "ok"

        def close(self) -> None:
            raise RuntimeError("backend close error")

    backend = _CloseErrorLandmarker()

    class _WrappedLandmarkerCls:
        @staticmethod
        def create_from_options(_options):
            return backend

    det = MediaPipeLandmarkerDetector(
        model_file,
        landmarker_cls=_WrappedLandmarkerCls,
        options_factory=lambda base, mode: (base, mode),
    )

    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((8, 8, 3), dtype=np.uint8))
    assert det.detect(None, mp_image=mp_img) == "ok"
    assert det.detect(mp_img) == "ok"
    assert cvt_calls == 0
    assert backend.seen == [mp_img, mp_img]

    with pytest.raises(RuntimeError, match="backend close error"):
        det.close()

    assert det._closed is True
    assert det.detector is None
    det.close()  # idempotent second close does not raise
    with pytest.raises(RuntimeError, match="closed detector"):
        det.detect(np.zeros((8, 8, 3), dtype=np.uint8))
