"""E2E tests for Capability Area A3: VisionPipeline, Preprocessing & Buffers."""

from __future__ import annotations

import numpy as np
import pytest

from gestures import (
    BaseVisionModel,
    CLAHEEnhancer,
    CallablePostprocessor,
    CallablePreprocessor,
    FaceModel,
    Frame,
    FrameBuffer,
    GammaCorrector,
    HandModel,
    ImageEnhancer,
    LightingAndNoiseReducer,
    LightingEnhancer,
    NoiseReducer,
    PoseModel,
    VisionConfig,
    VisionPipeline,
    VisionResult,
    adjust_gamma,
    apply_clahe,
    auto_contrast,
    auto_gamma,
    reduce_noise_bilateral,
    reduce_noise_gaussian,
    reduce_noise_median,
)
from gestures.packs import static
from tests.e2e.helpers import (
    make_bgra_frame,
    make_bgr_frame,
    make_face_points,
    make_hand_points,
    make_low_contrast_noisy_frame,
    make_pose_points,
    mp_face_payload,
    mp_hand_payload,
    mp_pose_payload,
)


# ---------------------------------------------------------------------------
# Tier 1 — Happy-Path Capability Verification (6 tests)
# ---------------------------------------------------------------------------


def test_vision_pipeline_single_and_multi_model_process(fake_mediapipe_tasks):
    """T1-A3-1: VisionPipeline handles single and multi-model inference on ndarray and Frame."""
    fake_mediapipe_tasks.set_hand_sequence(
        [
            mp_hand_payload([make_hand_points((True, False, False, False, False))]),
            mp_hand_payload([make_hand_points((False, True, True, False, False))]),
        ]
    )
    fake_mediapipe_tasks.set_face_sequence(
        [mp_face_payload([make_face_points()], [{"mouthSmileLeft": 0.9, "mouthSmileRight": 0.9}])]
    )
    fake_mediapipe_tasks.set_pose_sequence(
        [mp_pose_payload([make_pose_points("standing")])]
    )

    cfg = VisionConfig(landmark=True, bbox=True, gesture=True)
    hand = HandModel(config=cfg, gesture_pack=static.pack)
    face = FaceModel(config=cfg)
    pose = PoseModel(config=cfg)
    try:
        single = VisionPipeline({"hand": hand}, buffer_size=5)
        single_res = single.process(make_bgr_frame())
        assert single_res["hand"].detected is True
        assert single_res["hand"].gesture[0].name == "THUMBS_UP"
        assert len(single.buffer) == 1

        multi = VisionPipeline({"hand": hand, "face": face, "pose": pose}, buffer_size=5)
        raw_img = make_bgr_frame()
        multi_res = multi.process(raw_img)
        assert set(multi_res.keys()) == {"hand", "face", "pose"}
        assert multi_res["hand"].detected is True
        assert multi_res["hand"].gesture[0].name == "PEACE_SIGN"
        assert multi_res["face"].detected is True
        assert multi_res["pose"].detected is True
        assert len(multi.buffer) == 1
    finally:
        hand.close()
        face.close()
        pose.close()


def test_vision_pipeline_process_frame_annotates_without_mutating_input(
    fake_mediapipe_tasks,
):
    """T1-A3-2: process_frame draws annotations onto output while leaving caller input intact."""
    fake_mediapipe_tasks.set_hand_sequence(
        [mp_hand_payload([make_hand_points((True, True, True, True, True))])]
    )
    cfg = VisionConfig(landmark=True, bbox=True, gesture=True, annotations=True)
    with HandModel(config=cfg, gesture_pack=static.pack) as hand:
        pipeline = VisionPipeline({"hand": hand})
        raw = make_bgr_frame(200, 160, value=15)
        raw_copy = raw.copy()

        annotated = pipeline.process_frame(raw)
        assert isinstance(annotated, np.ndarray)
        assert annotated.shape == raw.shape
        assert annotated.dtype == np.uint8
        assert np.array_equal(raw, raw_copy)
        assert not np.array_equal(annotated, raw)


def test_frame_and_frame_buffer_sliding_window_metrics():
    """T1-A3-3: Frame and FrameBuffer compute shape, copies, enhancements, and FPS metrics."""
    img = make_bgr_frame(80, 60, value=30)
    f0 = Frame(image=img, frame_id=0, timestamp=10.0, fps=30.0, source="test")
    assert f0.shape == (60, 80, 3)
    assert f0.dtype == np.uint8
    assert np.array_equal(np.asarray(f0), img)

    copied = f0.copy()
    copied.image[0, 0] = [255, 255, 255]
    assert not np.array_equal(f0.image[0, 0], [255, 255, 255])

    enhanced = f0.enhanced(lighting=True, denoise=True, auto_gamma=True)
    assert enhanced.frame_id == 0
    assert enhanced.source == "test"
    assert float(np.mean(enhanced.image)) > float(np.mean(f0.image))

    buf = FrameBuffer(max_size=3)
    f1 = Frame(image=img, frame_id=1, timestamp=10.5)
    f2 = Frame(image=img, frame_id=2, timestamp=11.0)
    f3 = Frame(image=img, frame_id=3, timestamp=11.5)
    for frm in (f0, f1, f2, f3):
        buf.push(frm)

    assert len(buf) == 3
    assert buf.oldest is f1
    assert buf.latest is f3
    assert buf.duration == pytest.approx(1.0)
    assert buf.avg_fps == pytest.approx(2.0)
    assert buf.is_ready(3) is True
    assert [f.frame_id for f in buf.last(2)] == [2, 3]

    buf.clear()
    assert len(buf) == 0


def test_lighting_enhancers_clahe_gamma_and_auto_contrast():
    """T1-A3-4: Lighting enhancers improve luminance/contrast on BGR and BGRA frames."""
    dark = make_low_contrast_noisy_frame(120, 90)
    clahe_out = CLAHEEnhancer(clip_limit=3.0).process(dark)
    assert clahe_out.shape == dark.shape
    assert float(np.std(clahe_out)) > float(np.std(dark))

    gamma_bright = GammaCorrector(gamma=1.8).process(dark)
    assert float(np.mean(gamma_bright)) > float(np.mean(dark))

    auto_gamma_out = auto_gamma(dark, target_mean=128.0)
    assert float(np.mean(auto_gamma_out)) > float(np.mean(dark))

    balanced = LightingEnhancer(method="balanced", target_mean=128.0).process(dark)
    assert float(np.mean(balanced)) > float(np.mean(dark))

    contrast_out = auto_contrast(dark, clip_percentile=1.0)
    assert int(contrast_out.max()) > int(dark.max())

    bgra = make_bgra_frame(80, 80, alpha=177)
    bgra_clahe = apply_clahe(bgra)
    assert bgra_clahe.shape == bgra.shape
    assert np.all(bgra_clahe[:, :, 3] == 177)


def test_noise_reducers_and_composite_image_enhancer():
    """T1-A3-5: NoiseReducer modes and ImageEnhancer smooth noise while preserving edges."""
    rng = np.random.default_rng(7)
    step = np.zeros((100, 100, 3), dtype=np.float32)
    step[:, 50:, :] = 200.0
    noisy = np.clip(step + rng.normal(0, 18, step.shape), 0, 255).astype(np.uint8)

    bilat = NoiseReducer(method="bilateral", d=7, sigma_color=60, sigma_space=60).process(noisy)
    assert float(np.std(bilat[:, :40, 0])) < float(np.std(noisy[:, :40, 0]))
    assert abs(int(bilat[50, 65, 0]) - int(bilat[50, 35, 0])) > 120

    gauss = reduce_noise_gaussian(noisy, kernel_size=(4, 4))  # even kernel auto-adjusted
    assert gauss.shape == noisy.shape
    assert float(np.std(gauss[:, :40, 0])) < float(np.std(noisy[:, :40, 0]))

    impulse = np.full((50, 50, 3), 100, dtype=np.uint8)
    impulse[15, 15] = 255
    impulse[30, 30] = 0
    med = reduce_noise_median(impulse, ksize=4)
    assert med[15, 15, 0] < 200
    assert med[30, 30, 0] > 50

    low_contrast = make_low_contrast_noisy_frame()
    enhancer = ImageEnhancer(denoise=True, lighting=True, auto_gamma=True)
    assert isinstance(LightingAndNoiseReducer(), ImageEnhancer)
    enhanced = enhancer.process(low_contrast)
    assert enhanced.shape == low_contrast.shape
    assert enhanced.dtype == np.uint8
    assert not np.array_equal(enhanced, low_contrast)
    assert float(np.mean(enhanced)) > float(np.mean(low_contrast)) + 20.0


def test_pipeline_preprocessors_and_model_postprocessors_order():
    """T1-A3-6: Pipeline preprocessors and model postprocessors run in declared order."""
    trace: list[str] = []

    class _ProbeModel(BaseVisionModel):
        task_name = "probe"

        def load_model(self) -> None:
            self.seen_mean: float | None = None

        def detect(self, image: np.ndarray) -> VisionResult:
            self.seen_mean = float(np.mean(image))
            trace.append("detect")
            return VisionResult(detected=True, confidence=[self.seen_mean])

        def draw(self, image: np.ndarray, result: VisionResult, copy: bool = True) -> np.ndarray:
            return image.copy() if copy else image

    def add_five(img: np.ndarray) -> np.ndarray:
        trace.append("pre_custom")
        return np.clip(img.astype(np.int16) + 5, 0, 255).astype(np.uint8)

    def post_tag(res: VisionResult) -> VisionResult:
        trace.append("post_custom")
        res.handedness = ["Verified"]
        return res

    model = _ProbeModel(
        model_path=None,
        config=VisionConfig(),
        postprocessors=[CallablePostprocessor(post_tag)],
    )
    pipeline = VisionPipeline(
        {"probe": model},
        preprocessors=[CallablePreprocessor(add_five)],
        lighting=True,
        denoise=True,
    )
    dark = np.full((48, 48, 3), 25, dtype=np.uint8)
    out = pipeline.process(dark)

    assert trace == ["pre_custom", "detect", "post_custom"]
    assert out["probe"].handedness == ["Verified"]
    # add_five alone yields 30.0; ImageEnhancer(lighting=True, denoise=True) raises it strictly higher.
    assert model.seen_mean is not None and model.seen_mean > 32.0

    # Independent sub-check without custom add_five so no-op ImageEnhancer cannot hide behind add_five.
    model_only = _ProbeModel(model_path=None, config=VisionConfig())
    enhance_only_pipeline = VisionPipeline({"probe": model_only}, lighting=True, denoise=True)
    noisy = make_low_contrast_noisy_frame(80, 60)
    enhance_only_pipeline.process(noisy)
    assert model_only.seen_mean is not None
    assert model_only.seen_mean > float(np.mean(noisy)) + 5.0


# ---------------------------------------------------------------------------
# Tier 2 — Boundary, Corner-Case & Error Handling (6 tests)
# ---------------------------------------------------------------------------


def test_empty_pipeline_handles_raw_array_and_frame():
    """T2-A3-1: Empty VisionPipeline handles raw arrays and Frame objects safely."""
    pipeline = VisionPipeline()
    raw = make_bgr_frame(64, 48, value=90)
    assert pipeline.process(raw) == {}
    assert len(pipeline.buffer) == 1

    frame = Frame.from_image(raw, source="empty_test")
    out_img = pipeline.process_frame(frame)
    assert np.array_equal(out_img, raw)
    assert len(pipeline.buffer) == 2


def test_frame_buffer_empty_single_overflow_and_negative_last():
    """T2-A3-2: FrameBuffer enforces max_size >= 1, last(n >= 0), and safe empty metrics."""
    with pytest.raises(ValueError):
        FrameBuffer(max_size=0)
    with pytest.raises(ValueError):
        FrameBuffer(max_size=-1)

    buf = FrameBuffer(max_size=2)
    assert buf.latest is None
    assert buf.oldest is None
    assert buf.duration == 0.0
    assert buf.avg_fps == 0.0
    assert buf.last(0) == []
    assert buf.is_ready(1) is False

    with pytest.raises(ValueError):
        buf.last(-1)

    img = make_bgr_frame(32, 32)
    buf.push(Frame(image=img, frame_id=1, timestamp=5.0))
    assert buf.duration == 0.0
    assert buf.avg_fps == 0.0

    # Zero delta timestamp must not divide by zero
    buf.push(Frame(image=img, frame_id=2, timestamp=5.0))
    assert buf.duration == 0.0
    assert buf.avg_fps == 0.0

    # Overflow evicts oldest frame
    buf.push(Frame(image=img, frame_id=3, timestamp=6.0))
    assert len(buf) == 2
    assert [f.frame_id for f in buf] == [2, 3]


def test_pipeline_model_missing_draw_or_mp_image_kwarg_fallback(fake_mediapipe_tasks):
    """T2-A3-3: VisionPipeline accommodates minimal models lacking mp_image or copy kwargs."""

    class _MinimalModel:
        def __init__(self) -> None:
            self.processed = 0
            self.drawn = 0

        def process(self, image: np.ndarray) -> VisionResult:
            self.processed += 1
            return VisionResult(detected=True)

        def draw(self, image: np.ndarray, _result: VisionResult) -> np.ndarray:
            self.drawn += 1
            return image

    minimal = _MinimalModel()
    with HandModel(config=VisionConfig()) as real_hand:
        pipeline = VisionPipeline({"hand": real_hand, "minimal": minimal})  # type: ignore[dict-item]
        img = make_bgr_frame(100, 100)
        res = pipeline.process(img)
        assert set(res.keys()) == {"hand", "minimal"}
        assert minimal.processed == 1

        out = pipeline.process_frame(img)
        assert out.shape == img.shape
        assert minimal.drawn == 1


def test_preprocessing_invalid_gamma_and_zero_variance_image():
    """T2-A3-4: Invalid gamma raises ValueError; uniform zero/255 frames avoid NaNs."""
    img = make_bgr_frame(40, 40, value=100)

    with pytest.raises(ValueError):
        adjust_gamma(img, gamma=0.0)
    with pytest.raises(ValueError):
        adjust_gamma(img, gamma=-1.5)

    # Unknown NoiseReducer method safely falls back without crashing
    fallback = NoiseReducer(method="unknown_method").process(img)
    assert fallback.shape == img.shape

    for fill_val in (0, 255):
        flat = np.full((32, 32, 3), fill_val, dtype=np.uint8)
        for fn in (apply_clahe, auto_gamma, auto_contrast):
            out = fn(flat)
            assert out.shape == flat.shape
            assert out.dtype == np.uint8
            assert not np.isnan(out).any()

    empty = np.array([], dtype=np.uint8)
    assert apply_clahe(empty).size == 0
    assert reduce_noise_bilateral(empty).size == 0


def test_preprocessing_handles_tiny_and_grayscale_and_bgra_images():
    """T2-A3-5: Preprocessing preserves shape, dtype, and alpha across tiny/gray/BGRA frames."""
    tiny = make_bgr_frame(8, 8, value=60)
    gray = np.full((32, 32), 75, dtype=np.uint8)
    gray[8:24, 8:24] = 110
    bgra = make_bgra_frame(32, 32, alpha=145)

    enhancer = ImageEnhancer(denoise=True, lighting=True, auto_gamma=True)

    tiny_out = enhancer.process(tiny)
    assert tiny_out.shape == (8, 8, 3) and tiny_out.dtype == np.uint8

    gray_out = enhancer.process(gray)
    assert gray_out.shape == (32, 32) and gray_out.dtype == np.uint8

    bgra_out = enhancer.process(bgra)
    assert bgra_out.shape == (32, 32, 4) and bgra_out.dtype == np.uint8
    assert np.all(bgra_out[:, :, 3] == 145)

    assert reduce_noise_bilateral(bgra)[:, :, 3].tolist() == bgra[:, :, 3].tolist()


def test_non_callable_processor_raises_type_error():
    """T2-A3-6: Non-callable objects without .process() raise TypeError in pipeline/model."""
    bad_pipeline = VisionPipeline(preprocessors=[12345])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        bad_pipeline.process(make_bgr_frame(32, 32))

    class _SimpleModel(BaseVisionModel):
        def load_model(self) -> None:
            pass

        def detect(self, image: np.ndarray) -> VisionResult:
            return VisionResult(detected=True)

    bad_model = _SimpleModel(
        model_path=None,
        config=VisionConfig(),
        postprocessors=["not-a-processor"],  # type: ignore[list-item]
    )
    with pytest.raises(TypeError):
        bad_model.infer(make_bgr_frame(32, 32))
