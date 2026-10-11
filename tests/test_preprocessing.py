"""Unit and integration tests for lighting correction and noise reduction."""

from types import SimpleNamespace
import numpy as np

from gestures.core.base_model import BaseVisionModel
from gestures.core.config import VisionConfig
from gestures.core.frame import Frame
from gestures.core.result import VisionResult
from gestures.pipeline.pipeline import VisionPipeline
from gestures.preprocessing.enhancer import ImageEnhancer, LightingAndNoiseReducer
from gestures.preprocessing.lighting import (
    CLAHEEnhancer,
    GammaCorrector,
    LightingEnhancer,
    adjust_gamma,
    apply_clahe,
    auto_contrast,
    auto_gamma,
)
from gestures.preprocessing.noise import (
    NoiseReducer,
    reduce_noise_bilateral,
    reduce_noise_gaussian,
    reduce_noise_median,
)
from gestures.registry import model_registry
from gestures.vision import Vision


def test_apply_clahe_expands_dynamic_range():
    # Low-contrast image centered around 100
    low_contrast = np.full((100, 100, 3), 100, dtype=np.uint8)
    low_contrast[30:70, 30:70, :] = 110  # Subtle 10-level square

    enhanced = apply_clahe(low_contrast, clip_limit=3.0)

    assert enhanced.shape == (100, 100, 3)
    assert enhanced.dtype == np.uint8
    # Contrast difference between outer and inner region should increase
    original_diff = abs(int(low_contrast[50, 50, 0]) - int(low_contrast[10, 10, 0]))
    enhanced_diff = abs(int(enhanced[50, 50, 0]) - int(enhanced[10, 10, 0]))
    assert enhanced_diff > original_diff


def test_apply_clahe_supports_grayscale_and_bgra():
    gray = np.full((80, 80), 100, dtype=np.uint8)
    gray[20:60, 20:60] = 120
    enhanced_gray = apply_clahe(gray)
    assert enhanced_gray.shape == (80, 80)

    bgra = np.full((60, 60, 4), 100, dtype=np.uint8)
    bgra[:, :, 3] = 255  # Solid alpha
    enhanced_bgra = apply_clahe(bgra)
    assert enhanced_bgra.shape == (60, 60, 4)
    assert np.all(enhanced_bgra[:, :, 3] == 255)


def test_adjust_gamma_brightens_and_darkens():
    img = np.full((50, 50, 3), 100, dtype=np.uint8)

    brightened = adjust_gamma(img, gamma=1.8)
    assert np.mean(brightened) > np.mean(img)

    darkened = adjust_gamma(img, gamma=0.6)
    assert np.mean(darkened) < np.mean(img)


def test_auto_gamma_centers_extreme_luminance():
    dark_img = np.full((50, 50, 3), 30, dtype=np.uint8)
    bright_img = np.full((50, 50, 3), 220, dtype=np.uint8)

    corrected_dark = auto_gamma(dark_img, target_mean=128.0)
    corrected_bright = auto_gamma(bright_img, target_mean=128.0)

    assert np.mean(corrected_dark) > np.mean(dark_img)
    assert np.mean(corrected_bright) < np.mean(bright_img)


def test_auto_contrast_stretches_narrow_histogram():
    narrow = np.full((60, 60, 3), 100, dtype=np.uint8)
    narrow[0:30, :, :] = 80
    narrow[30:60, :, :] = 120

    stretched = auto_contrast(narrow, clip_percentile=1.0)
    assert stretched.min() < narrow.min()
    assert stretched.max() > narrow.max()


def test_noise_reduction_bilateral_preserves_edges_and_smooths():
    np.random.seed(42)
    # Step image with sharp boundary at column 50
    base = np.zeros((100, 100, 3), dtype=np.float32)
    base[:, 50:, :] = 200.0

    # Add noise
    noise = np.random.normal(0, 15, base.shape)
    noisy = np.clip(base + noise, 0, 255).astype(np.uint8)

    denoised = reduce_noise_bilateral(noisy, d=7, sigma_color=50, sigma_space=50)

    # Flat region variance should be reduced
    flat_noisy_std = np.std(noisy[:, :40, 0])
    flat_denoised_std = np.std(denoised[:, :40, 0])
    assert flat_denoised_std < flat_noisy_std

    # Sharp boundary across the step edge should still be maintained
    edge_diff = abs(int(denoised[50, 60, 0]) - int(denoised[50, 40, 0]))
    assert edge_diff > 120


def test_noise_reduction_median_removes_salt_and_pepper():
    clean = np.full((50, 50, 3), 100, dtype=np.uint8)
    noisy = clean.copy()
    # Add salt and pepper spikes
    noisy[10, 10] = 255
    noisy[20, 20] = 0

    filtered = reduce_noise_median(noisy, ksize=3)
    assert filtered[10, 10, 0] < 200
    assert filtered[20, 20, 0] > 50


def test_image_enhancer_composite_runs_both_stages():
    np.random.seed(42)
    dark_noisy = np.random.normal(40, 10, (80, 80, 3))
    dark_noisy = np.clip(dark_noisy, 0, 255).astype(np.uint8)

    enhancer = ImageEnhancer(denoise=True, lighting=True, auto_gamma=True)
    enhanced = enhancer.process(dark_noisy)

    assert enhanced.shape == dark_noisy.shape
    assert enhanced.dtype == np.uint8
    # Luminance should increase and noise should be smoothed
    assert np.mean(enhanced) > np.mean(dark_noisy)

    # Alias check
    alias_enhancer = LightingAndNoiseReducer()
    assert isinstance(alias_enhancer, ImageEnhancer)


def test_vision_config_auto_wires_preprocessor_in_model():
    class DummyModel(BaseVisionModel):
        def load_model(self):
            pass

        def detect(self, image):
            return VisionResult(detected=True, confidence=[float(np.mean(image))])

    config = VisionConfig(lighting_correction=True, noise_reduction=True)
    model = DummyModel(model_path=None, config=config)

    assert len(model.preprocessors) == 1
    assert isinstance(model.preprocessors[0], ImageEnhancer)
    assert model.preprocessors[0].denoise_enabled is True
    assert model.preprocessors[0].lighting_enabled is True


def test_frame_enhanced_method():
    img = np.full((50, 50, 3), 30, dtype=np.uint8)
    frame = Frame(image=img, frame_id=7, source="test_source")

    enhanced_frame = frame.enhanced(lighting=True, denoise=True, auto_gamma=True)
    assert isinstance(enhanced_frame, Frame)
    assert enhanced_frame.frame_id == 7
    assert enhanced_frame.source == "test_source"
    assert np.mean(enhanced_frame.image) > np.mean(frame.image)


def test_vision_pipeline_global_preprocessors():
    class MockModel(BaseVisionModel):
        def load_model(self):
            pass

        def detect(self, image):
            return VisionResult(detected=True, confidence=[float(np.mean(image))])

        def draw(self, image, result):
            return image

    model = MockModel(model_path=None, config=VisionConfig())
    dark_frame = np.full((40, 40, 3), 30, dtype=np.uint8)

    pipeline = VisionPipeline(
        models={"mock": model},
        lighting=True,
        denoise=True,
    )

    results = pipeline.process(dark_frame)
    # The image seen by model should have been enhanced
    assert results["mock"].confidence[0] > 30.0


def test_vision_facade_configures_lighting_and_noise_flags():
    original_factory = model_registry.get_factory("hand")

    def fake_hand_model(*, config, **_kwargs):
        return type("FakeHandModel", (), {"config": config})()

    model_registry.register("hand", fake_hand_model, overwrite=True)
    try:
        vision = Vision.hand(lighting_correction=True, noise_reduction=True)
        config = vision.model().config
        assert config.lighting_correction is True
        assert config.noise_reduction is True

        vision2 = Vision.hand(enhance_image=True)
        config2 = vision2.model().config
        assert config2.enhance_image is True
        assert config2.lighting_correction is True
        assert config2.noise_reduction is True
    finally:
        model_registry.register("hand", original_factory, overwrite=True)
