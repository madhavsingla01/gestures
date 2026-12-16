"""Root-level thorough tests for gestures.drawing and gestures.preprocessing."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

import gestures.drawing as drawing_pkg
from gestures.core.config import VisionConfig
from gestures.core.result import VisionResult
from gestures.core.types import Landmark
from gestures.drawing.common import landmark_anchor, resolve_style_color
from gestures.drawing.diagnostics import (
    draw_diagnostics_hud,
    draw_world_landmarks_3d_projection,
    export_annotated_image,
)
from gestures.drawing.face_drawer import draw_face_results
from gestures.drawing.hand_drawer import draw_hand_results
from gestures.drawing.overlay_drawer import UIComponent
from gestures.drawing.pose_drawer import draw_pose_results
from gestures.preprocessing.enhancer import ImageEnhancer
from gestures.preprocessing.lighting import (
    CLAHEEnhancer,
    GammaCorrector,
    adjust_gamma,
    apply_clahe,
    auto_contrast,
    auto_gamma,
)
from gestures.preprocessing.noise import NoiseReducer, reduce_noise_gaussian, reduce_noise_median


def test_drawing_exports_common_diagnostics_and_drawers(tmp_path: Path, monkeypatch) -> None:
    assert "HandRenderer" in dir(drawing_pkg)
    with pytest.raises(AttributeError):
        _ = drawing_pkg.DOES_NOT_EXIST  # type: ignore[attr-defined]

    assert landmark_anchor([], 100, 100) is None
    assert resolve_style_color(object(), "missing_a", (1, 2, 3), fallback_attr="missing_b") == (1, 2, 3)

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    hud = draw_diagnostics_hud(img, fps=24.0)
    assert hud.shape == img.shape
    proj = draw_world_landmarks_3d_projection([])
    assert proj.shape == (320, 320, 3)

    import gestures.drawing.diagnostics as diag_mod
    monkeypatch.setattr(diag_mod.cv2, "imwrite", lambda *_a: False)
    with pytest.raises(OSError, match="Failed to export"):
        export_annotated_image(img, tmp_path / "out.png")

    with pytest.raises(TypeError):
        UIComponent()  # type: ignore[abstract]

    # Empty landmark groups inside detected results should be safely skipped.
    cfg = VisionConfig(landmark=True, connections=True, bbox=True, annotations=True)
    res_empty_group = VisionResult(detected=True, landmarks=[[]])
    assert draw_face_results(img, res_empty_group, cfg).shape == img.shape
    assert draw_hand_results(img, res_empty_group, cfg).shape == img.shape
    assert draw_pose_results(img, res_empty_group, cfg).shape == img.shape

    # Pose drawer with string action label
    pose_lms = [Landmark(0.5, 0.5, 0.0) for _ in range(33)]
    res_pose_str = VisionResult(detected=True, landmarks=[pose_lms], gesture=["WAVE"])
    assert draw_pose_results(img, res_pose_str, cfg).shape == img.shape


def test_preprocessing_edge_cases() -> None:
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    img = np.full((16, 16, 3), 80, dtype=np.uint8)

    assert ImageEnhancer().process("not_an_image") == "not_an_image"
    assert apply_clahe(empty).size == 0
    assert adjust_gamma(empty, gamma=1.5).size == 0
    with pytest.raises(ValueError, match="greater than 0"):
        adjust_gamma(img, gamma=0.0)
    assert auto_gamma(empty).size == 0
    assert auto_gamma(np.zeros((8, 8, 3), dtype=np.uint8)).shape == (8, 8, 3)
    assert auto_contrast(empty).size == 0
    assert auto_contrast(np.zeros((8, 8, 3), dtype=np.uint8)).shape == (8, 8, 3)
    assert auto_contrast(np.zeros((8, 8), dtype=np.uint8)).shape == (8, 8)
    assert CLAHEEnhancer().process("raw") == "raw"
    assert GammaCorrector(auto=True).process(img).shape == img.shape
    assert GammaCorrector(auto=False, gamma=1.2).process("raw") == "raw"

    assert reduce_noise_gaussian(empty).size == 0
    assert reduce_noise_median(empty).size == 0
    assert NoiseReducer(method="gaussian").process(img).shape == img.shape
    assert NoiseReducer(method="median").process(img).shape == img.shape
    assert NoiseReducer(method="bilateral").process(empty).size == 0
    assert NoiseReducer(method="unknown").process(img).shape == img.shape
