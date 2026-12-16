"""Tests for Phase 09 — Multimodal Fusion, Spatial Relations & Diagnostics."""

from __future__ import annotations

import pytest

from gestures.core.result import VisionResult
from gestures.core.types import Landmark
from gestures.fusion import (
    CompositeGestureRule,
    ModalityConfidenceCalibrator,
    ModalityObservation,
    MultimodalFusionEngine,
)


def test_multimodal_fusion_aligned_composite_and_missing_modality():
    calibrator = ModalityConfidenceCalibrator({"hand": (2.0, -0.5), "face": (2.0, -0.5)})
    engine = MultimodalFusionEngine(
        expected_modalities=("hand", "face", "pose"),
        tolerance_ms=100.0,
        calibrator=calibrator,
    )
    engine.register_rule(
        CompositeGestureRule(
            name="WAVE_SMILE_GREETING",
            required_modalities=("hand", "face"),
            predicate=lambda obs, spatial: 0.9 if (
                obs["hand"].resolved_label() == "OPEN_HAND"
                and obs["face"].resolved_label() == "SMILE"
                and spatial["hand_near_face"]
            ) else 0.0,
            min_confidence=0.6,
        )
    )

    hand_res = VisionResult(
        detected=True,
        landmarks=[[Landmark(0.50, 0.45, 0.0)]],
        gesture=["OPEN_HAND"],
        confidence=[0.9],
        track_ids=[1],
    )
    face_res = VisionResult(
        detected=True,
        landmarks=[[Landmark(0.48, 0.42, 0.0), Landmark(0.55, 0.50, 0.0)]],
        gesture=["SMILE"],
        confidence=[0.85],
        track_ids=[2],
    )

    # Pose missing intentionally -> must not crash and must preserve None in early_features
    out = engine.fuse(
        [
            ModalityObservation("hand", hand_res, timestamp=1.00),
            ModalityObservation("face", face_res, timestamp=1.04),
        ]
    )
    assert "WAVE_SMILE_GREETING" in out.labels
    assert out.diagnostics.contributing_modalities == ("face", "hand")
    assert out.diagnostics.missing_modalities == ("pose",)
    assert out.early_features["pose.present"] == 0.0
    assert out.early_features["pose.confidence"] is None
    assert out.diagnostics.spatial_relations["hand_near_face"] is True
    assert len(out.person_groups) == 1


def test_misaligned_and_single_modality_fallback():
    engine = MultimodalFusionEngine(expected_modalities=("hand", "face"), tolerance_ms=50.0)
    hand_res = VisionResult(detected=True, landmarks=[[Landmark(0.2, 0.3)]], gesture=["THUMBS_UP"], confidence=[0.9])
    stale_face = VisionResult(detected=True, landmarks=[[Landmark(0.5, 0.5)]], gesture=["SMILE"], confidence=[0.9])

    out = engine.fuse(
        [
            ModalityObservation("hand", hand_res, timestamp=2.00),
            ModalityObservation("face", stale_face, timestamp=1.50),
        ]
    )
    assert out.diagnostics.contributing_modalities == ("hand",)
    assert "face" in out.diagnostics.rejected_modalities
    assert "THUMBS_UP" in out.labels
