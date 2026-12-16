"""Tests for Phase 15 — Calibration Profiles, Reset/Deletion, Few-Shot Adaptation & OOD Rejection."""

from __future__ import annotations

import pytest

from gestures.calibration import (
    CalibrationProfile,
    FewShotPrototypeAdapter,
    HandCalibrator,
    PoseCalibrator,
    fit_camera_intrinsics,
)
from gestures.core.types import Landmark


def _hand_sample(scale: float) -> list[Landmark]:
    pts = [Landmark(0.5, 0.5, 0.0) for _ in range(21)]
    pts[0] = Landmark(0.5, 0.8, 0.0)
    pts[9] = Landmark(0.5, 0.8 - scale, 0.0)
    return pts


def test_calibration_profile_lifecycle_hand_pose_and_camera(tmp_path):
    profile = CalibrationProfile(profile_name="workspace_a")
    HandCalibrator().fit([_hand_sample(0.2), _hand_sample(0.24)], profile)
    assert profile.hand_scale == pytest.approx(0.22)

    normed = HandCalibrator().normalize(_hand_sample(0.22), profile)
    assert normed[9].y == pytest.approx(-1.0)

    pose_cal = PoseCalibrator()
    pose_cal.fit_neutral([[Landmark(0.5, 0.5, 0.0)], [Landmark(0.52, 0.5, 0.0)]], profile)
    PoseCalibrator.fit_movement_range([(0.2, 0.2), (0.8, 0.6)], profile)
    assert profile.normalize_motion_point(0.5, 0.4) == pytest.approx((0.5, 0.5))

    fit_camera_intrinsics(640, 480, horizontal_fov_deg=60.0, profile=profile)
    assert profile.camera_intrinsics is not None and profile.camera_intrinsics["cx"] == pytest.approx(320.0)

    profile.threshold_overrides["PINCH"] = 0.72
    saved = profile.save(tmp_path / "profile.json")
    loaded = CalibrationProfile.load(saved)
    assert loaded.get_threshold("PINCH") == pytest.approx(0.72)

    loaded.reset()
    assert loaded.hand_scale is None
    assert loaded.pose_neutral is None
    assert CalibrationProfile.delete_file(saved) is True
    assert not saved.exists()


def test_few_shot_adaptation_and_ood_rejection():
    adapter = FewShotPrototypeAdapter(max_distance=0.5, min_confidence=0.4)
    adapter.fit(
        {
            "WAVE": [(0.1, 0.1), (0.12, 0.08)],
            "SWIPE": [(0.9, 0.1), (0.88, 0.12)],
        }
    )

    lbl, conf = adapter.predict((0.11, 0.09))
    assert lbl == "WAVE" and conf > 0.9

    # Far out-of-distribution vector is rejected explicitly as UNKNOWN
    ood_lbl, ood_conf = adapter.predict((5.0, 5.0))
    assert ood_lbl == "UNKNOWN" and ood_conf == 0.0

    eval_stats = adapter.evaluate_rejected(
        [
            ("WAVE", (0.1, 0.1)),
            ("SWIPE", (0.9, 0.1)),
            ("UNKNOWN", (5.0, 5.0)),
        ]
    )
    assert eval_stats["in_class_accuracy"] == pytest.approx(1.0)
    assert eval_stats["ood_false_positive_rate"] == pytest.approx(0.0)
