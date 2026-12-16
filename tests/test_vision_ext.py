"""Tests for Phase 19 — Optional Extended CV Capabilities & Calibrated Triangulation."""

from __future__ import annotations

import numpy as np
import pytest

from gestures.core.result import VisionResult
from gestures.core.types import BBox, Landmark
from gestures.vision_ext import (
    MODULE_CAPABILITIES,
    MotionAnalyzer,
    build_holistic_snapshot,
    calculate_ergonomics_metrics,
    estimate_eye_gaze_from_landmarks,
    spatial_reasoning_report,
    triangulate_point_3d,
)


def test_holistic_gaze_motion_ergonomics_and_spatial_reasoning():
    snap = build_holistic_snapshot(
        hands=VisionResult(detected=True),
        face=VisionResult(detected=False),
        pose=VisionResult(detected=True),
        source_id="cam_0",
        timestamp=1.5,
    )
    assert snap.available_modalities == ("hand", "pose")

    face = [Landmark(0.5, 0.5, 0.0) for _ in range(470)]
    face[33] = Landmark(0.4, 0.5)
    face[133] = Landmark(0.6, 0.5)
    face[159] = Landmark(0.5, 0.45)
    face[145] = Landmark(0.5, 0.55)
    face[468] = Landmark(0.5, 0.5)
    gaze = estimate_eye_gaze_from_landmarks(face)
    assert gaze is not None and gaze.direction == "center" and gaze.is_approximate is True
    assert estimate_eye_gaze_from_landmarks(face[:10]) is None

    ma = MotionAnalyzer(pixel_threshold=15.0, energy_threshold=0.05)
    f0 = np.zeros((40, 40), dtype=np.uint8)
    f1 = f0.copy()
    f1[10:20, 10:20] = 200
    assert ma.update(f0).active is False
    ms = ma.update(f1)
    assert ms.active is True and ms.bbox is not None

    pose = [Landmark(0.5, 0.5) for _ in range(33)]
    pose[0] = Landmark(0.5, 0.2)
    pose[11] = Landmark(0.4, 0.4)
    pose[12] = Landmark(0.6, 0.4)
    pose[23] = Landmark(0.4, 0.8)
    pose[24] = Landmark(0.6, 0.8)
    erg = calculate_ergonomics_metrics(pose)
    assert erg is not None and erg.torso_lean_deg == pytest.approx(0.0)

    sr = spatial_reasoning_report(
        {"hand": Landmark(0.25, 0.25)},
        object_boxes={"cup": BBox(0.2, 0.2, 0.3, 0.3)},
    )
    assert sr["in_objects"]["cup"] == ["hand"]
    assert any(c.name == "segmentation" and c.available is False for c in MODULE_CAPABILITIES)


def test_calibrated_dlt_triangulation():
    # Two cameras along X axis with baseline=1.0
    p1 = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    p2 = np.array([[1.0, 0.0, 0.0, -1.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    world = np.array([0.5, -0.2, 4.0, 1.0])
    u1 = p1 @ world
    u2 = p2 @ world
    pt1 = (u1[0] / u1[2], u1[1] / u1[2])
    pt2 = (u2[0] / u2[2], u2[1] / u2[2])

    recovered = triangulate_point_3d(pt1, pt2, p1, p2)
    assert recovered == pytest.approx((0.5, -0.2, 4.0), abs=1e-6)
