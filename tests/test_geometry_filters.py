"""Tests for Phase 04 — Mathematics, Geometry, Skeleton Topology, and Signal Filters."""

from __future__ import annotations

import math
import pytest

from gestures.core.filters import (
    ExponentialFilter,
    OneEuroFilter,
    PerTrackLandmarkFilter,
)
from gestures.core.geometry import (
    HAND_TOPOLOGY,
    POSE_TOPOLOGY,
    SkeletonTopology,
    angle_2d,
    angle_3d,
    angular_difference,
    bbox_iou,
    bbox_to_roi,
    calculate_bbox,
    compute_acceleration,
    compute_angular_velocity,
    compute_velocity,
    cross_product,
    dot_product,
    filter_finite_landmarks,
    interpolate_missing_landmarks,
    is_finite_landmark,
    is_finite_number,
    linear_interpolate_landmark,
    normalize_landmarks,
    normalized_to_pixel,
    pixel_to_normalized,
    point_in_bbox,
    quaternion_from_axis_angle,
    rotate_landmarks_2d,
    rotate_vector_quaternion,
    scale_landmarks,
    signed_angle_2d,
    translate_landmarks,
    vector_add,
    vector_from_landmarks,
    vector_magnitude,
    vector_normalize,
    vector_project,
    vector_scale,
    vector_sub,
)
from gestures.core.types import BBox, Landmark


def test_vector_operations_and_zero_length_safety():
    a = (1.0, 2.0, 3.0)
    b = (4.0, -1.0, 2.0)

    assert vector_add(a, b) == (5.0, 1.0, 5.0)
    assert vector_sub(b, a) == (3.0, -3.0, -1.0)
    assert vector_scale(a, 2.0) == (2.0, 4.0, 6.0)
    assert vector_magnitude((3.0, 4.0, 0.0), dims=2) == pytest.approx(5.0)
    assert dot_product((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)) == pytest.approx(32.0)
    assert cross_product((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)) == pytest.approx((0.0, 0.0, 1.0))

    norm = vector_normalize((3.0, 4.0, 0.0))
    assert vector_magnitude(norm) == pytest.approx(1.0)
    assert vector_normalize((0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0)

    proj = vector_project((3.0, 4.0, 0.0), (1.0, 0.0, 0.0))
    assert proj == pytest.approx((3.0, 0.0, 0.0))
    assert vector_project((3.0, 4.0, 0.0), (0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0)

    v = vector_from_landmarks(Landmark(0.1, 0.2, 0.3), Landmark(0.5, 0.7, 0.3))
    assert v == pytest.approx((0.4, 0.5, 0.0))


def test_angles_signed_and_wrapping():
    o = Landmark(0.0, 0.0)
    x = Landmark(1.0, 0.0)
    y = Landmark(0.0, 1.0)
    neg_y = Landmark(0.0, -1.0)

    assert angle_2d(x, o, y) == pytest.approx(90.0)
    assert signed_angle_2d(x, o, y) == pytest.approx(90.0)
    assert signed_angle_2d(x, o, neg_y) == pytest.approx(-90.0)
    assert signed_angle_2d(o, o, x) == 0.0
    assert angle_3d(Landmark(1.0, 0.0, 0.0), o, Landmark(0.0, 0.0, 1.0)) == pytest.approx(90.0)

    assert angular_difference(350.0, 10.0) == pytest.approx(20.0)
    assert angular_difference(10.0, 350.0) == pytest.approx(-20.0)


def test_coordinate_and_rigid_transforms_and_normalization():
    pt = Landmark(0.25, 0.5, -0.1)
    px = normalized_to_pixel(pt, 800, 600)
    assert (px.x, px.y, px.z) == pytest.approx((200.0, 300.0, -80.0))
    back = pixel_to_normalized(px, 800, 600)
    assert (back.x, back.y, back.z) == pytest.approx((0.25, 0.5, -0.1))

    pts = [Landmark(0.2, 0.2), Landmark(0.4, 0.2), Landmark(0.4, 0.6)]
    shifted = translate_landmarks(pts, 0.1, -0.1)
    assert shifted[0].x == pytest.approx(0.3) and shifted[0].y == pytest.approx(0.1)

    scaled = scale_landmarks(pts, 2.0, origin=pts[0])
    assert (scaled[1].x, scaled[1].y) == pytest.approx((0.6, 0.2))

    rotated = rotate_landmarks_2d([Landmark(1.0, 0.0)], 90.0)
    assert (rotated[0].x, rotated[0].y) == pytest.approx((0.0, 1.0), abs=1e-9)

    q = quaternion_from_axis_angle((0.0, 0.0, 1.0), 90.0)
    rv = rotate_vector_quaternion((1.0, 0.0, 0.0), q)
    assert rv == pytest.approx((0.0, 1.0, 0.0), abs=1e-9)

    norm_anchor = normalize_landmarks(pts, anchor_index=0, mode="anchor", scale_pair=(0, 1))
    assert (norm_anchor[0].x, norm_anchor[0].y, norm_anchor[0].z) == pytest.approx((0.0, 0.0, 0.0))
    assert norm_anchor[1].x == pytest.approx(1.0)

    norm_bbox = normalize_landmarks(pts, mode="bbox")
    assert norm_bbox[0].x == pytest.approx(0.0)
    assert norm_bbox[2].y == pytest.approx(1.0)


def test_bounding_geometry_and_skeleton_topology():
    box1 = BBox(0.0, 0.0, 0.5, 0.5)
    box2 = BBox(0.25, 0.25, 0.75, 0.75)
    assert bbox_iou(box1, box2) == pytest.approx(1.0 / 7.0)
    assert bbox_iou(box1, BBox(0.8, 0.8, 1.0, 1.0)) == 0.0
    assert point_in_bbox(Landmark(0.25, 0.25), box1)
    assert not point_in_bbox(Landmark(0.5, 0.5), box1, inclusive=False)
    assert bbox_to_roi(BBox(0.2, 0.2, 0.6, 0.8), 100, 100) == (20, 20, 60, 80)

    assert len(HAND_TOPOLOGY.joints) == 21
    assert "torso" in POSE_TOPOLOGY.groups
    hand_pts = [Landmark(i * 0.01, 0.5, 0.0) for i in range(21)]
    vectors = HAND_TOPOLOGY.edge_vectors(hand_pts)
    assert len(vectors) == len(HAND_TOPOLOGY.edges)
    angles = HAND_TOPOLOGY.chain_angles(hand_pts, "index")
    assert all(a == pytest.approx(180.0) for a in angles)
    custom = SkeletonTopology("tri", {"a": 0, "b": 1, "c": 2}, ((0, 1), (1, 2)), chains={"main": (0, 1, 2)})
    assert len(custom.chain_angles([Landmark(0, 1), Landmark(0, 0), Landmark(1, 0)], "main")) == 1


def test_temporal_derivatives_interpolation_and_numerical_safety():
    p0 = Landmark(0.0, 0.0, 0.0)
    p1 = Landmark(0.3, 0.4, 0.0)
    vel = compute_velocity(p0, p1, dt=0.5)
    assert vel == pytest.approx((0.6, 0.8, 0.0))
    acc = compute_acceleration((0.0, 0.0, 0.0), vel, dt=0.5)
    assert acc == pytest.approx((1.2, 1.6, 0.0))
    assert compute_angular_velocity(350.0, 10.0, dt=0.5) == pytest.approx(40.0)

    mid = linear_interpolate_landmark(p0, p1, 0.5)
    assert (mid.x, mid.y) == pytest.approx((0.15, 0.2))

    filled = interpolate_missing_landmarks([[p0], None, [p1]])
    assert filled[1] is not None
    assert filled[1][0].x == pytest.approx(0.15)

    assert is_finite_number(True) is False
    assert is_finite_number(math.nan) is False
    bad = Landmark(math.nan, 0.2)
    assert is_finite_landmark(bad) is False
    assert filter_finite_landmarks([p0, bad, None]) == [p0]
    assert len(filter_finite_landmarks([p0, bad], fill=p1)) == 2
    assert calculate_bbox([bad]) == BBox(0.0, 0.0, 0.0, 0.0)

    with pytest.raises(ValueError):
        compute_velocity(p0, p1, dt=0.0)


def test_signal_filters_and_per_track_state_isolation():
    exp = ExponentialFilter(alpha=0.5)
    assert exp.filter(0.0) == pytest.approx(0.0)
    assert exp.filter(2.0) == pytest.approx(1.0)
    exp.reset()
    assert not exp.initialized

    oe = OneEuroFilter(min_cutoff=1.0, beta=0.1, d_cutoff=1.0)
    first = oe.filter(1.0, timestamp=0.0)
    second = oe.filter(1.2, timestamp=0.02)
    third = oe.filter(1.2, timestamp=0.04)
    assert first == pytest.approx(1.0)
    assert 1.0 < second < 1.2
    assert second < third <= 1.2

    per_track = PerTrackLandmarkFilter(lambda: OneEuroFilter(min_cutoff=1.5, beta=0.05))
    t1 = per_track.update(1, [Landmark(0.0, 0.0)], timestamp=0.0)
    t2 = per_track.update(2, [Landmark(0.9, 0.9)], timestamp=0.0)
    t1_next = per_track.update(1, [Landmark(0.02, 0.02)], timestamp=0.05)
    assert (t1[0].x, t2[0].x) == pytest.approx((0.0, 0.9))
    # Track 2's large coordinate must not leak into Track 1
    assert 0.0 < t1_next[0].x < 0.05
    per_track.drop_track(2)
    assert per_track.active_tracks() == (1,)
    per_track.reset()
    assert per_track.active_tracks() == ()
