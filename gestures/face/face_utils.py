"""Face model geometry and bounding box helpers."""

from __future__ import annotations

import math
from typing import Sequence
from gestures.core.types import BBox, Landmark


def calculate_bbox(landmarks: Sequence[Landmark]) -> BBox:
    """Return the normalized axis-aligned bounding box enclosing the face landmarks."""
    if not landmarks:
        return BBox(0.0, 0.0, 0.0, 0.0)

    xs = [point.x for point in landmarks]
    ys = [point.y for point in landmarks]
    return BBox(
        x_min=float(min(xs)),
        y_min=float(min(ys)),
        x_max=float(max(xs)),
        y_max=float(max(ys)),
    )


def calculate_face_center(landmarks: Sequence[Landmark]) -> tuple[float, float, float]:
    """Calculate the 3D centroid coordinate of face landmarks."""
    if not landmarks:
        return (0.0, 0.0, 0.0)
    n = float(len(landmarks))
    return (
        float(sum(point.x for point in landmarks) / n),
        float(sum(point.y for point in landmarks) / n),
        float(sum(point.z for point in landmarks) / n),
    )


def calculate_ear(
    top: Landmark,
    bottom: Landmark,
    inner: Landmark,
    outer: Landmark,
) -> float:
    """Compute Eye Aspect Ratio (EAR) given four corner/eyelid landmarks."""
    vert = top.distance_to(bottom)
    horiz = inner.distance_to(outer)
    if horiz < 1e-6:
        return 0.0
    return float(vert / horiz)


def calculate_mar(
    upper: Landmark,
    lower: Landmark,
    left: Landmark,
    right: Landmark,
) -> float:
    """Compute Mouth Aspect Ratio (MAR) given lip and corner landmarks."""
    vert = upper.distance_to(lower)
    horiz = left.distance_to(right)
    if horiz < 1e-6:
        return 0.0
    return float(vert / horiz)


def estimate_head_pose(landmarks: Sequence[Landmark]) -> dict[str, float]:
    """Estimate approximate head orientation (yaw, pitch, roll) from facial anchors.

    Returns:
        dict containing 'yaw', 'pitch', and 'roll' angles in degrees.
    """
    if not landmarks or len(landmarks) < 468:
        return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

    nose_tip = landmarks[1]
    chin = landmarks[152]
    forehead = landmarks[10]
    left_cheek = landmarks[454]
    right_cheek = landmarks[234]

    # Yaw: horizontal asymmetry between nose tip and cheeks
    dist_left = abs(left_cheek.x - nose_tip.x)
    dist_right = abs(nose_tip.x - right_cheek.x)
    total_w = dist_left + dist_right
    yaw = 0.0
    if total_w > 1e-4:
        yaw = float(((dist_left - dist_right) / total_w) * 90.0)

    # Pitch: vertical positioning of nose tip between forehead and chin
    dist_top = abs(forehead.y - nose_tip.y)
    dist_bot = abs(nose_tip.y - chin.y)
    total_h = dist_top + dist_bot
    pitch = 0.0
    if total_h > 1e-4:
        pitch = float(((dist_bot - dist_top) / total_h) * 60.0)

    # Roll: tilt between outer eyes or cheeks
    dx = left_cheek.x - right_cheek.x
    dy = left_cheek.y - right_cheek.y
    roll = float(math.degrees(math.atan2(dy, dx))) if abs(dx) > 1e-6 else 0.0

    return {"yaw": yaw, "pitch": pitch, "roll": roll}
