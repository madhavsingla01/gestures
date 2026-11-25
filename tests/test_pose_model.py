"""Unit tests for PoseModel, PoseLandmarks, and posture classification."""

from __future__ import annotations

import pytest
from gestures.core.config import VisionConfig
from gestures.core.enums import PoseAction
from gestures.core.events import EventManager, GestureState
from gestures.core.result import VisionResult
from gestures.core.types import Landmark
from gestures.pose.pose_gestures import (
    classify_pose_action,
    is_arms_crossed,
    is_hands_up,
    is_left_arm_up,
    is_right_arm_up,
    is_sitting,
    is_squat,
    is_standing,
    is_t_pose,
)
from gestures.pose.pose_landmarks import PoseLandmarks, extract_landmarks
from gestures.pose.pose_model import PoseModel
from gestures.pose.pose_utils import calculate_bbox
from gestures.vision import Vision


def _create_synthetic_pose(
    left_arm_up: bool = False,
    right_arm_up: bool = False,
    t_pose: bool = False,
    squat: bool = False,
) -> PoseLandmarks:
    """Creates a valid 33-point synthetic body pose."""
    points = [Landmark(0.5, 0.5, 0.0) for _ in range(33)]

    # Head (y ~ 0.1 to 0.2)
    points[0] = Landmark(0.5, 0.15, 0.0)   # nose
    points[11] = Landmark(0.4, 0.30, 0.0)  # left_shoulder
    points[12] = Landmark(0.6, 0.30, 0.0)  # right_shoulder

    # Arms
    if t_pose:
        points[13] = Landmark(0.25, 0.30, 0.0)  # left_elbow
        points[15] = Landmark(0.10, 0.30, 0.0)  # left_wrist
        points[14] = Landmark(0.75, 0.30, 0.0)  # right_elbow
        points[16] = Landmark(0.90, 0.30, 0.0)  # right_wrist
    elif left_arm_up and right_arm_up:
        points[13] = Landmark(0.40, 0.20, 0.0)
        points[15] = Landmark(0.40, 0.10, 0.0)  # above shoulder
        points[14] = Landmark(0.60, 0.20, 0.0)
        points[16] = Landmark(0.60, 0.10, 0.0)  # above shoulder
    elif left_arm_up:
        points[13] = Landmark(0.40, 0.20, 0.0)
        points[15] = Landmark(0.40, 0.10, 0.0)  # left up
        points[14] = Landmark(0.60, 0.40, 0.0)
        points[16] = Landmark(0.60, 0.50, 0.0)  # right down
    elif right_arm_up:
        points[13] = Landmark(0.40, 0.40, 0.0)
        points[15] = Landmark(0.40, 0.50, 0.0)  # left down
        points[14] = Landmark(0.60, 0.20, 0.0)
        points[16] = Landmark(0.60, 0.10, 0.0)  # right up
    else:
        # Default standing resting arms
        points[13] = Landmark(0.38, 0.42, 0.0)
        points[15] = Landmark(0.36, 0.55, 0.0)
        points[14] = Landmark(0.62, 0.42, 0.0)
        points[16] = Landmark(0.64, 0.55, 0.0)

    # Hips (y ~ 0.55)
    points[23] = Landmark(0.45, 0.55, 0.0)  # left_hip
    points[24] = Landmark(0.55, 0.55, 0.0)  # right_hip

    # Knees & Ankles
    if squat:
        # Deep squat: knees bent out at 90 deg, hips lowered
        points[25] = Landmark(0.40, 0.70, 0.0)  # left_knee
        points[27] = Landmark(0.45, 0.75, 0.0)  # left_ankle
        points[26] = Landmark(0.60, 0.70, 0.0)  # right_knee
        points[28] = Landmark(0.55, 0.75, 0.0)  # right_ankle
    else:
        # Standing straight
        points[25] = Landmark(0.45, 0.75, 0.0)  # left_knee
        points[27] = Landmark(0.45, 0.95, 0.0)  # left_ankle
        points[26] = Landmark(0.55, 0.75, 0.0)  # right_knee
        points[28] = Landmark(0.55, 0.95, 0.0)  # right_ankle

    return PoseLandmarks(points)


def test_pose_landmarks_properties():
    pose = _create_synthetic_pose()
    assert pose.nose.y == 0.15
    assert pose.left_shoulder.x == 0.4
    assert pose.right_shoulder.x == 0.6
    assert pose.shoulder_width() > 0.15
    assert pose.hip_width() > 0.05
    assert len(extract_landmarks(pose)) == 33


def test_pose_action_classification():
    hands_up_pose = _create_synthetic_pose(left_arm_up=True, right_arm_up=True)
    assert is_hands_up(hands_up_pose)
    assert classify_pose_action(hands_up_pose) == PoseAction.HANDS_UP

    t_pose = _create_synthetic_pose(t_pose=True)
    assert is_t_pose(t_pose)
    assert classify_pose_action(t_pose) == PoseAction.T_POSE

    left_up = _create_synthetic_pose(left_arm_up=True)
    assert is_left_arm_up(left_up)
    assert classify_pose_action(left_up) == PoseAction.LEFT_ARM_UP

    right_up = _create_synthetic_pose(right_arm_up=True)
    assert is_right_arm_up(right_up)
    assert classify_pose_action(right_up) == PoseAction.RIGHT_ARM_UP

    standing = _create_synthetic_pose()
    assert is_standing(standing)
    assert classify_pose_action(standing) == PoseAction.STANDING

    squat = _create_synthetic_pose(squat=True)
    assert is_squat(squat)
    assert classify_pose_action(squat) == PoseAction.SQUAT


def test_pose_model_events_and_bbox():
    model = object.__new__(PoseModel)
    model.config = VisionConfig(tracking=True)
    model.events = EventManager()
    model._active_actions = {}
    model.enabled_actions = None
    model.tracker = None

    events = []
    model.events.on_any(GestureState.STARTED, lambda e: events.append(e))

    pose = _create_synthetic_pose(left_arm_up=True, right_arm_up=True)
    result = VisionResult(detected=True, landmarks=[pose], track_ids=[1])

    actions = model.get_action(result)
    assert actions == [PoseAction.HANDS_UP]
    assert len(events) == 1
    assert events[0].gesture_name == "HANDS_UP"

    # Test BBox
    bboxes = model.get_bbox(result)
    assert bboxes is not None
    assert len(bboxes) == 1
    assert bboxes[0].x_min < bboxes[0].x_max
    assert bboxes[0].y_min < bboxes[0].y_max


def test_vision_pose_facade():
    vision = Vision.pose(actions=True, tracking=True)
    assert "pose" in vision.models
    assert vision.model("pose").config.tracking is True
