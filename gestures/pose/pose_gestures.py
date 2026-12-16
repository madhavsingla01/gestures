"""Pose action classification using landmark geometry."""

from __future__ import annotations

from typing import Sequence
from gestures.core.enums import PoseAction
from gestures.pose.pose_landmarks import PoseLandmarks


def is_hands_up(landmarks: PoseLandmarks | Sequence) -> bool:
    """Return True if both hands are raised above shoulders."""
    pose = landmarks if isinstance(landmarks, PoseLandmarks) else PoseLandmarks(landmarks)
    return pose.is_arms_up()


def is_t_pose(landmarks: PoseLandmarks, tolerance: float = 0.12) -> bool:
    """Return True if subject is in a horizontal T-pose."""
    return landmarks.is_t_pose(tolerance=tolerance)


def is_left_arm_up(landmarks: PoseLandmarks) -> bool:
    """Return True if only left arm is raised above shoulder."""
    return (
        landmarks.left_wrist.y < landmarks.left_shoulder.y
        and landmarks.right_wrist.y >= landmarks.right_shoulder.y
    )


def is_right_arm_up(landmarks: PoseLandmarks) -> bool:
    """Return True if only right arm is raised above shoulder."""
    return (
        landmarks.right_wrist.y < landmarks.right_shoulder.y
        and landmarks.left_wrist.y >= landmarks.left_shoulder.y
    )


def is_arms_crossed(landmarks: PoseLandmarks) -> bool:
    """Return True if arms are folded across chest."""
    # Left wrist near right elbow/shoulder and right wrist near left elbow/shoulder
    left_across = landmarks.left_wrist.distance_to(landmarks.right_elbow) < 0.2
    right_across = landmarks.right_wrist.distance_to(landmarks.left_elbow) < 0.2
    return left_across and right_across


def is_squat(landmarks: PoseLandmarks, max_knee_angle: float = 125.0) -> bool:
    """Return True if hips are lowered into a squat (both knee angles bent)."""
    left_knee = landmarks.left_knee_angle()
    right_knee = landmarks.right_knee_angle()
    # Both knees must be significantly bent
    return (
        0 < left_knee <= max_knee_angle
        and 0 < right_knee <= max_knee_angle
        and landmarks.left_hip.y > landmarks.left_shoulder.y
    )


def is_sitting(landmarks: PoseLandmarks) -> bool:
    """Return True if subject appears seated (hips and knees bent ~90°)."""
    left_hip_angle = landmarks.left_hip_angle()
    right_hip_angle = landmarks.right_hip_angle()
    left_knee = landmarks.left_knee_angle()
    right_knee = landmarks.right_knee_angle()
    
    # Sitting typically has hip angles around 80-120 and knees bent
    hips_bent = (70 <= left_hip_angle <= 125) or (70 <= right_hip_angle <= 125)
    knees_bent = (70 <= left_knee <= 130) or (70 <= right_knee <= 130)
    return hips_bent and knees_bent and not is_squat(landmarks)


def is_standing(landmarks: PoseLandmarks) -> bool:
    """Return True if knees and hips are nearly straight (>150°)."""
    left_knee = landmarks.left_knee_angle()
    right_knee = landmarks.right_knee_angle()
    left_hip = landmarks.left_hip_angle()
    right_hip = landmarks.right_hip_angle()
    return left_knee > 150 and right_knee > 150 and left_hip > 150 and right_hip > 150


def classify_pose_action(
    landmarks: PoseLandmarks | Sequence,
    enabled_actions: Sequence[PoseAction] | None = None,
) -> PoseAction:
    """Classify the subject's full-body pose or posture.

    Args:
        landmarks: 33-point pose landmark container.
        enabled_actions: Optional list of actions to filter detection.

    Returns:
        The matched PoseAction or PoseAction.UNKNOWN.
    """
    if not isinstance(landmarks, PoseLandmarks):
        landmarks = PoseLandmarks(landmarks)

    def is_enabled(action: PoseAction) -> bool:
        return enabled_actions is None or action in enabled_actions

    # 1. Arm gestures (high specificity)
    if is_enabled(PoseAction.HANDS_UP) and is_hands_up(landmarks):
        return PoseAction.HANDS_UP

    if is_enabled(PoseAction.T_POSE) and is_t_pose(landmarks):
        return PoseAction.T_POSE

    if is_enabled(PoseAction.LEFT_ARM_UP) and is_left_arm_up(landmarks):
        return PoseAction.LEFT_ARM_UP

    if is_enabled(PoseAction.RIGHT_ARM_UP) and is_right_arm_up(landmarks):
        return PoseAction.RIGHT_ARM_UP

    if is_enabled(PoseAction.ARMS_CROSSED) and is_arms_crossed(landmarks):
        return PoseAction.ARMS_CROSSED

    # 2. Lower body & Full posture
    if is_enabled(PoseAction.SQUAT) and is_squat(landmarks):
        return PoseAction.SQUAT

    if is_enabled(PoseAction.SITTING) and is_sitting(landmarks):
        return PoseAction.SITTING

    if is_enabled(PoseAction.STANDING) and is_standing(landmarks):
        return PoseAction.STANDING

    return PoseAction.UNKNOWN


__all__ = [
    "classify_pose_action",
    "is_hands_up",
    "is_t_pose",
    "is_left_arm_up",
    "is_right_arm_up",
    "is_arms_crossed",
    "is_squat",
    "is_sitting",
    "is_standing",
]
