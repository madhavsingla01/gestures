"""Full-body posture and action gesture definitions and packs."""

from __future__ import annotations

from gestures.packs.base import GestureDefinition, GesturePack
from gestures.pose.pose_gestures import (
    is_arms_crossed,
    is_hands_up,
    is_left_arm_up,
    is_right_arm_up,
    is_sitting,
    is_squat,
    is_standing,
    is_t_pose,
)


def _hands_up(lm, _fs=None): return is_hands_up(lm)
def _t_pose(lm, _fs=None): return is_t_pose(lm)
def _left_arm_up(lm, _fs=None): return is_left_arm_up(lm)
def _right_arm_up(lm, _fs=None): return is_right_arm_up(lm)
def _arms_crossed(lm, _fs=None): return is_arms_crossed(lm)
def _squat(lm, _fs=None): return is_squat(lm)
def _sitting(lm, _fs=None): return is_sitting(lm)
def _standing(lm, _fs=None): return is_standing(lm)


# ── Action Definitions ───────────────────────────────────────────────
HANDS_UP = GestureDefinition("HANDS_UP", _hands_up, display_name="Hands Up", emoji="🙌", category="pose")
T_POSE = GestureDefinition("T_POSE", _t_pose, display_name="T-Pose", emoji="🧍", category="pose")
LEFT_ARM_UP = GestureDefinition("LEFT_ARM_UP", _left_arm_up, display_name="Left Arm Up", emoji="🙋‍♂️", category="pose")
RIGHT_ARM_UP = GestureDefinition("RIGHT_ARM_UP", _right_arm_up, display_name="Right Arm Up", emoji="🙋‍♀️", category="pose")
ARMS_CROSSED = GestureDefinition("ARMS_CROSSED", _arms_crossed, display_name="Arms Crossed", emoji="🙅", category="pose")
SQUAT = GestureDefinition("SQUAT", _squat, display_name="Squat", emoji="🏋️", category="pose")
SITTING = GestureDefinition("SITTING", _sitting, display_name="Sitting", emoji="🪑", category="pose")
STANDING = GestureDefinition("STANDING", _standing, display_name="Standing", emoji="🧍", category="pose")

pack = GesturePack(
    "pose_actions",
    [
        HANDS_UP,
        T_POSE,
        LEFT_ARM_UP,
        RIGHT_ARM_UP,
        ARMS_CROSSED,
        SQUAT,
        SITTING,
        STANDING,
    ],
)

__all__ = [
    "pack",
    "HANDS_UP",
    "T_POSE",
    "LEFT_ARM_UP",
    "RIGHT_ARM_UP",
    "ARMS_CROSSED",
    "SQUAT",
    "SITTING",
    "STANDING",
]
