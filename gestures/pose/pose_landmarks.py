"""Pose landmark extraction and semantic property accessors."""

from __future__ import annotations

from collections.abc import Iterable

from gestures.core.geometry import (
    BaseLandmarks,
    angle_3d,
    extract_landmarks as _extract_landmarks,
)
from gestures.core.types import Landmark


class PoseLandmarks(BaseLandmarks):
    """A list of 33 3D body landmarks with semantic property accessors and geometric helpers.

    Matches MediaPipe PoseLandmarker topology (0 to 32).
    """

    # ── Head & Face ─────────────────────────────────────────────
    @property
    def nose(self) -> Landmark: return self._get_landmark(0)

    @property
    def left_eye_inner(self) -> Landmark: return self._get_landmark(1)

    @property
    def left_eye(self) -> Landmark: return self._get_landmark(2)

    @property
    def left_eye_outer(self) -> Landmark: return self._get_landmark(3)

    @property
    def right_eye_inner(self) -> Landmark: return self._get_landmark(4)

    @property
    def right_eye(self) -> Landmark: return self._get_landmark(5)

    @property
    def right_eye_outer(self) -> Landmark: return self._get_landmark(6)

    @property
    def left_ear(self) -> Landmark: return self._get_landmark(7)

    @property
    def right_ear(self) -> Landmark: return self._get_landmark(8)

    @property
    def mouth_left(self) -> Landmark: return self._get_landmark(9)

    @property
    def mouth_right(self) -> Landmark: return self._get_landmark(10)

    # ── Upper Body / Arms ───────────────────────────────────────
    @property
    def left_shoulder(self) -> Landmark: return self._get_landmark(11)

    @property
    def right_shoulder(self) -> Landmark: return self._get_landmark(12)

    @property
    def left_elbow(self) -> Landmark: return self._get_landmark(13)

    @property
    def right_elbow(self) -> Landmark: return self._get_landmark(14)

    @property
    def left_wrist(self) -> Landmark: return self._get_landmark(15)

    @property
    def right_wrist(self) -> Landmark: return self._get_landmark(16)

    @property
    def left_pinky(self) -> Landmark: return self._get_landmark(17)

    @property
    def right_pinky(self) -> Landmark: return self._get_landmark(18)

    @property
    def left_index(self) -> Landmark: return self._get_landmark(19)

    @property
    def right_index(self) -> Landmark: return self._get_landmark(20)

    @property
    def left_thumb(self) -> Landmark: return self._get_landmark(21)

    @property
    def right_thumb(self) -> Landmark: return self._get_landmark(22)

    # ── Torso / Hips ───────────────────────────────────────────
    @property
    def left_hip(self) -> Landmark: return self._get_landmark(23)

    @property
    def right_hip(self) -> Landmark: return self._get_landmark(24)

    # ── Lower Body / Legs ──────────────────────────────────────
    @property
    def left_knee(self) -> Landmark: return self._get_landmark(25)

    @property
    def right_knee(self) -> Landmark: return self._get_landmark(26)

    @property
    def left_ankle(self) -> Landmark: return self._get_landmark(27)

    @property
    def right_ankle(self) -> Landmark: return self._get_landmark(28)

    @property
    def left_heel(self) -> Landmark: return self._get_landmark(29)

    @property
    def right_heel(self) -> Landmark: return self._get_landmark(30)

    @property
    def left_foot_index(self) -> Landmark: return self._get_landmark(31)

    @property
    def right_foot_index(self) -> Landmark: return self._get_landmark(32)

    # ── Geometric angles ────────────────────────────────────────
    def left_elbow_angle(self) -> float:
        """Angle at left elbow in degrees (straight arm ~180, bent arm ~90)."""
        return angle_3d(self.left_shoulder, self.left_elbow, self.left_wrist)

    def right_elbow_angle(self) -> float:
        """Angle at right elbow in degrees (straight arm ~180, bent arm ~90)."""
        return angle_3d(self.right_shoulder, self.right_elbow, self.right_wrist)

    def left_knee_angle(self) -> float:
        """Angle at left knee in degrees (standing ~180, deep squat <90)."""
        return angle_3d(self.left_hip, self.left_knee, self.left_ankle)

    def right_knee_angle(self) -> float:
        """Angle at right knee in degrees (standing ~180, deep squat <90)."""
        return angle_3d(self.right_hip, self.right_knee, self.right_ankle)

    def left_shoulder_angle(self) -> float:
        """Angle between left hip, shoulder, and elbow in degrees."""
        return angle_3d(self.left_hip, self.left_shoulder, self.left_elbow)

    def right_shoulder_angle(self) -> float:
        """Angle between right hip, shoulder, and elbow in degrees."""
        return angle_3d(self.right_hip, self.right_shoulder, self.right_elbow)

    def left_hip_angle(self) -> float:
        """Angle between left shoulder, hip, and knee in degrees."""
        return angle_3d(self.left_shoulder, self.left_hip, self.left_knee)

    def right_hip_angle(self) -> float:
        """Angle between right shoulder, hip, and knee in degrees."""
        return angle_3d(self.right_shoulder, self.right_hip, self.right_knee)

    # ── Biometric and posture metrics ──────────────────────────
    def shoulder_width(self) -> float:
        """Normalized Euclidean distance between left and right shoulders."""
        return self.left_shoulder.distance_to(self.right_shoulder)

    def hip_width(self) -> float:
        """Normalized Euclidean distance between left and right hips."""
        return self.left_hip.distance_to(self.right_hip)

    def torso_height(self) -> float:
        """Normalized vertical distance from shoulder center to hip center."""
        shoulder_y = (self.left_shoulder.y + self.right_shoulder.y) / 2.0
        hip_y = (self.left_hip.y + self.right_hip.y) / 2.0
        return abs(hip_y - shoulder_y)

    def is_arms_up(self) -> bool:
        """Returns True if both wrists are above their respective shoulders."""
        return self.left_wrist.y < self.left_shoulder.y and self.right_wrist.y < self.right_shoulder.y

    def is_t_pose(self, tolerance: float = 0.1) -> bool:
        """Returns True if arms are extended horizontally in a T-pose."""
        left_arm_horizontal = abs(self.left_wrist.y - self.left_shoulder.y) < tolerance
        right_arm_horizontal = abs(self.right_wrist.y - self.right_shoulder.y) < tolerance
        return left_arm_horizontal and right_arm_horizontal and self.left_elbow_angle() > 140 and self.right_elbow_angle() > 140


def extract_landmarks(landmarks: Iterable[Landmark]) -> list[tuple[float, float, float]]:
    """Converts a sequence of Landmarks into a lightweight list of (x, y, z) tuples."""
    return _extract_landmarks(landmarks)


__all__ = ["PoseLandmarks", "extract_landmarks"]
