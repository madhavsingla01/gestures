"""Face landmark extraction and property accessors."""

from __future__ import annotations

import math
from typing import Sequence
from gestures.core.types import Landmark


class FaceLandmarks(list[Landmark]):
    """A list of 468 or 478 3D landmarks for a single face with semantic property accessors.

    Provides ergonomic property access for key facial anchor points (nose, eyes, lips,
    brows, chin, and cheeks) as well as geometric ratio methods (EAR, MAR).
    """

    def _get_landmark(self, index: int) -> Landmark:
        if 0 <= index < len(self):
            return self[index]
        return Landmark(0.0, 0.0, 0.0)

    # ── Nose ─────────────────────────────────────────────────────────────
    @property
    def nose_tip(self) -> Landmark:
        """Central tip of the nose."""
        return self._get_landmark(1)

    @property
    def nose_top(self) -> Landmark:
        """Bridge of the nose between eyes."""
        return self._get_landmark(168)

    @property
    def nose_bottom(self) -> Landmark:
        """Base / columella of the nose."""
        return self._get_landmark(2)

    # ── Forehead & Chin ──────────────────────────────────────────────────
    @property
    def forehead(self) -> Landmark:
        """Upper center of forehead."""
        return self._get_landmark(10)

    @property
    def chin(self) -> Landmark:
        """Bottom point of the chin."""
        return self._get_landmark(152)

    # ── Cheeks ───────────────────────────────────────────────────────────
    @property
    def left_cheek(self) -> Landmark:
        """Subject's left cheek (viewer's right)."""
        return self._get_landmark(454)

    @property
    def right_cheek(self) -> Landmark:
        """Subject's right cheek (viewer's left)."""
        return self._get_landmark(234)

    # ── Mouth & Lips ─────────────────────────────────────────────────────
    @property
    def mouth_left(self) -> Landmark:
        """Subject's left corner of mouth (viewer's right)."""
        return self._get_landmark(291)

    @property
    def mouth_right(self) -> Landmark:
        """Subject's right corner of mouth (viewer's left)."""
        return self._get_landmark(61)

    @property
    def upper_lip(self) -> Landmark:
        """Outer center of upper lip."""
        return self._get_landmark(0)

    @property
    def lower_lip(self) -> Landmark:
        """Outer center of lower lip."""
        return self._get_landmark(17)

    @property
    def upper_lip_inner(self) -> Landmark:
        """Inner center of upper lip."""
        return self._get_landmark(13)

    @property
    def lower_lip_inner(self) -> Landmark:
        """Inner center of lower lip."""
        return self._get_landmark(14)

    # ── Eyes ─────────────────────────────────────────────────────────────
    @property
    def left_eye_outer(self) -> Landmark:
        """Subject's left eye outer corner."""
        return self._get_landmark(263)

    @property
    def left_eye_inner(self) -> Landmark:
        """Subject's left eye inner corner."""
        return self._get_landmark(362)

    @property
    def left_eye_top(self) -> Landmark:
        """Subject's left eye top eyelid."""
        return self._get_landmark(386)

    @property
    def left_eye_bottom(self) -> Landmark:
        """Subject's left eye bottom eyelid."""
        return self._get_landmark(374)

    @property
    def left_iris(self) -> Landmark:
        """Subject's left iris center (available when 478 points extracted)."""
        return self._get_landmark(473 if len(self) > 473 else 362)

    @property
    def left_eye(self) -> Landmark:
        """Center of subject's left eye (viewer's right)."""
        if len(self) > 473:
            return self._get_landmark(473)
        inner = self.left_eye_inner
        outer = self.left_eye_outer
        return Landmark((inner.x + outer.x) / 2.0, (inner.y + outer.y) / 2.0, (inner.z + outer.z) / 2.0)

    @property
    def right_eye_outer(self) -> Landmark:
        """Subject's right eye outer corner."""
        return self._get_landmark(33)

    @property
    def right_eye_inner(self) -> Landmark:
        """Subject's right eye inner corner."""
        return self._get_landmark(133)

    @property
    def right_eye_top(self) -> Landmark:
        """Subject's right eye top eyelid."""
        return self._get_landmark(159)

    @property
    def right_eye_bottom(self) -> Landmark:
        """Subject's right eye bottom eyelid."""
        return self._get_landmark(145)

    @property
    def right_iris(self) -> Landmark:
        """Subject's right iris center (available when 478 points extracted)."""
        return self._get_landmark(468 if len(self) > 468 else 133)

    @property
    def right_eye(self) -> Landmark:
        """Center of subject's right eye (viewer's left)."""
        if len(self) > 468:
            return self._get_landmark(468)
        inner = self.right_eye_inner
        outer = self.right_eye_outer
        return Landmark((inner.x + outer.x) / 2.0, (inner.y + outer.y) / 2.0, (inner.z + outer.z) / 2.0)


    # ── Eyebrows ─────────────────────────────────────────────────────────
    @property
    def left_eyebrow_inner(self) -> Landmark:
        """Subject's left eyebrow inner tip."""
        return self._get_landmark(336)

    @property
    def left_eyebrow_outer(self) -> Landmark:
        """Subject's left eyebrow outer tip."""
        return self._get_landmark(300)

    @property
    def left_eyebrow_top(self) -> Landmark:
        """Subject's left eyebrow arch apex."""
        return self._get_landmark(334)

    @property
    def right_eyebrow_inner(self) -> Landmark:
        """Subject's right eyebrow inner tip."""
        return self._get_landmark(107)

    @property
    def right_eyebrow_outer(self) -> Landmark:
        """Subject's right eyebrow outer tip."""
        return self._get_landmark(70)

    @property
    def right_eyebrow_top(self) -> Landmark:
        """Subject's right eyebrow arch apex."""
        return self._get_landmark(105)

    # ── Geometry and Metric Methods ──────────────────────────────────────
    def left_eye_aspect_ratio(self) -> float:
        """Compute Eye Aspect Ratio (EAR) for subject's left eye."""
        vertical = self.left_eye_top.distance_to(self.left_eye_bottom)
        horizontal = self.left_eye_inner.distance_to(self.left_eye_outer)
        if horizontal < 1e-6:
            return 0.0
        return float(vertical / horizontal)

    def right_eye_aspect_ratio(self) -> float:
        """Compute Eye Aspect Ratio (EAR) for subject's right eye."""
        vertical = self.right_eye_top.distance_to(self.right_eye_bottom)
        horizontal = self.right_eye_inner.distance_to(self.right_eye_outer)
        if horizontal < 1e-6:
            return 0.0
        return float(vertical / horizontal)

    def eye_aspect_ratio(self) -> float:
        """Average EAR across both eyes."""
        return float((self.left_eye_aspect_ratio() + self.right_eye_aspect_ratio()) / 2.0)

    def mouth_aspect_ratio(self) -> float:
        """Compute Mouth Aspect Ratio (MAR): inner vertical lip separation / mouth width."""
        vertical = self.upper_lip_inner.distance_to(self.lower_lip_inner)
        horizontal = self.mouth_left.distance_to(self.mouth_right)
        if horizontal < 1e-6:
            return 0.0
        return float(vertical / horizontal)

    def mouth_width(self) -> float:
        """Normalized horizontal distance between mouth corners."""
        return float(self.mouth_left.distance_to(self.mouth_right))

    def face_width(self) -> float:
        """Normalized horizontal distance between outer cheeks."""
        return float(self.left_cheek.distance_to(self.right_cheek))

    def face_height(self) -> float:
        """Normalized vertical distance between forehead and chin."""
        return float(self.forehead.distance_to(self.chin))


def extract_landmarks(face_landmarks: Sequence[Landmark]) -> list[tuple[float, float, float]]:
    """Extract a list of (x, y, z) coordinate tuples from face landmarks."""
    return [(point.x, point.y, point.z) for point in face_landmarks]
