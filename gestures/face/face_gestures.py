"""Facial expression classification using blendshapes and landmark geometry."""

from __future__ import annotations

from typing import Sequence
from gestures.core.enums import FaceExpression
from gestures.face.face_landmarks import FaceLandmarks


def is_smile(
    landmarks: FaceLandmarks,
    blendshapes: dict[str, float] | None = None,
    threshold: float = 0.35,
) -> bool:
    """Return True if a smile expression is detected."""
    if blendshapes:
        smile_l = blendshapes.get("mouthSmileLeft", 0.0)
        smile_r = blendshapes.get("mouthSmileRight", 0.0)
        return float((smile_l + smile_r) / 2.0) >= threshold

    # Geometric landmark fallback (when blendshapes unavailable):
    mouth_w = landmarks.mouth_width()
    face_w = landmarks.face_width()
    if face_w > 1e-4 and (mouth_w / face_w) > 0.42:
        avg_corner_y = (landmarks.mouth_left.y + landmarks.mouth_right.y) / 2.0
        # In a smile, corners are elevated above inner upper lip line
        if avg_corner_y < landmarks.upper_lip_inner.y - 0.005:
            return True
    return False


def is_surprise(
    landmarks: FaceLandmarks,
    blendshapes: dict[str, float] | None = None,
    threshold: float = 0.35,
) -> bool:
    """Return True if a surprise expression (jaw dropped / wide mouth) is detected."""
    if blendshapes:
        return float(blendshapes.get("jawOpen", 0.0)) >= threshold

    mar = landmarks.mouth_aspect_ratio()
    return mar >= 0.35


def is_sad(
    landmarks: FaceLandmarks,
    blendshapes: dict[str, float] | None = None,
    threshold: float = 0.25,
) -> bool:
    """Return True if a sad / frown expression is detected."""
    if blendshapes:
        frown_l = blendshapes.get("mouthFrownLeft", 0.0)
        frown_r = blendshapes.get("mouthFrownRight", 0.0)
        return float((frown_l + frown_r) / 2.0) >= threshold

    avg_corner_y = (landmarks.mouth_left.y + landmarks.mouth_right.y) / 2.0
    return avg_corner_y > landmarks.lower_lip.y + 0.005


def is_blink(
    landmarks: FaceLandmarks,
    blendshapes: dict[str, float] | None = None,
    threshold: float = 0.5,
) -> bool:
    """Return True if both eyes are closed / blinking."""
    if blendshapes:
        blink_l = blendshapes.get("eyeBlinkLeft", 0.0)
        blink_r = blendshapes.get("eyeBlinkRight", 0.0)
        return blink_l >= threshold and blink_r >= threshold

    return landmarks.eye_aspect_ratio() < 0.15


def is_wink_left(
    landmarks: FaceLandmarks,
    blendshapes: dict[str, float] | None = None,
    threshold: float = 0.45,
) -> bool:
    """Return True if subject's left eye is winked (closed while right is open)."""
    if blendshapes:
        blink_l = blendshapes.get("eyeBlinkLeft", 0.0)
        blink_r = blendshapes.get("eyeBlinkRight", 0.0)
        return blink_l >= threshold and blink_r < 0.25

    ear_l = landmarks.left_eye_aspect_ratio()
    ear_r = landmarks.right_eye_aspect_ratio()
    return ear_l < 0.15 and ear_r > 0.22


def is_wink_right(
    landmarks: FaceLandmarks,
    blendshapes: dict[str, float] | None = None,
    threshold: float = 0.45,
) -> bool:
    """Return True if subject's right eye is winked (closed while left is open)."""
    if blendshapes:
        blink_l = blendshapes.get("eyeBlinkLeft", 0.0)
        blink_r = blendshapes.get("eyeBlinkRight", 0.0)
        return blink_r >= threshold and blink_l < 0.25

    ear_l = landmarks.left_eye_aspect_ratio()
    ear_r = landmarks.right_eye_aspect_ratio()
    return ear_r < 0.15 and ear_l > 0.22


def is_neutral(
    landmarks: FaceLandmarks,
    blendshapes: dict[str, float] | None = None,
) -> bool:
    """Return True if facial features represent a resting, neutral expression."""
    return not (
        is_surprise(landmarks, blendshapes)
        or is_smile(landmarks, blendshapes)
        or is_blink(landmarks, blendshapes)
        or is_sad(landmarks, blendshapes)
        or is_wink_left(landmarks, blendshapes)
        or is_wink_right(landmarks, blendshapes)
    )


def classify_face_expression(
    landmarks: FaceLandmarks,
    blendshapes: dict[str, float] | None = None,
    enabled_expressions: Sequence[FaceExpression] | None = None,
) -> FaceExpression:
    """Classify the dominant facial expression for a face.

    Evaluates blendshapes and geometric ratios in priority order:
    1. SURPRISE (wide open mouth)
    2. SMILE
    3. BLINK / WINK
    4. SAD
    5. NEUTRAL

    Args:
        landmarks: :class:`FaceLandmarks` object.
        blendshapes: Optional dictionary mapping ARKit blendshape names to score floats.
        enabled_expressions: Optional whitelist of expressions to consider.

    Returns:
        The matched :class:`FaceExpression` enum value.
    """
    allowed = set(enabled_expressions) if enabled_expressions is not None else None

    def _matches(expr: FaceExpression, condition: bool) -> bool:
        return condition and (allowed is None or expr in allowed)

    if _matches(FaceExpression.SURPRISE, is_surprise(landmarks, blendshapes)):
        return FaceExpression.SURPRISE

    if _matches(FaceExpression.SMILE, is_smile(landmarks, blendshapes)):
        return FaceExpression.SMILE

    if _matches(FaceExpression.WINK_LEFT, is_wink_left(landmarks, blendshapes)):
        return FaceExpression.WINK_LEFT

    if _matches(FaceExpression.WINK_RIGHT, is_wink_right(landmarks, blendshapes)):
        return FaceExpression.WINK_RIGHT

    if _matches(FaceExpression.BLINK, is_blink(landmarks, blendshapes)):
        return FaceExpression.BLINK

    if _matches(FaceExpression.SAD, is_sad(landmarks, blendshapes)):
        return FaceExpression.SAD

    if allowed is None or FaceExpression.NEUTRAL in allowed:
        return FaceExpression.NEUTRAL

    return FaceExpression.UNKNOWN


__all__ = [
    "classify_face_expression",
    "is_smile",
    "is_surprise",
    "is_sad",
    "is_blink",
    "is_wink_left",
    "is_wink_right",
    "is_neutral",
]
