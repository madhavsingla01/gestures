"""Deterministic synthetic data builders and external-boundary test helpers.

All helpers here operate strictly through public ``gestures`` types and external
boundary contracts (MediaPipe raw result duck-types and OpenCV VideoCapture),
with zero coupling to internal model attributes.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

import numpy as np

from gestures.core.types import Landmark


# ---------------------------------------------------------------------------
# Synthetic Image Generators
# ---------------------------------------------------------------------------


def make_bgr_frame(width: int = 320, height: int = 240, value: int = 128) -> np.ndarray:
    """Create a deterministic BGR uint8 frame with subtle texture."""
    frame = np.full((height, width, 3), int(value), dtype=np.uint8)
    # Add a deterministic inner rectangle so enhancement / drawing diffs are observable.
    y0, y1 = max(0, height // 4), min(height, (3 * height) // 4)
    x0, x1 = max(0, width // 4), min(width, (3 * width) // 4)
    frame[y0:y1, x0:x1] = min(255, int(value) + 20)
    return frame


def make_low_contrast_noisy_frame(
    width: int = 160,
    height: int = 120,
    seed: int = 42,
) -> np.ndarray:
    """Create a dark, low-contrast noisy BGR uint8 frame for preprocessing tests."""
    rng = np.random.default_rng(seed)
    base = np.full((height, width, 3), 30.0, dtype=np.float32)
    base[:, width // 2 :, :] = 55.0
    noise = rng.normal(0.0, 12.0, size=base.shape)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def make_bgra_frame(width: int = 120, height: int = 120, alpha: int = 200) -> np.ndarray:
    """Create a deterministic 4-channel BGRA uint8 frame."""
    frame = np.full((height, width, 4), 100, dtype=np.uint8)
    frame[height // 4 : (3 * height) // 4, width // 4 : (3 * width) // 4, :3] = 140
    frame[:, :, 3] = int(alpha)
    return frame


# ---------------------------------------------------------------------------
# Synthetic Landmark Generators (21-pt Hand, 478-pt Face, 33-pt Pose)
# ---------------------------------------------------------------------------


def make_hand_points(
    fingers: Sequence[bool] = (False, False, False, False, False),
    wrist: tuple[float, float, float] = (0.5, 0.75, 0.0),
    *,
    thumb_up: bool = True,
    pinch: bool = False,
    spread: float = 0.04,
    index_dir: str | None = None,
) -> list[Landmark]:
    """Generate 21 normalized hand landmarks satisfying ``get_fingers_state``.

    Args:
        fingers: 5 booleans ``(thumb, index, middle, ring, pinky)``.
        wrist: ``(x, y, z)`` anchor for landmark 0.
        thumb_up: If True and thumb is open, thumb tip sits above MCP (``THUMBS_UP``);
                  if False, below MCP (``THUMBS_DOWN``).
        pinch: When True, places thumb tip within touching distance (<0.07) of index tip.
        spread: Lateral spacing between adjacent finger columns.
        index_dir: Optional direction override for index finger (``"up"``, ``"down"``,
                   ``"left"``, ``"right"``).
    """
    if len(fingers) != 5:
        raise ValueError(f"Expected 5 finger flags, got {len(fingers)}.")

    wx, wy, wz = wrist
    points: list[Landmark] = [Landmark(wx, wy, wz) for _ in range(21)]

    # Palm anchor for pinky MCP (index 17) — used by thumb extension check.
    pinky_x = wx + 1.5 * spread
    pinky_mcp = Landmark(pinky_x, wy - 0.12, wz)

    # Thumb landmarks (1..4)
    thumb_cmc = Landmark(wx - 0.04, wy - 0.06, wz)
    thumb_mcp = Landmark(wx - 0.06, wy - 0.11, wz)
    if fingers[0]:
        if thumb_up:
            thumb_tip = Landmark(wx - 0.16, wy - 0.22, wz)
        else:
            thumb_tip = Landmark(wx - 0.16, wy + 0.05, wz)
    else:
        # Tucked close to pinky_mcp so dist(thumb_tip, pinky_mcp) < dist(thumb_mcp, pinky_mcp),
        # while staying > 0.10 away from curled closed fingertips near the wrist.
        thumb_tip = Landmark(wx - 0.01, wy - 0.15, wz)
    thumb_ip = Landmark(
        (thumb_mcp.x + thumb_tip.x) / 2.0,
        (thumb_mcp.y + thumb_tip.y) / 2.0,
        wz,
    )
    points[1], points[2], points[3], points[4] = thumb_cmc, thumb_mcp, thumb_ip, thumb_tip

    # Four fingers: index (5..8), middle (9..12), ring (13..16), pinky (17..20)
    x_offsets = (-1.5 * spread, -0.5 * spread, 0.5 * spread, 1.5 * spread)
    base_indices = (5, 9, 13, 17)

    for finger_idx, (base_idx, x_off) in enumerate(zip(base_indices, x_offsets)):
        fx = wx + x_off
        mcp = pinky_mcp if base_idx == 17 else Landmark(fx, wy - 0.13, wz)
        pip = Landmark(fx, wy - 0.18, wz)
        is_open = bool(fingers[finger_idx + 1])

        if finger_idx == 0 and index_dir is not None and is_open:
            if index_dir == "down":
                mcp = Landmark(fx, wy + 0.08, wz)
                pip = Landmark(fx, wy + 0.15, wz)
                dip = Landmark(fx, wy + 0.22, wz)
                tip = Landmark(fx, wy + 0.29, wz)
            elif index_dir == "left":
                pip = Landmark(wx - 0.14, wy - 0.13, wz)
                dip = Landmark(wx - 0.21, wy - 0.13, wz)
                tip = Landmark(wx - 0.28, wy - 0.13, wz)
            elif index_dir == "right":
                pip = Landmark(wx + 0.14, wy - 0.13, wz)
                dip = Landmark(wx + 0.21, wy - 0.13, wz)
                tip = Landmark(wx + 0.28, wy - 0.13, wz)
            else:
                dip = Landmark(fx, wy - 0.23, wz)
                tip = Landmark(fx, wy - 0.28, wz)
        elif is_open:
            dip = Landmark(fx, wy - 0.23, wz)
            tip = Landmark(fx, wy - 0.28, wz)
        else:
            dip = Landmark(fx, wy - 0.08, wz)
            tip = Landmark(fx, wy - 0.04, wz)

        points[base_idx] = mcp
        points[base_idx + 1] = pip
        points[base_idx + 2] = dip
        points[base_idx + 3] = tip

    if pinch:
        index_tip = points[8]
        points[4] = Landmark(index_tip.x - 0.01, index_tip.y + 0.01, wz)
        points[3] = Landmark(
            (points[2].x + points[4].x) / 2.0,
            (points[2].y + points[4].y) / 2.0,
            wz,
        )

    return points


def make_face_points(
    mar: float = 0.1,
    ear: float = 0.25,
    smile_bias: float = 0.0,
    center: tuple[float, float] = (0.5, 0.5),
    nose_dx: float = 0.0,
    *,
    left_ear: float | None = None,
    right_ear: float | None = None,
) -> list[Landmark]:
    """Generate 478 normalized face landmarks compatible with ``FaceLandmarks`` metrics."""
    l_ear = ear if left_ear is None else left_ear
    r_ear = ear if right_ear is None else right_ear
    cx, cy = center
    dx = cx - 0.5
    dy = cy - 0.5
    points = [Landmark(cx, cy, 0.0) for _ in range(478)]

    def _pt(x: float, y: float, z: float = 0.0) -> Landmark:
        return Landmark(x + dx, y + dy, z)

    # Nose
    points[1] = _pt(0.5 + nose_dx, 0.5, -0.05)     # nose_tip
    points[168] = _pt(0.5, 0.4, -0.02)             # nose_top
    points[2] = _pt(0.5, 0.55, -0.02)              # nose_bottom

    # Forehead & chin
    points[10] = _pt(0.5, 0.2, 0.0)                # forehead
    points[152] = _pt(0.5, 0.8, 0.0)               # chin

    # Cheeks
    points[234] = _pt(0.3, 0.5, 0.0)               # right_cheek
    points[454] = _pt(0.7, 0.5, 0.0)               # left_cheek

    # Mouth corners & lips
    mouth_y = 0.65 - smile_bias
    points[61] = _pt(0.4, mouth_y, 0.0)            # mouth_right
    points[291] = _pt(0.6, mouth_y, 0.0)           # mouth_left
    points[0] = _pt(0.5, 0.63, 0.0)                # upper_lip
    points[17] = _pt(0.5, 0.67, 0.0)               # lower_lip
    points[13] = _pt(0.5, 0.65 - (mar * 0.1), 0.0) # upper_lip_inner
    points[14] = _pt(0.5, 0.65 + (mar * 0.1), 0.0) # lower_lip_inner

    # Left eye
    points[263] = _pt(0.65, 0.38, 0.0)
    points[362] = _pt(0.55, 0.38, 0.0)
    points[386] = _pt(0.60, 0.38 - (l_ear * 0.05), 0.0)
    points[374] = _pt(0.60, 0.38 + (l_ear * 0.05), 0.0)

    # Right eye
    points[33] = _pt(0.35, 0.38, 0.0)
    points[133] = _pt(0.45, 0.38, 0.0)
    points[159] = _pt(0.40, 0.38 - (r_ear * 0.05), 0.0)
    points[145] = _pt(0.40, 0.38 + (r_ear * 0.05), 0.0)

    return points


def make_pose_points(mode: str = "standing", center_x: float = 0.5) -> list[Landmark]:
    """Generate 33 normalized body pose landmarks for a named posture mode.

    Supported modes: ``standing``, ``hands_up``, ``t_pose``, ``left_arm_up``,
    ``right_arm_up``, ``arms_crossed``, ``squat``, ``sitting``.
    """
    dx = center_x - 0.5
    points = [Landmark(center_x, 0.5, 0.0) for _ in range(33)]

    def _pt(x: float, y: float, z: float = 0.0) -> Landmark:
        return Landmark(x + dx, y, z)

    points[0] = _pt(0.5, 0.15)     # nose
    points[11] = _pt(0.4, 0.30)    # left_shoulder
    points[12] = _pt(0.6, 0.30)    # right_shoulder

    # Default resting arms
    points[13] = _pt(0.38, 0.42)   # left_elbow
    points[15] = _pt(0.36, 0.55)   # left_wrist
    points[14] = _pt(0.62, 0.42)   # right_elbow
    points[16] = _pt(0.64, 0.55)   # right_wrist

    if mode == "hands_up":
        points[13] = _pt(0.40, 0.20)
        points[15] = _pt(0.40, 0.10)
        points[14] = _pt(0.60, 0.20)
        points[16] = _pt(0.60, 0.10)
    elif mode == "t_pose":
        points[13] = _pt(0.25, 0.30)
        points[15] = _pt(0.10, 0.30)
        points[14] = _pt(0.75, 0.30)
        points[16] = _pt(0.90, 0.30)
    elif mode == "left_arm_up":
        points[13] = _pt(0.40, 0.20)
        points[15] = _pt(0.40, 0.10)
    elif mode == "right_arm_up":
        points[14] = _pt(0.60, 0.20)
        points[16] = _pt(0.60, 0.10)
    elif mode == "arms_crossed":
        points[13] = _pt(0.38, 0.42)
        points[14] = _pt(0.62, 0.42)
        points[15] = _pt(0.58, 0.42)
        points[16] = _pt(0.42, 0.42)

    # Hips
    points[23] = _pt(0.45, 0.55)   # left_hip
    points[24] = _pt(0.55, 0.55)   # right_hip

    if mode == "squat":
        points[25] = _pt(0.35, 0.70)
        points[27] = _pt(0.45, 0.70)
        points[26] = _pt(0.65, 0.70)
        points[28] = _pt(0.55, 0.70)
    elif mode == "sitting":
        # Hip angles ~78.7 deg; knee angles ~128.7 deg (70..130 for sitting, >125 so not squat).
        points[25] = _pt(0.25, 0.55)
        points[27] = _pt(0.13, 0.70)
        points[26] = _pt(0.75, 0.55)
        points[28] = _pt(0.87, 0.70)
    else:
        points[25] = _pt(0.45, 0.75)
        points[27] = _pt(0.45, 0.95)
        points[26] = _pt(0.55, 0.75)
        points[28] = _pt(0.55, 0.95)

    return points


# ---------------------------------------------------------------------------
# MediaPipe Task Output Payload Builders
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MpCategory:
    """Minimal duck-type of ``mediapipe.tasks.components.containers.Category``."""

    category_name: str
    score: float


def mp_hand_payload(
    hands: Sequence[Sequence[Landmark]] = (),
    handedness: Sequence[str] | None = None,
) -> SimpleNamespace:
    """Build a raw MediaPipe HandLandmarkerResult duck-type."""
    hand_list = [
        [SimpleNamespace(x=pt.x, y=pt.y, z=pt.z) for pt in hand]
        for hand in hands
    ]
    if handedness is None:
        handedness_list = [
            [MpCategory(category_name="Right", score=0.98)]
            for _ in hand_list
        ]
    else:
        handedness_list = [
            [MpCategory(category_name=label, score=0.98)] if label else []
            for label in handedness
        ]
    return SimpleNamespace(hand_landmarks=hand_list, handedness=handedness_list)


def mp_face_payload(
    faces: Sequence[Sequence[Landmark]] = (),
    blendshapes: Sequence[dict[str, float]] | None = None,
) -> SimpleNamespace:
    """Build a raw MediaPipe FaceLandmarkerResult duck-type."""
    face_list = [
        [SimpleNamespace(x=pt.x, y=pt.y, z=pt.z) for pt in face]
        for face in faces
    ]
    if blendshapes is None:
        blendshape_list: list[list[MpCategory]] = []
    else:
        blendshape_list = [
            [MpCategory(category_name=k, score=float(v)) for k, v in bs.items()]
            for bs in blendshapes
        ]
    return SimpleNamespace(face_landmarks=face_list, face_blendshapes=blendshape_list)


def mp_pose_payload(poses: Sequence[Sequence[Landmark]] = ()) -> SimpleNamespace:
    """Build a raw MediaPipe PoseLandmarkerResult duck-type."""
    pose_list = [
        [SimpleNamespace(x=pt.x, y=pt.y, z=pt.z) for pt in pose]
        for pose in poses
    ]
    return SimpleNamespace(pose_landmarks=pose_list)


# ---------------------------------------------------------------------------
# OpenCV VideoCapture Stub
# ---------------------------------------------------------------------------


class FakeVideoCapture:
    """Deterministic OpenCV ``VideoCapture`` boundary double."""

    def __init__(
        self,
        frames: Iterable[np.ndarray] = (),
        *,
        opened: bool = True,
        source: Any = 0,
    ) -> None:
        self.source = source
        self._frames = list(frames)
        self._index = 0
        self._opened = opened
        self.released = False
        self.settings: list[tuple[int, float]] = []

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def set(self, prop_id: int, value: float) -> bool:
        self.settings.append((int(prop_id), float(value)))
        if prop_id == 1 and value == 0:  # cv2.CAP_PROP_POS_FRAMES == 1
            self._index = 0
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.isOpened() or self._index >= len(self._frames):
            return False, None
        frame = self._frames[self._index]
        self._index += 1
        return True, frame.copy()

    def release(self) -> None:
        self.released = True
