"""Optional expanded CV capabilities: holistic view, gaze proxy, motion, ergonomics & DLT triangulation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from gestures.core.geometry import point_in_bbox
from gestures.core.result import VisionResult
from gestures.core.types import BBox, Landmark


@dataclass(frozen=True, slots=True)
class ModuleCapability:
    """Explicit capability & dependency declaration for an optional CV module."""

    name: str
    required_inputs: tuple[str, ...]
    optional_dependencies: tuple[str, ...] = ()
    model_required: bool = False
    available: bool = True
    limitations: str = ""


@dataclass(frozen=True, slots=True)
class HolisticSnapshot:
    """Unified multi-region view combining optional hand, face, and pose results."""

    hands: VisionResult | None = None
    face: VisionResult | None = None
    pose: VisionResult | None = None
    source_id: str | None = None
    timestamp: float | None = None

    @property
    def available_modalities(self) -> tuple[str, ...]:
        mods: list[str] = []
        if self.hands is not None and self.hands.detected:
            mods.append("hand")
        if self.face is not None and self.face.detected:
            mods.append("face")
        if self.pose is not None and self.pose.detected:
            mods.append("pose")
        return tuple(mods)


def build_holistic_snapshot(
    *,
    hands: VisionResult | None = None,
    face: VisionResult | None = None,
    pose: VisionResult | None = None,
    source_id: str | None = None,
    timestamp: float | None = None,
) -> HolisticSnapshot:
    """Assemble a timestamped unified body snapshot from independent modality results."""
    return HolisticSnapshot(
        hands=hands,
        face=face,
        pose=pose,
        source_id=source_id,
        timestamp=timestamp,
    )


@dataclass(frozen=True, slots=True)
class GazeEstimate:
    """Approximate eye-direction estimate (not calibrated metric eye-tracking)."""

    direction: str  # "center" | "left" | "right" | "up" | "down"
    horizontal_ratio: float
    vertical_ratio: float
    is_approximate: bool = True
    notes: str = "Approximate landmark-ratio estimate; requires dedicated iris/gaze model for high precision."


def estimate_eye_gaze_from_landmarks(
    face_landmarks: Sequence[Landmark],
    *,
    inner_idx: int = 133,
    outer_idx: int = 33,
    top_idx: int = 159,
    bottom_idx: int = 145,
    iris_idx: int = 468,
) -> GazeEstimate | None:
    """Estimate approximate gaze direction when iris + eye-corner landmarks are available."""
    max_needed = max(inner_idx, outer_idx, top_idx, bottom_idx, iris_idx)
    if len(face_landmarks) <= max_needed:
        return None
    inner = face_landmarks[inner_idx]
    outer = face_landmarks[outer_idx]
    top = face_landmarks[top_idx]
    bottom = face_landmarks[bottom_idx]
    iris = face_landmarks[iris_idx]

    w = inner.x - outer.x
    h = bottom.y - top.y
    if abs(w) < 1e-6 or abs(h) < 1e-6:
        return None
    h_ratio = max(0.0, min(1.0, (iris.x - outer.x) / w))
    v_ratio = max(0.0, min(1.0, (iris.y - top.y) / h))

    direction = "center"
    if h_ratio < 0.35:
        direction = "right"
    elif h_ratio > 0.65:
        direction = "left"
    elif v_ratio < 0.35:
        direction = "up"
    elif v_ratio > 0.65:
        direction = "down"

    return GazeEstimate(direction=direction, horizontal_ratio=h_ratio, vertical_ratio=v_ratio)


@dataclass(frozen=True, slots=True)
class MotionSummary:
    """Frame-differencing motion intensity and bounding region summary."""

    active: bool
    motion_energy: float
    bbox: BBox | None
    centroid: tuple[float, float] | None


class MotionAnalyzer:
    """Lightweight pure-NumPy frame-differencing motion region detector."""

    def __init__(self, *, pixel_threshold: float = 20.0, energy_threshold: float = 0.01) -> None:
        self.pixel_threshold = float(pixel_threshold)
        self.energy_threshold = float(energy_threshold)
        self._prev_gray: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> MotionSummary:
        arr = np.asarray(frame, dtype=np.float32)
        if arr.ndim == 3:
            gray = arr.mean(axis=2)
        elif arr.ndim == 2:
            gray = arr
        else:
            raise ValueError(f"Expected 2D or 3D image frame, got shape {arr.shape}.")

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return MotionSummary(False, 0.0, None, None)

        diff = np.abs(gray - self._prev_gray)
        self._prev_gray = gray
        mask = diff > self.pixel_threshold
        energy = float(np.mean(mask))
        if energy < self.energy_threshold:
            return MotionSummary(False, energy, None, None)

        ys, xs = np.nonzero(mask)
        h, w = gray.shape
        box = BBox(
            x_min=float(xs.min()) / w,
            y_min=float(ys.min()) / h,
            x_max=float(xs.max() + 1) / w,
            y_max=float(ys.max() + 1) / h,
        )
        centroid = (float(xs.mean()) / w, float(ys.mean()) / h)
        return MotionSummary(True, energy, box, centroid)

    def reset(self) -> None:
        self._prev_gray = None


@dataclass(frozen=True, slots=True)
class ErgonomicsReport:
    """Approximate posture angles derived from uncalibrated normalized pose landmarks."""

    shoulder_tilt_deg: float
    torso_lean_deg: float
    neck_forward_deg: float | None
    units: str = "degrees"
    assumptions: str = "Assumes upright front/side camera view; uncalibrated 2D landmark projection (not medical advice)."


def calculate_ergonomics_metrics(pose_landmarks: Sequence[Landmark]) -> ErgonomicsReport | None:
    """Compute shoulder tilt, torso lean, and neck angle from 33-point pose landmarks."""
    if len(pose_landmarks) < 25:
        return None
    l_sh, r_sh = pose_landmarks[11], pose_landmarks[12]
    l_hip, r_hip = pose_landmarks[23], pose_landmarks[24]
    nose = pose_landmarks[0]

    sh_tilt = math.degrees(math.atan2(l_sh.y - r_sh.y, l_sh.x - r_sh.x))
    sh_mid = ((l_sh.x + r_sh.x) * 0.5, (l_sh.y + r_sh.y) * 0.5)
    hip_mid = ((l_hip.x + r_hip.x) * 0.5, (l_hip.y + r_hip.y) * 0.5)
    torso_lean = math.degrees(math.atan2(sh_mid[0] - hip_mid[0], hip_mid[1] - sh_mid[1]))
    neck_deg = math.degrees(math.atan2(nose.x - sh_mid[0], sh_mid[1] - nose.y))
    return ErgonomicsReport(
        shoulder_tilt_deg=sh_tilt,
        torso_lean_deg=torso_lean,
        neck_forward_deg=neck_deg,
    )


def spatial_reasoning_report(
    body_points: Mapping[str, Landmark],
    *,
    object_boxes: Mapping[str, BBox] | None = None,
    rois: Mapping[str, BBox] | None = None,
) -> dict[str, Any]:
    """Compute pairwise distances and body-part-in-object/ROI containment facts."""
    distances: dict[str, float] = {}
    keys = sorted(body_points.keys())
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1 :]:
            distances[f"{k1}_to_{k2}"] = body_points[k1].distance_to(body_points[k2])

    in_objects: dict[str, list[str]] = {}
    for obj_name, box in (object_boxes or {}).items():
        in_objects[obj_name] = [k for k, pt in body_points.items() if point_in_bbox(pt, box)]

    in_rois: dict[str, list[str]] = {}
    for roi_name, box in (rois or {}).items():
        in_rois[roi_name] = [k for k, pt in body_points.items() if point_in_bbox(pt, box)]

    return {"distances": distances, "in_objects": in_objects, "in_rois": in_rois}


def triangulate_point_3d(
    p1: tuple[float, float],
    p2: tuple[float, float],
    proj_matrix_1: np.ndarray,
    proj_matrix_2: np.ndarray,
) -> tuple[float, float, float]:
    """Triangulate one 3D point from two calibrated 3x4 projection matrices via SVD DLT."""
    m1 = np.asarray(proj_matrix_1, dtype=np.float64)
    m2 = np.asarray(proj_matrix_2, dtype=np.float64)
    if m1.shape != (3, 4) or m2.shape != (3, 4):
        raise ValueError("Projection matrices must have shape (3, 4).")
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    a = np.stack(
        [
            x1 * m1[2] - m1[0],
            y1 * m1[2] - m1[1],
            x2 * m2[2] - m2[0],
            y2 * m2[2] - m2[1],
        ],
        axis=0,
    )
    _, _, vt = np.linalg.svd(a)
    xh = vt[-1]
    if abs(xh[3]) < 1e-12:
        raise ValueError("Degenerate triangulation (point at infinity).")
    xyz = xh[:3] / xh[3]
    return (float(xyz[0]), float(xyz[1]), float(xyz[2]))


class BaseSegmenter(ABC):
    """Optional adapter contract for human/foreground segmentation models (TODO: model weights)."""

    @abstractmethod
    def segment(self, image: np.ndarray) -> np.ndarray:
        """Return a binary/probability foreground mask matching ``image.shape[:2]``."""


class BaseDepthEstimator(ABC):
    """Optional adapter contract for relative or calibrated metric depth models (TODO: model weights)."""

    @abstractmethod
    def estimate_depth(self, image: np.ndarray) -> np.ndarray:
        """Return a 2D depth map array matching ``image.shape[:2]``."""


class BaseObjectDetector(ABC):
    """Optional adapter contract for object detection models (TODO: model weights)."""

    @abstractmethod
    def detect_objects(self, image: np.ndarray) -> list[dict[str, Any]]:
        """Return normalized detections with label, bbox, and confidence."""


MODULE_CAPABILITIES: tuple[ModuleCapability, ...] = (
    ModuleCapability("holistic", ("hand/face/pose results",), (), False, True),
    ModuleCapability("gaze", ("469+ face landmarks incl. iris",), (), False, True, "Approximate ratio-based estimate."),
    ModuleCapability("motion", ("2D/3D image sequence",), ("numpy",), False, True),
    ModuleCapability("ergonomics", ("33-point pose landmarks",), (), False, True, "Uncalibrated 2D projection angles."),
    ModuleCapability("spatial_reasoning", ("body points & optional boxes",), (), False, True),
    ModuleCapability("triangulation", ("calibrated 3x4 projection matrices",), ("numpy",), False, True),
    ModuleCapability("segmentation", ("image",), ("optional ML backend",), True, False, "Contract only; no bundled weights."),
    ModuleCapability("depth", ("image",), ("optional ML backend",), True, False, "Contract only; no bundled weights."),
    ModuleCapability("object_detection", ("image",), ("optional ML backend",), True, False, "Contract only; no bundled weights."),
)

__all__ = [
    "BaseDepthEstimator",
    "BaseObjectDetector",
    "BaseSegmenter",
    "ErgonomicsReport",
    "GazeEstimate",
    "HolisticSnapshot",
    "MODULE_CAPABILITIES",
    "ModuleCapability",
    "MotionAnalyzer",
    "MotionSummary",
    "build_holistic_snapshot",
    "calculate_ergonomics_metrics",
    "estimate_eye_gaze_from_landmarks",
    "spatial_reasoning_report",
    "triangulate_point_3d",
]
