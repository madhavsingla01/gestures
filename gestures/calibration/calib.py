"""Explicit hand/pose/camera calibration profiles, few-shot adaptation & OOD rejection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

from gestures.core.geometry import distance_3d, is_finite_number, normalize_landmarks
from gestures.core.types import Landmark


@dataclass
class CalibrationProfile:
    """Explicit local named configuration for geometric/threshold personalization.

    Stored locally without any biometric identity profile; can be reset or deleted
    independently of base model weights.
    """

    profile_name: str = "default"
    hand_scale: float | None = None
    pose_neutral: list[tuple[float, float, float]] | None = None
    camera_intrinsics: dict[str, float] | None = None  # fx, fy, cx, cy
    movement_bounds: tuple[float, float, float, float] | None = None  # min_x, min_y, max_x, max_y
    threshold_overrides: dict[str, float] = field(default_factory=dict)
    debounce_overrides: dict[str, float] = field(default_factory=dict)

    def reset(self) -> None:
        """Restore all personalized parameters to baseline defaults."""
        self.hand_scale = None
        self.pose_neutral = None
        self.camera_intrinsics = None
        self.movement_bounds = None
        self.threshold_overrides.clear()
        self.debounce_overrides.clear()

    def get_threshold(self, gesture_id: str, default: float = 0.6) -> float:
        return float(self.threshold_overrides.get(gesture_id, default))

    def normalize_motion_point(self, x: float, y: float) -> tuple[float, float]:
        """Map ``(x, y)`` into calibrated ``[0..1]`` movement range when bounds exist."""
        if not (is_finite_number(x) and is_finite_number(y)):
            raise ValueError("Motion coordinates must be finite.")
        if self.movement_bounds is None:
            return (float(x), float(y))
        min_x, min_y, max_x, max_y = self.movement_bounds
        w = max(max_x - min_x, 1e-6)
        h = max(max_y - min_y, 1e-6)
        return (
            max(0.0, min(1.0, (float(x) - min_x) / w)),
            max(0.0, min(1.0, (float(y) - min_y) / h)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "hand_scale": self.hand_scale,
            "pose_neutral": self.pose_neutral,
            "camera_intrinsics": dict(self.camera_intrinsics) if self.camera_intrinsics else None,
            "movement_bounds": list(self.movement_bounds) if self.movement_bounds else None,
            "threshold_overrides": dict(self.threshold_overrides),
            "debounce_overrides": dict(self.debounce_overrides),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibrationProfile:
        mb = data.get("movement_bounds")
        raw_scale = data.get("hand_scale")
        hand_scale = float(raw_scale) if raw_scale is not None else None
        if hand_scale is not None and (not is_finite_number(hand_scale) or hand_scale <= 0.0):
            raise ValueError("CalibrationProfile.hand_scale must be finite and positive.")
        bounds: tuple[float, float, float, float] | None = None
        if mb is not None:
            if len(mb) != 4:
                raise ValueError("CalibrationProfile.movement_bounds must contain 4 numbers.")
            vals = (float(mb[0]), float(mb[1]), float(mb[2]), float(mb[3]))
            if not all(is_finite_number(v) for v in vals) or vals[0] > vals[2] or vals[1] > vals[3]:
                raise ValueError("CalibrationProfile.movement_bounds must be finite with min <= max.")
            bounds = vals
        return cls(
            profile_name=str(data.get("profile_name", "default")),
            hand_scale=hand_scale,
            pose_neutral=[
                (float(p[0]), float(p[1]), float(p[2]))
                for p in (data.get("pose_neutral") or [])
            ]
            if data.get("pose_neutral") is not None
            else None,
            camera_intrinsics=dict(data["camera_intrinsics"]) if data.get("camera_intrinsics") else None,
            movement_bounds=bounds,
            threshold_overrides={k: float(v) for k, v in (data.get("threshold_overrides") or {}).items()},
            debounce_overrides={k: float(v) for k, v in (data.get("debounce_overrides") or {}).items()},
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> CalibrationProfile:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @staticmethod
    def delete_file(path: str | Path) -> bool:
        p = Path(path)
        if p.is_file():
            p.unlink()
            return True
        return False


class HandCalibrator:
    """Estimate reference hand scale (e.g. wrist-to-middle-MCP) from guided samples."""

    def __init__(self, *, anchor_index: int = 0, reference_index: int = 9) -> None:
        self.anchor_index = anchor_index
        self.reference_index = reference_index

    def fit(self, samples: Sequence[Sequence[Landmark]], profile: CalibrationProfile) -> CalibrationProfile:
        scales: list[float] = []
        for lm_list in samples:
            if len(lm_list) > max(self.anchor_index, self.reference_index):
                d = distance_3d(lm_list[self.anchor_index], lm_list[self.reference_index])
                if is_finite_number(d) and d > 1e-6:
                    scales.append(d)
        if not scales:
            raise ValueError("No valid guided hand samples with sufficient landmarks.")
        profile.hand_scale = sum(scales) / float(len(scales))
        return profile

    def normalize(self, landmarks: Sequence[Landmark], profile: CalibrationProfile) -> list[Landmark]:
        if not landmarks:
            return []
        return normalize_landmarks(
            landmarks,
            anchor_index=self.anchor_index,
            mode="anchor",
            reference_scale=profile.hand_scale,
        )


class PoseCalibrator:
    """Capture a neutral reference posture & optional movement range."""

    def fit_neutral(self, samples: Sequence[Sequence[Landmark]], profile: CalibrationProfile) -> CalibrationProfile:
        valid = [list(s) for s in samples if s]
        if not valid:
            raise ValueError("At least one non-empty pose sample is required.")
        n_pts = len(valid[0])
        if any(len(s) != n_pts for s in valid):
            raise ValueError("All pose samples must have identical landmark count.")
        mean_pose: list[tuple[float, float, float]] = []
        for i in range(n_pts):
            mean_pose.append(
                (
                    sum(s[i].x for s in valid) / len(valid),
                    sum(s[i].y for s in valid) / len(valid),
                    sum(s[i].z for s in valid) / len(valid),
                )
            )
        profile.pose_neutral = mean_pose
        return profile

    @staticmethod
    def fit_movement_range(
        points: Sequence[tuple[float, float]],
        profile: CalibrationProfile,
    ) -> CalibrationProfile:
        if not points:
            raise ValueError("At least one movement sample is required.")
        xs = [float(p[0]) for p in points if is_finite_number(p[0]) and is_finite_number(p[1])]
        ys = [float(p[1]) for p in points if is_finite_number(p[0]) and is_finite_number(p[1])]
        if not xs or not ys:
            raise ValueError("At least one finite movement sample is required.")
        profile.movement_bounds = (min(xs), min(ys), max(xs), max(ys))
        return profile

    @staticmethod
    def relative_deviation(landmarks: Sequence[Landmark], profile: CalibrationProfile) -> list[tuple[float, float, float]]:
        if not profile.pose_neutral:
            return [(lm.x, lm.y, lm.z) for lm in landmarks]
        return [
            (lm.x - ref[0], lm.y - ref[1], lm.z - ref[2])
            for lm, ref in zip(landmarks, profile.pose_neutral)
        ]


def fit_camera_intrinsics(
    width: int,
    height: int,
    *,
    horizontal_fov_deg: float = 60.0,
    profile: CalibrationProfile | None = None,
) -> CalibrationProfile:
    """Compute pinhole intrinsics ``{fx, fy, cx, cy}`` for optional 3D geometry."""
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or width <= 0
        or height <= 0
        or not is_finite_number(horizontal_fov_deg)
        or not (0.0 < float(horizontal_fov_deg) < 180.0)
    ):
        raise ValueError("width and height must be positive ints and horizontal_fov_deg must lie in (0, 180).")
    fx = (width * 0.5) / math.tan(math.radians(horizontal_fov_deg * 0.5))
    prof = profile or CalibrationProfile()
    prof.camera_intrinsics = {"fx": fx, "fy": fx, "cx": width * 0.5, "cy": height * 0.5}
    return prof


class FewShotPrototypeAdapter:
    """Explicit few-shot centroid adapter with out-of-distribution (``UNKNOWN``) rejection."""

    def __init__(self, *, max_distance: float = 0.65, min_confidence: float = 0.4) -> None:
        if not is_finite_number(max_distance) or float(max_distance) <= 0.0:
            raise ValueError("max_distance must be finite and positive.")
        if not is_finite_number(min_confidence) or not (0.0 <= float(min_confidence) <= 1.0):
            raise ValueError("min_confidence must be finite and within [0.0, 1.0].")
        self.max_distance = float(max_distance)
        self.min_confidence = float(min_confidence)
        self._prototypes: dict[str, tuple[float, ...]] = {}

    def fit(self, labeled_vectors: Mapping[str, Sequence[Sequence[float]]]) -> None:
        self._prototypes.clear()
        for label, vecs in labeled_vectors.items():
            if not vecs:
                continue
            dim = len(vecs[0])
            center = tuple(
                sum(float(v[i]) for v in vecs) / float(len(vecs))
                for i in range(dim)
            )
            self._prototypes[label] = center

    def predict(self, vector: Sequence[float]) -> tuple[str, float]:
        """Return ``(label, calibrated_confidence)`` or ``("UNKNOWN", 0.0)`` when OOD."""
        if not self._prototypes:
            return ("UNKNOWN", 0.0)
        best_lbl = "UNKNOWN"
        best_dist = math.inf
        for label, center in self._prototypes.items():
            if len(center) != len(vector):
                raise ValueError(f"Expected vector dimension {len(center)}, got {len(vector)}.")
            dist = math.sqrt(sum((float(a) - b) ** 2 for a, b in zip(vector, center)))
            if dist < best_dist:
                best_dist = dist
                best_lbl = label

        if not math.isfinite(best_dist) or best_dist > self.max_distance:
            return ("UNKNOWN", 0.0)
        conf = max(0.0, min(1.0, 1.0 - (best_dist / self.max_distance)))
        if conf < self.min_confidence:
            return ("UNKNOWN", 0.0)
        return (best_lbl, conf)

    def evaluate_rejected(self, samples: Sequence[tuple[str, Sequence[float]]]) -> dict[str, float]:
        """Evaluate baseline accuracy, false-positive rate on OOD, and coverage."""
        tp = total_in = ood_total = ood_fp = accepted = 0
        for expected, vec in samples:
            pred, _ = self.predict(vec)
            if pred != "UNKNOWN":
                accepted += 1
            if expected == "UNKNOWN":
                ood_total += 1
                if pred != "UNKNOWN":
                    ood_fp += 1
            else:
                total_in += 1
                if pred == expected:
                    tp += 1
        return {
            "in_class_accuracy": (tp / float(total_in)) if total_in else 0.0,
            "ood_false_positive_rate": (ood_fp / float(ood_total)) if ood_total else 0.0,
            "coverage": (accepted / float(len(samples))) if samples else 0.0,
        }


__all__ = [
    "CalibrationProfile",
    "FewShotPrototypeAdapter",
    "HandCalibrator",
    "PoseCalibrator",
    "fit_camera_intrinsics",
]
