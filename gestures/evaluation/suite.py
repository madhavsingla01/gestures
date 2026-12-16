"""Reproducible evaluation reports for recognition, tracking, temporal boundaries & robustness."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import platform
from typing import Any

import numpy as np

from gestures.core.advanced_tracker import evaluate_track_continuity
from gestures.core.types import BBox
from gestures.training.trainer import EvaluationMetrics, evaluate_predictions


@dataclass(frozen=True, slots=True)
class RecognitionEvalReport:
    """Recognition quality report tagged with dataset, split, and class distribution."""

    dataset_name: str
    split_strategy: str
    class_distribution: dict[str, int]
    metrics: EvaluationMetrics
    environment: dict[str, str]


@dataclass(frozen=True, slots=True)
class TemporalBoundaryReport:
    """Event timing latency, missed gesture, and false-activation summary."""

    expected_count: int
    detected_count: int
    matched: int
    missed: int
    false_activations: int
    mean_boundary_error_ms: float


def evaluate_recognition_report(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    dataset_name: str,
    split_strategy: str,
    labels: Sequence[str] | None = None,
) -> RecognitionEvalReport:
    metrics = evaluate_predictions(y_true, y_pred, labels=labels)
    return RecognitionEvalReport(
        dataset_name=dataset_name,
        split_strategy=split_strategy,
        class_distribution=dict(Counter(y_true)),
        metrics=metrics,
        environment={"python": platform.python_version(), "os": platform.system()},
    )


def evaluate_tracking_continuity_report(
    ground_truth_ids: Sequence[int | None],
    predicted_ids: Sequence[int | None],
) -> dict[str, Any]:
    id_switches, fragmentations = evaluate_track_continuity(ground_truth_ids, predicted_ids)
    total_visible = sum(1 for g in ground_truth_ids if g is not None)
    tracked_visible = sum(
        1 for g, p in zip(ground_truth_ids, predicted_ids) if g is not None and p is not None
    )
    continuity = (tracked_visible / float(total_visible)) if total_visible else 1.0
    return {
        "id_switches": id_switches,
        "fragmentations": fragmentations,
        "continuity_ratio": continuity,
        "visible_frames": total_visible,
    }


def evaluate_temporal_boundaries(
    expected: Sequence[tuple[str, float]],
    detected: Sequence[tuple[str, float]],
    *,
    tolerance_seconds: float = 0.25,
) -> TemporalBoundaryReport:
    """Greedy one-to-one matching of ``(label, timestamp)`` event boundaries."""
    used_det: set[int] = set()
    errors_ms: list[float] = []
    matched = 0

    for exp_lbl, exp_ts in expected:
        best_idx = -1
        best_err = float("inf")
        for idx, (det_lbl, det_ts) in enumerate(detected):
            if idx in used_det or det_lbl != exp_lbl:
                continue
            err = abs(float(det_ts) - float(exp_ts))
            if err <= tolerance_seconds and err < best_err:
                best_err = err
                best_idx = idx
        if best_idx >= 0:
            used_det.add(best_idx)
            matched += 1
            errors_ms.append(best_err * 1000.0)

    missed = len(expected) - matched
    false_acts = len(detected) - matched
    mean_err = (sum(errors_ms) / float(len(errors_ms))) if errors_ms else 0.0
    return TemporalBoundaryReport(
        expected_count=len(expected),
        detected_count=len(detected),
        matched=matched,
        missed=missed,
        false_activations=false_acts,
        mean_boundary_error_ms=mean_err,
    )


def apply_synthetic_perturbation(
    image: np.ndarray,
    *,
    brightness_delta: float = 0.0,
    gaussian_noise_std: float = 0.0,
    occlude_box: BBox | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Apply deterministic synthetic lighting, noise, or occlusion degradation for robustness tests."""
    out = image.astype(np.float32).copy()
    if brightness_delta != 0.0:
        out += float(brightness_delta)
    if gaussian_noise_std > 0.0:
        rng = np.random.default_rng(seed)
        out += rng.normal(0.0, float(gaussian_noise_std), size=out.shape).astype(np.float32)
    out = np.clip(out, 0.0, 255.0).astype(np.uint8)
    if occlude_box is not None:
        h, w = out.shape[:2]
        x1 = max(0, min(w, int(round(occlude_box.x_min * w))))
        y1 = max(0, min(h, int(round(occlude_box.y_min * h))))
        x2 = max(x1, min(w, int(round(occlude_box.x_max * w))))
        y2 = max(y1, min(h, int(round(occlude_box.y_max * h))))
        out[y1:y2, x1:x2] = 0
    return out


__all__ = [
    "RecognitionEvalReport",
    "TemporalBoundaryReport",
    "apply_synthetic_perturbation",
    "evaluate_recognition_report",
    "evaluate_temporal_boundaries",
    "evaluate_tracking_continuity_report",
]
