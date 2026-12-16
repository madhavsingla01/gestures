"""Dynamic Time Warping (DTW) template matcher for variable-speed temporal gestures."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

from gestures.core.geometry import Vec3
from gestures.gesture.classifier import BaseTemporalClassifier, ClassificationResult
from gestures.temporal.trajectory import resample_trajectory, sequence_positions


def _vec_dist(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"DTW vector dimension mismatch: got {len(a)} vs {len(b)}.")
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def dtw_distance(
    seq_a: Sequence[Sequence[float]],
    seq_b: Sequence[Sequence[float]],
    *,
    window: int | None = None,
) -> float:
    """Compute normalized per-step Dynamic Time Warping distance between two sequences."""
    n = len(seq_a)
    m = len(seq_b)
    if n == 0 or m == 0:
        return math.inf

    w = max(n, m) if window is None else max(int(window), abs(n - m))
    dp = [[math.inf] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for i in range(1, n + 1):
        j_start = max(1, i - w)
        j_end = min(m, i + w)
        row_a = seq_a[i - 1]
        for j in range(j_start, j_end + 1):
            cost = _vec_dist(row_a, seq_b[j - 1])
            dp[i][j] = cost + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    total = dp[n][m]
    if not math.isfinite(total):
        return math.inf
    return total / float(n + m)


def _normalize_shape_sequence(points: Sequence[Vec3]) -> list[Vec3]:
    if not points:
        return []
    origin = points[0]
    return [(p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]) for p in points]


@dataclass(frozen=True, slots=True)
class DTWTemplate:
    """Reference trajectory template for :class:`DTWTemporalClassifier`."""

    label: str
    points: tuple[Vec3, ...]
    max_distance: float = 0.25


class DTWTemporalClassifier(BaseTemporalClassifier):
    """Variable-speed DTW trajectory matcher with explicit unknown rejection."""

    def __init__(
        self,
        templates: Sequence[DTWTemplate],
        *,
        min_frames: int = 4,
        position_key: str = "wrist",
        resample_count: int | None = 16,
        relative_to_start: bool = True,
        sakoe_chiba_window: int | None = None,
        feature_fn: Callable[[Sequence[Any]], Sequence[Sequence[float]]] | None = None,
    ) -> None:
        if isinstance(min_frames, bool) or min_frames < 1:
            raise ValueError("min_frames must be at least 1.")
        if resample_count is not None and (isinstance(resample_count, bool) or resample_count < 1):
            raise ValueError("resample_count must be at least 1 when provided.")
        self.templates = list(templates)
        self.min_frames = min_frames
        self.position_key = position_key
        self.resample_count = resample_count
        self.relative_to_start = relative_to_start
        self.sakoe_chiba_window = sakoe_chiba_window
        self.feature_fn = feature_fn
        self._prepared_templates: list[tuple[DTWTemplate, list[Sequence[float]]]] = [
            (tpl, self._prepare_template_points(tpl)) for tpl in self.templates
        ]

    def _prepare_template_points(self, tpl: DTWTemplate) -> list[Sequence[float]]:
        if self.feature_fn is not None:
            return [tuple(float(v) for v in pt) for pt in tpl.points]
        tpl_pts = list(tpl.points)
        if self.relative_to_start:
            tpl_pts = _normalize_shape_sequence(tpl_pts)
        if self.resample_count is not None and len(tpl_pts) >= 2:
            tpl_pts = resample_trajectory(tpl_pts, self.resample_count)
        return list(tpl_pts)

    def _encode_sequence(self, sequence: Sequence[Any]) -> tuple[list[Sequence[float]], tuple[float, float]]:
        if self.feature_fn is not None:
            encoded = list(self.feature_fn(sequence))
            t0 = float(getattr(sequence[0], "timestamp", 0.0)) if sequence else 0.0
            t1 = float(getattr(sequence[-1], "timestamp", 0.0)) if sequence else 0.0
            return encoded, (t0, t1)

        timed_pts = sequence_positions(sequence, position_key=self.position_key)
        if not timed_pts:
            return [], (0.0, 0.0)
        pts = [p for _, p in timed_pts]
        if self.relative_to_start:
            pts = _normalize_shape_sequence(pts)
        if self.resample_count is not None and len(pts) >= 2:
            pts = resample_trajectory(pts, self.resample_count)
        encoded_pts: list[Sequence[float]] = list(pts)
        return encoded_pts, (timed_pts[0][0], timed_pts[-1][0])

    def classify_sequence(self, sequence: Sequence[Any]) -> ClassificationResult:
        """Match sequence against stored DTW templates or return ``UNKNOWN``."""
        if len(sequence) < self.min_frames or not self._prepared_templates:
            return ClassificationResult(label="UNKNOWN", confidence=0.0, metadata={"reason": "insufficient_frames"})

        query, interval = self._encode_sequence(sequence)
        if len(query) < 2:
            return ClassificationResult(label="UNKNOWN", confidence=0.0, metadata={"reason": "insufficient_points"})

        best_label = "UNKNOWN"
        best_dist = math.inf
        best_limit = 0.0
        nearest_dist = math.inf
        for tpl, tpl_pts in self._prepared_templates:
            dist = dtw_distance(query, tpl_pts, window=self.sakoe_chiba_window)
            if dist < nearest_dist:
                nearest_dist = dist
            if math.isfinite(dist) and dist <= tpl.max_distance and dist < best_dist:
                best_dist = dist
                best_label = tpl.label
                best_limit = tpl.max_distance

        if best_label == "UNKNOWN":
            return ClassificationResult(
                label="UNKNOWN",
                confidence=0.0,
                metadata={"dtw_distance": nearest_dist, "observation_interval": interval},
            )

        confidence = max(0.0, min(1.0, 1.0 - (best_dist / max(best_limit, 1e-9))))
        return ClassificationResult(
            label=best_label,
            confidence=confidence,
            metadata={"dtw_distance": best_dist, "observation_interval": interval},
        )


__all__ = [
    "DTWTemplate",
    "DTWTemporalClassifier",
    "dtw_distance",
]
