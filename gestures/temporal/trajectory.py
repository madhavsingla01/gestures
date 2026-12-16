"""Trajectory geometry, speed, acceleration, curvature, and variable-speed resampling."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

from gestures.core.geometry import Vec3, angular_difference, is_finite_number


@dataclass(frozen=True, slots=True)
class TrajectoryStats:
    """Kinematic and shape summary over a timestamped point trajectory."""

    point_count: int
    start_timestamp: float
    end_timestamp: float
    duration: float
    net_displacement: Vec3
    net_distance: float
    path_length: float
    directness: float
    mean_speed: float
    peak_speed: float
    acceleration_rms: float
    mean_curvature: float


def sequence_positions(
    sequence: Sequence[Any],
    *,
    position_key: str = "wrist",
    require_timestamp: bool = True,
) -> list[tuple[float, Vec3]]:
    """Extract ``(timestamp, (x, y, z))`` pairs from a FeatureFrame sequence."""
    extracted: list[tuple[float, Vec3]] = []
    for frame in sequence:
        pos = frame.features.positions.get(position_key)
        if pos is None or len(pos) < 3:
            continue
        if not all(is_finite_number(v) for v in pos[:3]):
            continue
        raw_ts = getattr(frame, "timestamp", None if require_timestamp else 0.0)
        if raw_ts is not None and is_finite_number(raw_ts):
            extracted.append((float(raw_ts), (float(pos[0]), float(pos[1]), float(pos[2]))))
    return extracted


def extract_trajectory_stats(
    sequence: Sequence[Any],
    *,
    position_key: str = "wrist",
) -> TrajectoryStats:
    """Compute timestamp-aware trajectory metrics from a feature sequence."""
    pts = sequence_positions(sequence, position_key=position_key)
    if not pts:
        return TrajectoryStats(0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    t_start = pts[0][0]
    t_end = pts[-1][0]
    duration = max(0.0, t_end - t_start)
    p0 = pts[0][1]
    p1 = pts[-1][1]
    net_disp = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    net_dist = math.hypot(net_disp[0], net_disp[1], net_disp[2])

    path_len = 0.0
    timed_path_len = 0.0
    timed_duration = 0.0
    speeds: list[float] = []
    step_dts: list[float] = []
    headings: list[float] = []

    for (ta, pa), (tb, pb) in zip(pts, pts[1:]):
        dx = pb[0] - pa[0]
        dy = pb[1] - pa[1]
        dz = pb[2] - pa[2]
        seg = math.hypot(dx, dy, dz)
        path_len += seg
        dt = tb - ta
        if dt > 1e-6:
            timed_path_len += seg
            timed_duration += dt
            speeds.append(seg / dt)
            step_dts.append(dt)
        if math.hypot(dx, dy) > 1e-9:
            headings.append(math.degrees(math.atan2(dy, dx)))

    directness = (net_dist / path_len) if path_len > 1e-9 else 0.0
    mean_speed = (timed_path_len / timed_duration) if timed_duration > 1e-6 else 0.0
    peak_speed = max(speeds) if speeds else 0.0

    accels: list[float] = []
    for (s0, dt0), (s1, dt1) in zip(zip(speeds, step_dts), zip(speeds[1:], step_dts[1:])):
        dt_avg = 0.5 * (dt0 + dt1)
        if dt_avg > 1e-6:
            accels.append((s1 - s0) / dt_avg)
    acc_rms = math.sqrt(sum(a * a for a in accels) / len(accels)) if accels else 0.0

    turn_angles = [abs(angular_difference(h0, h1)) for h0, h1 in zip(headings, headings[1:])]
    mean_curv = (sum(turn_angles) / path_len) if (turn_angles and path_len > 1e-9) else 0.0

    return TrajectoryStats(
        point_count=len(pts),
        start_timestamp=t_start,
        end_timestamp=t_end,
        duration=duration,
        net_displacement=net_disp,
        net_distance=net_dist,
        path_length=path_len,
        directness=directness,
        mean_speed=mean_speed,
        peak_speed=peak_speed,
        acceleration_rms=acc_rms,
        mean_curvature=mean_curv,
    )


def resample_trajectory(points: Sequence[Vec3], num_samples: int = 16) -> list[Vec3]:
    """Uniformly arc-length resample a 3D trajectory to ``num_samples`` points."""
    if isinstance(num_samples, bool) or num_samples < 1:
        raise ValueError("num_samples must be at least 1.")
    if not points:
        return []
    for idx, pt in enumerate(points):
        if len(pt) < 3 or not all(is_finite_number(v) for v in pt[:3]):
            raise ValueError(f"points[{idx}] must have 3 finite coordinates.")
    if len(points) == 1 or num_samples == 1:
        p0 = points[0]
        return [(float(p0[0]), float(p0[1]), float(p0[2])) for _ in range(num_samples)]

    cum = [0.0]
    for a, b in zip(points, points[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]))
    total = cum[-1]
    if total <= 1e-9:
        p0 = points[0]
        return [(float(p0[0]), float(p0[1]), float(p0[2])) for _ in range(num_samples)]

    out: list[Vec3] = []
    seg_idx = 0
    for k in range(num_samples):
        target = total * (k / float(num_samples - 1))
        while seg_idx < len(cum) - 2 and cum[seg_idx + 1] < target:
            seg_idx += 1
        span = cum[seg_idx + 1] - cum[seg_idx]
        alpha = ((target - cum[seg_idx]) / span) if span > 1e-12 else 0.0
        a = points[seg_idx]
        b = points[seg_idx + 1]
        out.append(
            (
                a[0] + (b[0] - a[0]) * alpha,
                a[1] + (b[1] - a[1]) * alpha,
                a[2] + (b[2] - a[2]) * alpha,
            )
        )
    return out


__all__ = [
    "TrajectoryStats",
    "extract_trajectory_stats",
    "resample_trajectory",
    "sequence_positions",
]
