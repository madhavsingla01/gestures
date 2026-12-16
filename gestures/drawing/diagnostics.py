"""Tracking, gesture lifecycle, pipeline diagnostics overlays, and headless/3D helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from gestures.core.geometry import SkeletonTopology
from gestures.core.types import Landmark


@dataclass(frozen=True, slots=True)
class OverlayVisibility:
    """Selective visibility toggles to control visualization overhead."""

    show_landmarks: bool = True
    show_tracks: bool = True
    show_trails: bool = True
    show_gestures: bool = True
    show_diagnostics: bool = True


def _canvas(image: np.ndarray, *, copy: bool) -> np.ndarray:
    return np.copy(image) if copy else image


def draw_tracking_overlays(
    image: np.ndarray,
    tracks: Sequence[Any],
    *,
    show_trails: bool = True,
    copy: bool = True,
) -> np.ndarray:
    """Draw track IDs, observed/predicted badges, and motion trails without mutating inputs by default."""
    canvas = _canvas(image, copy=copy)
    h, w = canvas.shape[:2]

    for tr in tracks:
        pos = tr.position
        px = int(max(0, min(w - 1, round(float(pos[0]) * w))))
        py = int(max(0, min(h - 1, round(float(pos[1]) * h))))
        observed = getattr(tr, "observed", True)
        state_obj = getattr(tr, "state", "observed")
        state_str = getattr(state_obj, "value", str(state_obj))
        color = (0, 220, 120) if observed else (0, 180, 255)

        if show_trails and getattr(tr, "history", None):
            pts = [
                (
                    int(max(0, min(w - 1, round(float(p[0]) * w)))),
                    int(max(0, min(h - 1, round(float(p[1]) * h)))),
                )
                for p in tr.history
            ]
            for a, b in zip(pts, pts[1:]):
                cv2.line(canvas, a, b, color, 2, cv2.LINE_AA)

        cv2.circle(canvas, (px, py), 5, color, -1 if observed else 2, cv2.LINE_AA)
        tag = f"ID:{tr.track_id} ({'obs' if observed else state_str})"
        cv2.putText(
            canvas,
            tag,
            (px + 8, max(16, py - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def draw_gesture_overlays(
    image: np.ndarray,
    events: Sequence[Any],
    *,
    x: int = 12,
    y: int = 28,
    copy: bool = True,
) -> np.ndarray:
    """Render active gesture names, lifecycle states, hold durations & confidence."""
    canvas = _canvas(image, copy=copy)
    line_y = y
    for ev in events[:5]:
        gid = getattr(ev, "gesture_id", getattr(ev, "gesture_name", "UNKNOWN"))
        st = getattr(ev, "state", "")
        st_name = getattr(st, "value", getattr(st, "name", str(st)))
        dur = getattr(ev, "duration", 0.0)
        conf = getattr(ev, "confidence", None)
        conf_str = f" {float(conf):.2f}" if conf is not None else ""
        text = f"{gid} [{st_name}]{conf_str} ({float(dur):.2f}s)"
        cv2.putText(
            canvas,
            text,
            (x, line_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 220, 60),
            2,
            cv2.LINE_AA,
        )
        line_y += 22
    return canvas


def draw_diagnostics_hud(
    image: np.ndarray,
    *,
    source_id: str | None = None,
    frame_id: int | None = None,
    timestamp: float | None = None,
    latency_summary: Any = None,
    fps: float | None = None,
    copy: bool = True,
) -> np.ndarray:
    """Overlay source/frame metadata, resolution, and FPS/latency telemetry."""
    canvas = _canvas(image, copy=copy)
    h, w = canvas.shape[:2]
    lines: list[str] = [f"Res: {w}x{h}"]
    if source_id is not None or frame_id is not None:
        lines.append(f"Src: {source_id or 'unknown'} #{frame_id if frame_id is not None else '-'}")
    if timestamp is not None:
        lines.append(f"TS: {float(timestamp):.3f}s")
    if latency_summary is not None:
        lines.append(
            f"FPS: {latency_summary.throughput_fps:.1f} | p50: {latency_summary.p50_ms:.1f}ms | p95: {latency_summary.p95_ms:.1f}ms"
        )
    elif fps is not None:
        lines.append(f"FPS: {float(fps):.1f}")

    y_pos = h - 14 - max(0, (len(lines) - 1) * 18)
    for line in lines:
        cv2.putText(
            canvas,
            line,
            (10, max(16, y_pos)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 255, 180),
            1,
            cv2.LINE_AA,
        )
        y_pos += 18
    return canvas


def render_skeleton_svg(
    landmarks: Sequence[Landmark],
    topology: SkeletonTopology,
    *,
    width: int = 320,
    height: int = 240,
    stroke: str = "#00c878",
) -> str:
    """Headless non-OpenCV SVG output backend for landmarks + skeleton topology."""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
    ]
    n = len(landmarks)
    for a, b in topology.edges:
        if 0 <= a < n and 0 <= b < n:
            x1, y1 = landmarks[a].x * width, landmarks[a].y * height
            x2, y2 = landmarks[b].x * width, landmarks[b].y * height
            parts.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="2" />'
            )
    for lm in landmarks:
        cx, cy = lm.x * width, lm.y * height
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="{stroke}" />')
    parts.append("</svg>")
    return "\n".join(parts)


def draw_world_landmarks_3d_projection(
    landmarks: Sequence[Landmark],
    topology: SkeletonTopology | None = None,
    *,
    width: int = 320,
    height: int = 320,
    yaw_deg: float = 35.0,
    pitch_deg: float = 20.0,
) -> np.ndarray:
    """Render an isometric 3D wireframe preview image from 3D world landmarks."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if not landmarks:
        return canvas

    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy_v, sy_v = math.cos(yaw), math.sin(yaw)
    cp_v, sp_v = math.cos(pitch), math.sin(pitch)

    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    zs = [lm.z for lm in landmarks]
    cx0, cy0, cz0 = sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)

    projected: list[tuple[int, int]] = []
    scale = min(width, height) * 0.4
    for lm in landmarks:
        x, y, z = lm.x - cx0, lm.y - cy0, lm.z - cz0
        rx = x * cy_v + z * sy_v
        rz = -x * sy_v + z * cy_v
        ry = y * cp_v - rz * sp_v
        px = int(max(0, min(width - 1, round(width * 0.5 + rx * scale))))
        py = int(max(0, min(height - 1, round(height * 0.5 + ry * scale))))
        projected.append((px, py))

    if topology is not None:
        for a, b in topology.edges:
            if 0 <= a < len(projected) and 0 <= b < len(projected):
                cv2.line(canvas, projected[a], projected[b], (80, 220, 255), 2, cv2.LINE_AA)
    for px, py in projected:
        cv2.circle(canvas, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)
    return canvas


def export_annotated_image(image: np.ndarray, path: str | Path) -> Path:
    """Explicitly save an annotated image to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out), image)
    if not ok:
        raise OSError(f"Failed to export annotated image to {str(out)!r}.")
    return out


class DiagnosticsRenderer:
    """Unified composable renderer isolating overlays cleanly from inference."""

    def __init__(self, visibility: OverlayVisibility | None = None) -> None:
        self.visibility = visibility or OverlayVisibility()

    def render(
        self,
        image: np.ndarray,
        *,
        tracks: Sequence[Any] = (),
        events: Sequence[Any] = (),
        source_id: str | None = None,
        frame_id: int | None = None,
        timestamp: float | None = None,
        latency_summary: Any = None,
        copy: bool = True,
    ) -> np.ndarray:
        canvas = np.copy(image) if copy else image
        if self.visibility.show_tracks and tracks:
            canvas = draw_tracking_overlays(
                canvas,
                tracks,
                show_trails=self.visibility.show_trails,
                copy=False,
            )
        if self.visibility.show_gestures and events:
            canvas = draw_gesture_overlays(canvas, events, copy=False)
        if self.visibility.show_diagnostics:
            canvas = draw_diagnostics_hud(
                canvas,
                source_id=source_id,
                frame_id=frame_id,
                timestamp=timestamp,
                latency_summary=latency_summary,
                copy=False,
            )
        return canvas


__all__ = [
    "DiagnosticsRenderer",
    "OverlayVisibility",
    "draw_diagnostics_hud",
    "draw_gesture_overlays",
    "draw_tracking_overlays",
    "draw_world_landmarks_3d_projection",
    "export_annotated_image",
    "render_skeleton_svg",
]
