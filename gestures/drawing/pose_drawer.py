"""Minimal backend-agnostic OpenCV drawing for pose results."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gestures.drawing.common import (
    BaseResultRenderer,
    draw_bboxes,
    draw_connections,
    draw_label,
    draw_landmark_points,
    landmark_anchor,
    landmarks_to_pixels,
    prepare_canvas,
    resolve_style_color,
)

if TYPE_CHECKING:
    from gestures.core.config import VisionConfig
    from gestures.core.result import VisionResult
    from gestures.drawing.style import DrawingStyle

# MediaPipe PoseLandmarker topology.
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (29, 31), (30, 32),
]


def draw_pose_results(
    image: np.ndarray,
    result: VisionResult,
    config: VisionConfig,
    copy: bool = True,
    *,
    style: DrawingStyle | None = None,
    drawing_style: DrawingStyle | None = None,
) -> np.ndarray:
    """Draw normalized pose landmarks and their standard skeleton.

    Args:
        image: BGR image array.
        result: VisionResult from pose detection.
        config: VisionConfig controlling elements to draw.
        copy: If True, draws on a copy; if False, draws in-place.
        style: Optional DrawingStyle instance.
        drawing_style: Keyword alias for ``style``.
    """
    output, width, height = prepare_canvas(image, copy=copy)
    if not result.detected or not result.landmarks:
        return output

    active_style = style if style is not None else drawing_style
    connection_color = resolve_style_color(active_style, "connection_color", (0, 255, 255))
    connection_thickness = getattr(active_style, "connection_thickness", 2) if active_style is not None else 2
    landmark_color = resolve_style_color(active_style, "landmark_color", (0, 140, 255))
    landmark_radius = getattr(active_style, "landmark_radius", 2) if active_style is not None else 2
    bbox_color = resolve_style_color(active_style, "bbox_color", (0, 255, 255))
    bbox_thickness = getattr(active_style, "bbox_thickness", 2) if active_style is not None else 2
    annotation_color = resolve_style_color(active_style, "annotation_color", (0, 255, 255))
    annotation_scale = getattr(active_style, "annotation_scale", 0.8) if active_style is not None else 0.8
    annotation_thickness = getattr(active_style, "annotation_thickness", 2) if active_style is not None else 2

    if config.landmark:
        for landmarks in result.landmarks:
            if not landmarks:
                continue
            points = landmarks_to_pixels(landmarks, width, height)
            if getattr(config, "connections", True):
                draw_connections(
                    output,
                    points,
                    POSE_CONNECTIONS,
                    connection_color,
                    thickness=connection_thickness,
                )
            draw_landmark_points(output, points, radius=landmark_radius, color=landmark_color)

    if config.bbox and result.bbox:
        draw_bboxes(output, result.bbox, width, height, color=bbox_color, thickness=bbox_thickness)

    if getattr(config, "annotations", False) and result.landmarks:
        for i, landmarks in enumerate(result.landmarks):
            if not landmarks:
                continue
            origin = landmark_anchor(landmarks, width, height, offset_y=-15, min_x=10, min_y=30)
            if origin is None:
                continue

            label_parts = []
            track_ids = getattr(result, "track_ids", None)
            if track_ids and i < len(track_ids):
                label_parts.append(f"[ID {track_ids[i]}]")

            action_list = getattr(result, "gesture", None) or getattr(result, "action", None)
            if action_list and i < len(action_list):
                action = action_list[i]
                if action and hasattr(action, "name") and action.name != "UNKNOWN":
                    label_parts.append(action.name.replace("_", " ").title())
                elif isinstance(action, str) and action != "UNKNOWN":
                    label_parts.append(action)

            if label_parts:
                draw_label(
                    output,
                    " ".join(label_parts),
                    origin,
                    scale=annotation_scale,
                    color=annotation_color,
                    thickness=annotation_thickness,
                )

    return output


class PoseRenderer(BaseResultRenderer):
    """Concrete :class:`~gestures.core.protocols.ResultRenderer` for pose results."""

    def __init__(
        self,
        config: VisionConfig | None = None,
        style: DrawingStyle | None = None,
    ) -> None:
        super().__init__(draw_pose_results, config=config, style=style)


__all__ = ["POSE_CONNECTIONS", "PoseRenderer", "draw_pose_results"]
