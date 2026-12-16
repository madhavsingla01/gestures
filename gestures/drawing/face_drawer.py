"""Minimal backend-agnostic OpenCV drawing for face results."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gestures.drawing.common import (
    BaseResultRenderer,
    draw_bboxes,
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


def draw_face_results(
    image: np.ndarray,
    result: VisionResult,
    config: VisionConfig,
    drawing_style: DrawingStyle | None = None,
    copy: bool = True,
    *,
    style: DrawingStyle | None = None,
) -> np.ndarray:
    """Draw face landmarks, boxes, expressions, and stable tracking IDs when requested.

    Args:
        image: BGR image array.
        result: VisionResult from face detection.
        config: VisionConfig controlling elements to draw.
        drawing_style: Optional DrawingStyle instance.
        copy: If True, draws on a copy; if False, draws in-place.
        style: Keyword alias for ``drawing_style``.
    """
    output, width, height = prepare_canvas(image, copy=copy)
    if not result.detected or not result.landmarks:
        return output

    active_style = drawing_style if drawing_style is not None else style

    landmark_color = resolve_style_color(active_style, "landmark_color", (255, 200, 0))
    bbox_color = resolve_style_color(active_style, "bbox_color", (0, 255, 255))
    text_color = resolve_style_color(
        active_style,
        "annotation_color",
        (0, 255, 0),
        fallback_attr="text_color",
    )

    if config.landmark:
        for landmarks in result.landmarks:
            if not landmarks:
                continue
            points = landmarks_to_pixels(landmarks, width, height)
            draw_landmark_points(output, points, radius=1, color=landmark_color)

    if config.bbox and result.bbox:
        draw_bboxes(output, result.bbox, width, height, color=bbox_color, thickness=2)

    if config.annotations:
        for index, landmarks in enumerate(result.landmarks):
            if not landmarks:
                continue
            origin = landmark_anchor(landmarks, width, height, offset_y=-8, min_x=5, min_y=20)
            if origin is None:
                continue

            label = "Face"
            if result.track_ids and index < len(result.track_ids):
                label = f"Face {result.track_ids[index]}"

            if result.gesture and index < len(result.gesture):
                expr = result.gesture[index]
                expr_name = getattr(expr, "name", str(expr))
                if expr_name not in ("UNKNOWN", "None"):
                    label += f": {expr_name}"

            draw_label(output, label, origin, scale=0.6, color=text_color, thickness=2)

    return output


class FaceRenderer(BaseResultRenderer):
    """Concrete :class:`~gestures.core.protocols.ResultRenderer` for face results."""

    def __init__(
        self,
        config: VisionConfig | None = None,
        style: DrawingStyle | None = None,
    ) -> None:
        super().__init__(draw_face_results, config=config, style=style)


__all__ = ["FaceRenderer", "draw_face_results"]
