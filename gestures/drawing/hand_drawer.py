"""Hand visualization using cv2 (backend-agnostic, no MediaPipe drawing dependency)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gestures.drawing.colors import resolve_color
from gestures.drawing.common import (
    BaseResultRenderer,
    draw_bboxes,
    draw_connections,
    draw_label,
    draw_landmark_points,
    landmark_anchor,
    landmarks_to_pixels,
    prepare_canvas,
)
from gestures.drawing.style import DrawingStyle

if TYPE_CHECKING:
    from gestures.core.config import VisionConfig
    from gestures.core.result import VisionResult

# Standard MediaPipe hand skeleton topology (21 landmarks, 21 connections)
HAND_CONNECTIONS: list[tuple[int, int]] = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle finger
    (5, 9), (9, 10), (10, 11), (11, 12),
    # Ring finger
    (9, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (13, 17), (17, 18), (18, 19), (19, 20),
    # Palm base
    (0, 17),
]

# Which connections belong to which finger group
_FINGER_GROUP_CONNECTIONS = {
    "thumb": [(0, 1), (1, 2), (2, 3), (3, 4)],
    "index": [(0, 5), (5, 6), (6, 7), (7, 8)],
    "middle": [(5, 9), (9, 10), (10, 11), (11, 12)],
    "ring": [(9, 13), (13, 14), (14, 15), (15, 16)],
    "pinky": [(13, 17), (17, 18), (18, 19), (19, 20)],
    "palm": [(0, 17)],
}


def _build_connection_colors(style: DrawingStyle) -> dict[tuple[int, int], tuple[int, int, int]]:
    """Build a connection -> color lookup from the DrawingStyle."""
    color_map: dict[tuple[int, int], tuple[int, int, int]] = {}
    group_to_attr = {
        "thumb": resolve_color(style.thumb_color),
        "index": resolve_color(style.index_color),
        "middle": resolve_color(style.middle_color),
        "ring": resolve_color(style.ring_color),
        "pinky": resolve_color(style.pinky_color),
        "palm": resolve_color(style.palm_color),
    }
    for group_name, conns in _FINGER_GROUP_CONNECTIONS.items():
        color = group_to_attr[group_name]
        for conn in conns:
            color_map[conn] = color
    return color_map


_DEFAULT_STYLE = DrawingStyle()
_DEFAULT_CONNECTION_COLORS = _build_connection_colors(_DEFAULT_STYLE)


def draw_hand_results(
    image: np.ndarray,
    result: VisionResult,
    config: VisionConfig,
    style: DrawingStyle | None = None,
    copy: bool = True,
    *,
    drawing_style: DrawingStyle | None = None,
) -> np.ndarray:
    """Draws landmarks, bounding boxes, and gestures onto the image based on config.

    Uses only cv2 drawing primitives — no dependency on MediaPipe's
    visualization module — making this fully backend-agnostic.

    Args:
        image: BGR image array.
        result: VisionResult from hand detection.
        config: VisionConfig controlling elements to draw.
        style: Optional DrawingStyle object. If None, uses default style.
        copy: If True, draws onto a copy. If False, draws in-place for performance.
        drawing_style: Keyword alias for ``style``.
    """
    active_style = style if style is not None else drawing_style
    if active_style is None:
        active_style = _DEFAULT_STYLE
        conn_colors = _DEFAULT_CONNECTION_COLORS
    elif active_style.colorful_connections:
        conn_colors = _build_connection_colors(active_style)
    else:
        conn_color = resolve_color(active_style.connection_color)
        conn_colors = {conn: conn_color for conn in HAND_CONNECTIONS}

    output_image, w, h = prepare_canvas(image, copy=copy)
    if not result.detected or not result.landmarks:
        return output_image

    # Draw landmarks and connections
    if config.landmark:
        landmark_color = resolve_color(active_style.landmark_color)
        landmark_border = resolve_color(active_style.landmark_border_color)
        default_conn_color = resolve_color(active_style.connection_color)
        for hand_landmarks in result.landmarks:
            if not hand_landmarks:
                continue
            points = landmarks_to_pixels(hand_landmarks, w, h)
            if getattr(config, "connections", True):
                draw_connections(
                    output_image,
                    points,
                    HAND_CONNECTIONS,
                    conn_colors,
                    thickness=active_style.connection_thickness,
                    default_color=default_conn_color,
                )
            draw_landmark_points(
                output_image,
                points,
                radius=active_style.landmark_radius,
                color=landmark_color,
                border_color=landmark_border,
                border_thickness=1,
            )

    # Draw Bounding Box
    if config.bbox and result.bbox is not None:
        draw_bboxes(
            output_image,
            result.bbox,
            w,
            h,
            color=resolve_color(active_style.bbox_color),
            thickness=active_style.bbox_thickness,
            padding=active_style.bbox_padding,
        )

    # Draw Annotations Text (Handedness, ID, and Gesture)
    if getattr(config, "annotations", False) and result.landmarks:
        annotation_color = resolve_color(active_style.annotation_color)
        for i, hand_landmarks in enumerate(result.landmarks):
            if not hand_landmarks:
                continue
            origin = landmark_anchor(hand_landmarks, w, h, offset_x=-20, offset_y=-30)
            if origin is None:
                continue

            handedness = "Hand"
            if result.handedness and i < len(result.handedness):
                handedness = result.handedness[i]

            track_ids = getattr(result, "track_ids", None)
            if track_ids and i < len(track_ids):
                track_id = track_ids[i]
                handedness = f"[ID {track_id}] {handedness}"

            text = handedness
            if result.gesture and i < len(result.gesture):
                gesture_def = result.gesture[i]
                if gesture_def and gesture_def.name != "UNKNOWN":
                    name = getattr(gesture_def, "display_name", gesture_def.name)
                    text += f": {name}"

            draw_label(
                output_image,
                text,
                origin,
                scale=active_style.annotation_scale,
                color=annotation_color,
                thickness=active_style.annotation_thickness,
            )

    return output_image


class HandRenderer(BaseResultRenderer):
    """Concrete :class:`~gestures.core.protocols.ResultRenderer` for hand results."""

    def __init__(
        self,
        config: VisionConfig | None = None,
        style: DrawingStyle | None = None,
    ) -> None:
        super().__init__(draw_hand_results, config=config, style=style)


__all__ = ["HAND_CONNECTIONS", "HandRenderer", "draw_hand_results"]
