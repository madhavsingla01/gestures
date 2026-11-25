"""Hand visualization using cv2 (backend-agnostic, no MediaPipe drawing dependency)."""

from __future__ import annotations

import cv2
import numpy as np
from typing import TYPE_CHECKING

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
    "thumb":  [(0, 1), (1, 2), (2, 3), (3, 4)],
    "index":  [(0, 5), (5, 6), (6, 7), (7, 8)],
    "middle": [(5, 9), (9, 10), (10, 11), (11, 12)],
    "ring":   [(9, 13), (13, 14), (14, 15), (15, 16)],
    "pinky":  [(13, 17), (17, 18), (18, 19), (19, 20)],
    "palm":   [(0, 17)],
}


def _build_connection_colors(style) -> dict[tuple[int, int], tuple[int, int, int]]:
    """Build a connection → color lookup from the DrawingStyle."""
    color_map = {}
    group_to_attr = {
        "thumb": style.thumb_color,
        "index": style.index_color,
        "middle": style.middle_color,
        "ring": style.ring_color,
        "pinky": style.pinky_color,
        "palm": style.palm_color,
    }
    for group_name, conns in _FINGER_GROUP_CONNECTIONS.items():
        color = group_to_attr[group_name]
        for conn in conns:
            color_map[conn] = color
    return color_map


from gestures.drawing.style import DrawingStyle

_DEFAULT_STYLE = DrawingStyle()
_DEFAULT_CONNECTION_COLORS = _build_connection_colors(_DEFAULT_STYLE)


def draw_hand_results(
    image: np.ndarray,
    result: VisionResult,
    config: VisionConfig,
    style: DrawingStyle | None = None,
    copy: bool = True,
) -> np.ndarray:
    """Draws landmarks, bounding boxes, and gestures onto the image based on config.

    Uses only cv2 drawing primitives — no dependency on MediaPipe's
    visualization module — making this fully backend-agnostic.
    
    Args:
        style: Optional DrawingStyle object. If None, uses default style.
        copy: If True, draws onto a copy. If False, draws in-place for performance.
    """
    if style is None:
        style = _DEFAULT_STYLE
        conn_colors = _DEFAULT_CONNECTION_COLORS
    elif style.colorful_connections:
        conn_colors = _build_connection_colors(style)
    else:
        conn_colors = {conn: style.connection_color for conn in HAND_CONNECTIONS}
    
    output_image = np.copy(image) if copy else image
    h, w, _ = output_image.shape

    if not result.detected or not result.landmarks:
        return output_image

    # Draw landmarks and connections
    if config.landmark:

        
        for hand_landmarks in result.landmarks:
            # Convert normalized coords to pixel coords
            points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

            # Draw connections first (so dots appear on top)
            if getattr(config, 'connections', True):
                for (i, j) in HAND_CONNECTIONS:
                    if i < len(points) and j < len(points):
                        color = conn_colors.get((i, j), style.connection_color)
                        cv2.line(output_image, points[i], points[j], color, style.connection_thickness, cv2.LINE_AA)

            # Draw landmark dots
            for pt in points:
                cv2.circle(output_image, pt, style.landmark_radius, style.landmark_color, -1, cv2.LINE_AA)
                cv2.circle(output_image, pt, style.landmark_radius, style.landmark_border_color, 1, cv2.LINE_AA)

    # Draw Bounding Box
    if config.bbox and result.bbox is not None:
        for bbox in result.bbox:
            px_min, py_min = int(bbox.x_min * w), int(bbox.y_min * h)
            px_max, py_max = int(bbox.x_max * w), int(bbox.y_max * h)
            pad = style.bbox_padding
            cv2.rectangle(output_image, (px_min - pad, py_min - pad), (px_max + pad, py_max + pad), 
                          style.bbox_color, style.bbox_thickness)

    # Draw Annotations Text (Handedness, ID, and Gesture)
    if getattr(config, 'annotations', False) and result.landmarks:
        for i, hand_landmarks in enumerate(result.landmarks):
            x_min = min(lm.x for lm in hand_landmarks)
            y_min = min(lm.y for lm in hand_landmarks)
            px_min, py_min = int(x_min * w), int(y_min * h)

            # Extract handedness from the normalized result
            handedness = "Hand"
            if result.handedness and i < len(result.handedness):
                handedness = result.handedness[i]
            
            # Add track ID if available
            if getattr(result, 'track_ids', None) and i < len(result.track_ids):
                track_id = result.track_ids[i]
                handedness = f"[ID {track_id}] {handedness}"

            text = handedness

            # Append gesture name if available and not UNKNOWN
            if result.gesture and i < len(result.gesture):
                gesture_def = result.gesture[i]
                if gesture_def and gesture_def.name != "UNKNOWN":
                    name = getattr(gesture_def, 'display_name', gesture_def.name)
                    text += f": {name}"

            cv2.putText(output_image, text, (px_min - 20, py_min - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, style.annotation_scale, 
                        style.annotation_color, style.annotation_thickness, cv2.LINE_AA)

    return output_image
