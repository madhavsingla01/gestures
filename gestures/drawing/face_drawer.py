"""Minimal backend-agnostic OpenCV drawing for face results."""

from __future__ import annotations

import cv2
import numpy as np


def draw_face_results(image, result, config, drawing_style=None, copy: bool = True):
    """Draw face landmarks, boxes, expressions, and stable tracking IDs when requested.
    
    Args:
        image: BGR image array.
        result: VisionResult from face detection.
        config: VisionConfig controlling elements to draw.
        drawing_style: Optional DrawingStyle instance.
        copy: If True, draws on a copy; if False, draws in-place.
    """
    output = np.copy(image) if copy else image
    if not result.detected or not result.landmarks:
        return output
    height, width = output.shape[:2]


    # Resolve colors (fallback to cyan/yellow if style not specified)
    landmark_color = (255, 200, 0)
    bbox_color = (0, 255, 255)
    text_color = (0, 255, 0)
    if drawing_style is not None:
        if hasattr(drawing_style, "landmark_color"):
            landmark_color = drawing_style.landmark_color
        if hasattr(drawing_style, "bbox_color"):
            bbox_color = drawing_style.bbox_color
        if hasattr(drawing_style, "text_color"):
            text_color = drawing_style.text_color

    if config.landmark:
        for landmarks in result.landmarks:
            for point in landmarks:
                cv2.circle(output, (int(point.x * width), int(point.y * height)), 1, landmark_color, -1, cv2.LINE_AA)

    if config.bbox and result.bbox:
        for bbox in result.bbox:
            cv2.rectangle(
                output,
                (int(bbox.x_min * width), int(bbox.y_min * height)),
                (int(bbox.x_max * width), int(bbox.y_max * height)),
                bbox_color,
                2,
            )

    if config.annotations:
        for index, landmarks in enumerate(result.landmarks):
            label = "Face"
            if result.track_ids and index < len(result.track_ids):
                label = f"Face {result.track_ids[index]}"

            if result.gesture and index < len(result.gesture):
                expr = result.gesture[index]
                expr_name = getattr(expr, "name", str(expr))
                if expr_name not in ("UNKNOWN", "None"):
                    label += f": {expr_name}"

            x = max(5, int(min(point.x for point in landmarks) * width))
            y = max(20, int(min(point.y for point in landmarks) * height) - 8)
            cv2.putText(output, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2, cv2.LINE_AA)
    return output
