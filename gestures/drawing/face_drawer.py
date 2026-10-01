"""Minimal backend-agnostic OpenCV drawing for face results."""

from __future__ import annotations

import cv2
import numpy as np


def draw_face_results(image, result, config):
    """Draw face landmarks, boxes, and stable tracking IDs when requested."""
    output = np.copy(image)
    if not result.detected or not result.landmarks:
        return output
    height, width = output.shape[:2]

    if config.landmark:
        for landmarks in result.landmarks:
            for point in landmarks:
                cv2.circle(output, (int(point.x * width), int(point.y * height)), 1, (255, 200, 0), -1, cv2.LINE_AA)

    if config.bbox and result.bbox:
        for bbox in result.bbox:
            cv2.rectangle(
                output,
                (int(bbox.x_min * width), int(bbox.y_min * height)),
                (int(bbox.x_max * width), int(bbox.y_max * height)),
                (255, 200, 0),
                2,
            )

    if config.annotations:
        for index, landmarks in enumerate(result.landmarks):
            label = "Face"
            if result.track_ids and index < len(result.track_ids):
                label = f"Face {result.track_ids[index]}"
            x = int(min(point.x for point in landmarks) * width)
            y = int(min(point.y for point in landmarks) * height) - 8
            cv2.putText(output, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1, cv2.LINE_AA)
    return output
