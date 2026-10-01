"""Minimal backend-agnostic OpenCV drawing for pose results."""

from __future__ import annotations

import cv2
import numpy as np


# MediaPipe PoseLandmarker topology.
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (29, 31), (30, 32),
]


def draw_pose_results(image, result, config):
    """Draw normalized pose landmarks and their standard skeleton."""
    output = np.copy(image)
    if not result.detected or not result.landmarks:
        return output
    height, width = output.shape[:2]

    for landmarks in result.landmarks:
        points = [(int(point.x * width), int(point.y * height)) for point in landmarks]
        if config.landmark:
            if config.connections:
                for first, second in POSE_CONNECTIONS:
                    if first < len(points) and second < len(points):
                        cv2.line(output, points[first], points[second], (0, 255, 255), 2, cv2.LINE_AA)
            for point in points:
                cv2.circle(output, point, 2, (0, 140, 255), -1, cv2.LINE_AA)

    if config.bbox and result.bbox:
        for bbox in result.bbox:
            cv2.rectangle(
                output,
                (int(bbox.x_min * width), int(bbox.y_min * height)),
                (int(bbox.x_max * width), int(bbox.y_max * height)),
                (0, 255, 255),
                2,
            )
    return output
