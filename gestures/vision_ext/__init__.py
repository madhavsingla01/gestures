"""Optional extended computer vision modules (holistic, gaze proxy, motion, ergonomics, triangulation)."""

from gestures.vision_ext.capabilities import (
    BaseDepthEstimator,
    BaseObjectDetector,
    BaseSegmenter,
    ErgonomicsReport,
    GazeEstimate,
    HolisticSnapshot,
    MODULE_CAPABILITIES,
    ModuleCapability,
    MotionAnalyzer,
    MotionSummary,
    build_holistic_snapshot,
    calculate_ergonomics_metrics,
    estimate_eye_gaze_from_landmarks,
    spatial_reasoning_report,
    triangulate_point_3d,
)

__all__ = [
    "BaseDepthEstimator",
    "BaseObjectDetector",
    "BaseSegmenter",
    "ErgonomicsReport",
    "GazeEstimate",
    "HolisticSnapshot",
    "MODULE_CAPABILITIES",
    "ModuleCapability",
    "MotionAnalyzer",
    "MotionSummary",
    "build_holistic_snapshot",
    "calculate_ergonomics_metrics",
    "estimate_eye_gaze_from_landmarks",
    "spatial_reasoning_report",
    "triangulate_point_3d",
]
