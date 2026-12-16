"""Comprehensive recognition, tracking, temporal, and robustness evaluation utilities."""

from gestures.evaluation.suite import (
    RecognitionEvalReport,
    TemporalBoundaryReport,
    apply_synthetic_perturbation,
    evaluate_recognition_report,
    evaluate_temporal_boundaries,
    evaluate_tracking_continuity_report,
)

__all__ = [
    "RecognitionEvalReport",
    "TemporalBoundaryReport",
    "apply_synthetic_perturbation",
    "evaluate_recognition_report",
    "evaluate_temporal_boundaries",
    "evaluate_tracking_continuity_report",
]
