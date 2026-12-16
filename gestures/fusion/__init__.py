"""Multimodal alignment, early/late fusion, and composite gesture recognition."""

from gestures.fusion.engine import (
    CompositeGestureRule,
    FusionDiagnostics,
    ModalityConfidenceCalibrator,
    ModalityObservation,
    MultimodalFusionEngine,
    MultimodalFusionResult,
    evaluate_spatial_relations,
)

__all__ = [
    "CompositeGestureRule",
    "FusionDiagnostics",
    "ModalityConfidenceCalibrator",
    "ModalityObservation",
    "MultimodalFusionEngine",
    "MultimodalFusionResult",
    "evaluate_spatial_relations",
]
