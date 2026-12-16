"""Temporal feature buffers, classifiers, and rules for dynamic gestures."""

from gestures.temporal.buffer import FeatureFrame, TemporalBuffer
from gestures.temporal.classifier import (
    BaseTemporalClassifier,
    RuleBasedTemporalClassifier,
    SequenceGestureClassifier,
)
from gestures.temporal.dtw import DTWTemplate, DTWTemporalClassifier, dtw_distance
from gestures.temporal.engine import TemporalGestureEngine
from gestures.temporal.rules import swipe_left, swipe_right, wave
from gestures.temporal.segmentation import (
    GestureSegment,
    GestureSegmenter,
    RepetitionCounter,
    SegmentState,
    resolve_overlapping_candidates,
)
from gestures.temporal.trajectory import (
    TrajectoryStats,
    extract_trajectory_stats,
    resample_trajectory,
    sequence_positions,
)

__all__ = [
    "BaseTemporalClassifier",
    "DTWTemplate",
    "DTWTemporalClassifier",
    "FeatureFrame",
    "GestureSegment",
    "GestureSegmenter",
    "RepetitionCounter",
    "RuleBasedTemporalClassifier",
    "SegmentState",
    "SequenceGestureClassifier",
    "TemporalBuffer",
    "TemporalGestureEngine",
    "TrajectoryStats",
    "dtw_distance",
    "extract_trajectory_stats",
    "resample_trajectory",
    "resolve_overlapping_candidates",
    "sequence_positions",
    "swipe_left",
    "swipe_right",
    "wave",
]
