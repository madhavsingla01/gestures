"""Optional custom classifier and sequence deep-learning training utilities."""

from gestures.training.deep import (
    DeepTrainConfig,
    ModelCard,
    TemporalConv1DSequenceClassifier,
    quantize_mlp_bundle_int8,
    train_landmark_mlp,
)
from gestures.training.trainer import (
    EvaluationMetrics,
    TrainedGestureBundle,
    TrainingConfig,
    evaluate_predictions,
    landmarks_to_feature_vector,
    train_classifier,
)

__all__ = [
    "DeepTrainConfig",
    "EvaluationMetrics",
    "ModelCard",
    "TemporalConv1DSequenceClassifier",
    "TrainedGestureBundle",
    "TrainingConfig",
    "evaluate_predictions",
    "landmarks_to_feature_vector",
    "quantize_mlp_bundle_int8",
    "train_classifier",
    "train_landmark_mlp",
]
