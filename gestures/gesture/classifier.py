"""Gesture classification abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
from typing import Any, Callable
from dataclasses import dataclass, field

import numpy as np

from gestures.core.math_utils import softmax
from gestures.gesture.feature_extractor import Features

@dataclass
class ClassificationResult:
    """The standardized output of any gesture classifier."""
    label: str
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)

class BaseGestureClassifier(ABC):
    """
    Abstract base class for all gesture classifiers.
    Converts raw landmarks or extracted features into a gesture label and confidence.
    """
    
    @abstractmethod
    def classify(self, features: Features) -> ClassificationResult:
        """Evaluates features and returns the best matching gesture label."""
        pass


class BaseTemporalClassifier(ABC):
    """Classify an oldest-to-newest sequence of feature snapshots."""

    min_frames: int = 1

    @abstractmethod
    def classify_sequence(self, sequence: Sequence[Any]) -> ClassificationResult:
        """Return the best label for a tracked feature sequence."""

class RuleBasedClassifier(BaseGestureClassifier):
    """
    Classifies gestures based on hardcoded thresholds and heuristic logic.
    Ideal for simple static poses (e.g., 'Thumbs Up' if thumb_y < other_fingers_y).
    """
    
    def __init__(self, ruleset: dict[str, Callable[[Features], bool]]):
        """
        Args:
            ruleset: A dictionary mapping gesture labels to boolean-returning functions.
        """
        self.ruleset = ruleset
        
    def classify(self, features: Features) -> ClassificationResult:
        for label, rule_fn in self.ruleset.items():
            if rule_fn(features):
                return ClassificationResult(label=label, confidence=1.0)
        return ClassificationResult(label="UNKNOWN", confidence=0.0)

class MLGestureClassifier(BaseGestureClassifier):
    """
    Classifies static gestures using a trained Machine Learning model 
    (e.g., SVM, Random Forest, Neural Network).
    Operates on a single frame's spatial features.
    """
    
    def __init__(self, model: Any, label_map: dict[int, str]):
        self.model = model
        self.label_map = label_map
        
    def classify(self, features: Features) -> ClassificationResult:
        vector = flatten_features(features)
        prediction = self.model.predict([vector])
        predicted_value = prediction[0] if hasattr(prediction, "__getitem__") else prediction
        label = self.label_map.get(predicted_value, str(predicted_value))

        confidence = 1.0
        predict_proba = getattr(self.model, "predict_proba", None)
        if callable(predict_proba):
            probabilities = predict_proba([vector])
            row = probabilities[0] if hasattr(probabilities, "__getitem__") else probabilities
            confidence = float(max(row))
        return ClassificationResult(label=label, confidence=confidence)

class SequenceGestureClassifier(BaseTemporalClassifier, BaseGestureClassifier):
    """
    Classifies dynamic, temporal gestures (e.g., Swipe, Wave) using sequence 
    models like LSTMs, HMMs, or Transformers.
    """

    min_frames: int = 15

    def __init__(self, sequence_model: Any, label_map: dict[int, str], *, min_frames: int = 15):
        self.model = sequence_model
        self.label_map = label_map
        if min_frames < 1:
            raise ValueError("min_frames must be at least 1.")
        self.min_frames = min_frames
        
    def classify(self, features: Features) -> ClassificationResult:
        # A sequence model needs a window; TemporalGestureEngine routes such
        # classifiers to classify_sequence().
        return ClassificationResult(label="UNKNOWN", confidence=0.0)

    def classify_sequence(self, sequence: Sequence[Any]) -> ClassificationResult:
        """Classify feature frames using a user-supplied sequence model.

        The sequence model receives one flattened feature vector per frame and
        may return either a label/index or ``(label/index, confidence)``.
        """
        if len(sequence) < self.min_frames:
            return ClassificationResult(label="UNKNOWN", confidence=0.0)
        vectors = [flatten_features(frame.features) for frame in sequence]
        prediction = self.model.predict(vectors)
        confidence = 1.0
        if isinstance(prediction, tuple) and len(prediction) == 2:
            prediction, confidence = prediction
        if hasattr(prediction, "__getitem__") and not isinstance(prediction, str):
            prediction = prediction[0]
        label = self.label_map.get(prediction, str(prediction))
        return ClassificationResult(label=label, confidence=float(confidence))


def flatten_features(features: Features) -> list[float]:
    """Create a deterministic numeric vector suitable for conventional ML APIs."""
    values: list[float] = []
    for scalar_map in (features.distances, features.angles, features.ratios, features.velocities):
        values.extend(float(scalar_map[key]) for key in sorted(scalar_map))
    for tuple_map in (features.relative_coords, features.positions):
        for key in sorted(tuple_map):
            values.extend(float(value) for value in tuple_map[key])
    return values


class ExportedClassifierBundle:
    """Inference-only loader & predictor for bundles exported by custom training tools.

    Operates independently of ``gestures.training`` so production inference does
    not import training dependencies.
    """

    def __init__(self, bundle_data: dict[str, Any], *, expected_schema: str | None = None) -> None:
        self.algorithm = str(bundle_data["algorithm"])
        self.labels = list(bundle_data["labels"])
        self.feature_dim = int(bundle_data["feature_dim"])
        self.feature_schema = str(bundle_data.get("feature_schema", "landmarks_v1"))
        self.normalize_features = bool(bundle_data.get("normalize_features", True))
        self.weights = dict(bundle_data["weights"])
        self.report = dict(bundle_data.get("report") or {})
        self.artifact_sha256 = bundle_data.get("artifact_sha256")

        if expected_schema is not None and self.feature_schema != expected_schema:
            raise ValueError(
                f"Feature schema mismatch: bundle uses {self.feature_schema!r}, expected {expected_schema!r}."
            )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        expected_schema: str | None = None,
        verify_checksum: bool = True,
    ) -> ExportedClassifierBundle:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if verify_checksum and "artifact_sha256" in data:
            expected_hash = str(data["artifact_sha256"])
            without_hash = {k: v for k, v in data.items() if k != "artifact_sha256"}
            actual_hash = hashlib.sha256(
                json.dumps(without_hash, sort_keys=True).encode("utf-8")
            ).hexdigest()
            if actual_hash != expected_hash:
                raise ValueError("Classifier bundle checksum verification failed.")
        return cls(data, expected_schema=expected_schema)

    def predict_proba(self, vectors: Sequence[Sequence[float]]) -> list[list[float]]:
        x = np.asarray(vectors, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != self.feature_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected {self.feature_dim}, got {x.shape[1]}."
            )
        if self.algorithm == "centroid":
            centers = np.asarray(self.weights["centers"], dtype=np.float64)
            dists = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=2)
            logits = -dists * 5.0
            return softmax(logits, axis=1).tolist()
        if self.algorithm == "knn":
            train_x = np.asarray(self.weights["train_x"], dtype=np.float64)
            train_y = np.asarray(self.weights["train_y"], dtype=np.int64)
            k = min(int(self.weights["k_neighbors"]), len(train_x))
            n_cls = len(self.labels)
            probs: list[list[float]] = []
            for row in x:
                dists = np.linalg.norm(train_x - row, axis=1)
                nn_idx = np.argsort(dists)[:k]
                votes = np.zeros(n_cls, dtype=np.float64)
                for idx in nn_idx:
                    votes[train_y[idx]] += 1.0 / (float(dists[idx]) + 1e-6)
                votes /= votes.sum()
                probs.append(votes.tolist())
            return probs
        if self.algorithm == "mlp":
            w1 = np.asarray(self.weights["w1"], dtype=np.float64)
            b1 = np.asarray(self.weights["b1"], dtype=np.float64)
            w2 = np.asarray(self.weights["w2"], dtype=np.float64)
            b2 = np.asarray(self.weights["b2"], dtype=np.float64)
            hidden = np.maximum(0.0, x @ w1 + b1)
            logits = hidden @ w2 + b2
            return softmax(logits, axis=1).tolist()
        if self.algorithm == "mlp_int8":
            scale_w1 = float(self.weights["w1_scale"])
            scale_w2 = float(self.weights["w2_scale"])
            w1 = np.asarray(self.weights["w1_q"], dtype=np.float64) * scale_w1
            b1 = np.asarray(self.weights["b1"], dtype=np.float64)
            w2 = np.asarray(self.weights["w2_q"], dtype=np.float64) * scale_w2
            b2 = np.asarray(self.weights["b2"], dtype=np.float64)
            hidden = np.maximum(0.0, x @ w1 + b1)
            logits = hidden @ w2 + b2
            return softmax(logits, axis=1).tolist()
        w = np.asarray(self.weights["coef"], dtype=np.float64)
        b = np.asarray(self.weights["intercept"], dtype=np.float64)
        logits = x @ w.T + b
        return softmax(logits, axis=1).tolist()

    def predict(self, vectors: Sequence[Sequence[float]]) -> list[str]:
        return [self.labels[int(np.argmax(row))] for row in self.predict_proba(vectors)]


def load_classifier_bundle(
    path: str | Path,
    *,
    expected_schema: str | None = None,
    verify_checksum: bool = True,
) -> ExportedClassifierBundle:
    """Load an exported custom classifier bundle for inference without training extras."""
    return ExportedClassifierBundle.from_file(
        path,
        expected_schema=expected_schema,
        verify_checksum=verify_checksum,
    )


__all__ = [
    "ClassificationResult",
    "BaseGestureClassifier",
    "BaseTemporalClassifier",
    "ExportedClassifierBundle",
    "RuleBasedClassifier",
    "MLGestureClassifier",
    "SequenceGestureClassifier",
    "flatten_features",
    "load_classifier_bundle",
]
