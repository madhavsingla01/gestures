"""Gesture classification abstractions."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Callable
from dataclasses import dataclass, field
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

class SequenceGestureClassifier(BaseGestureClassifier):
    """
    Classifies dynamic, temporal gestures (e.g., Swipe, Wave) using sequence 
    models like LSTMs, HMMs, or Transformers.
    """
    
    def __init__(self, sequence_model: Any, label_map: dict[int, str], *, min_frames: int = 15):
        self.model = sequence_model
        self.label_map = label_map
        if min_frames < 1:
            raise ValueError("min_frames must be at least 1.")
        self.min_frames = min_frames
        
    def classify(self, features: Features) -> ClassificationResult:
        # A sequence model needs a window. HandModel routes such classifiers to
        # classify_sequence() through TemporalGestureEngine.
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
    for mapping in (features.distances, features.angles, features.ratios, features.velocities):
        values.extend(float(mapping[key]) for key in sorted(mapping))
    for mapping in (features.relative_coords, features.positions):
        for key in sorted(mapping):
            values.extend(float(value) for value in mapping[key])
    return values
