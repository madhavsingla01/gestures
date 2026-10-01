"""Classifier interfaces for gestures defined by a feature sequence."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

from gestures.gesture.classifier import ClassificationResult
from gestures.temporal.buffer import FeatureFrame


class BaseTemporalClassifier(ABC):
    """Classify an oldest-to-newest sequence of feature snapshots."""

    min_frames: int = 1

    @abstractmethod
    def classify_sequence(self, sequence: Sequence[FeatureFrame]) -> ClassificationResult:
        """Return the best label for a tracked feature sequence."""


class RuleBasedTemporalClassifier(BaseTemporalClassifier):
    """Run named temporal rules in order until one matches."""

    def __init__(
        self,
        ruleset: dict[str, Callable[[Sequence[FeatureFrame]], bool]],
        *,
        min_frames: int = 5,
    ) -> None:
        if min_frames < 1:
            raise ValueError("min_frames must be at least 1.")
        self.ruleset = ruleset
        self.min_frames = min_frames

    def classify_sequence(self, sequence: Sequence[FeatureFrame]) -> ClassificationResult:
        if len(sequence) < self.min_frames:
            return ClassificationResult(label="UNKNOWN", confidence=0.0)
        for label, rule in self.ruleset.items():
            if rule(sequence):
                return ClassificationResult(label=label, confidence=1.0)
        return ClassificationResult(label="UNKNOWN", confidence=0.0)
