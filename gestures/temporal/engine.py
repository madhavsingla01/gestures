"""Coordinates per-track sequence buffers and temporal classifiers."""

from __future__ import annotations

from gestures.core.protocols import TemporalClassifierProtocol
from gestures.gesture.classifier import ClassificationResult
from gestures.gesture.feature_extractor import Features
from gestures.temporal.buffer import FeatureFrame, TemporalBuffer


class TemporalGestureEngine:
    """Maintain independent feature histories for every tracked object."""

    def __init__(
        self,
        classifier: TemporalClassifierProtocol,
        *,
        buffer_size: int = 30,
    ) -> None:
        if buffer_size < 1:
            raise ValueError("buffer_size must be at least 1.")
        self.classifier = classifier
        self.buffer_size = buffer_size
        self.buffers: dict[int, TemporalBuffer] = {}

    def update(
        self,
        track_id: int,
        features: Features,
        *,
        timestamp: float | None = None,
    ) -> ClassificationResult:
        """Append features for one object and classify its current sequence."""
        buffer = self.buffers.setdefault(track_id, TemporalBuffer(self.buffer_size))
        buffer.push(features, timestamp=timestamp)
        sequence = buffer.last()

        if not isinstance(self.classifier, TemporalClassifierProtocol):
            raise TypeError(
                "Temporal classifiers must implement TemporalClassifierProtocol "
                "(min_frames and classify_sequence)."
            )
        if len(sequence) < self.classifier.min_frames:
            return ClassificationResult(label="UNKNOWN", confidence=0.0)

        result = self.classifier.classify_sequence(sequence)
        if not isinstance(result, ClassificationResult):
            raise TypeError("Temporal classifiers must return ClassificationResult.")
        return result

    def sequence(self, track_id: int) -> tuple[FeatureFrame, ...]:
        """Return a tracked object's current sequence, if it has one."""
        buffer = self.buffers.get(track_id)
        return buffer.last() if buffer is not None else ()

    def cleanup(self, current_ids: set[int]) -> None:
        """Discard histories for objects no longer present in the frame."""
        for track_id in list(self.buffers):
            if track_id not in current_ids:
                del self.buffers[track_id]


__all__ = ["TemporalGestureEngine"]
