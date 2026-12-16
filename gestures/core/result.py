"""Result container for vision model output."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from typing import Any

import numpy as np

from gestures.core.geometry import is_finite_landmark
from gestures.core.serialization import (
    RESULT_SCHEMA_VERSION,
    CoordinateSpace,
    FrozenVisionResult,
    RecognitionMetadata,
    TrackMetadata,
    build_frozen_snapshot,
    classify_confidence,
    deserialize_result_payload,
    landmarks_to_numpy,
    result_to_json,
    serialize_result_payload,
)


@dataclass
class VisionResult:
    """Self-contained result from a vision model.

    All data is normalized and backend-agnostic — no raw framework
    objects are stored. Downstream code (drawing, gesture classification)
    operates purely on these fields.
    """

    detected: bool = False
    landmarks: list | None = field(default=None)
    bbox: list | None = field(default=None)
    gesture: list | None = field(default=None)
    handedness: list[str] | None = field(default=None)
    confidence: list[float] | None = field(default=None)
    features: list | None = field(default=None)
    blendshapes: list[dict[str, float]] | None = field(default=None)
    track_ids: list[int] | None = field(default=None)
    image: Any | None = field(default=None, repr=False)
    task: str | None = None
    schema_version: str = RESULT_SCHEMA_VERSION
    coordinate_space: CoordinateSpace | None = None
    track_metadata: list[TrackMetadata] | None = field(default=None)
    recognition: list[RecognitionMetadata] | None = field(default=None)
    source_id: str | None = None
    frame_id: int | None = None
    timestamp: float | None = None
    metadata: dict[str, Any] | None = field(default=None)

    def to_dict(self, *, include_image: bool = False) -> dict[str, Any]:
        """Serialize this result to a schema-versioned dictionary."""
        return serialize_result_payload(self, include_image=include_image)

    def to_json(self, *, indent: int | None = None, include_image: bool = False) -> str:
        """Serialize this result to a schema-versioned JSON string."""
        return result_to_json(self, indent=indent, include_image=include_image)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        strict_version: bool = False,
    ) -> VisionResult:
        """Reconstruct a :class:`VisionResult` from a versioned dictionary."""
        return cls(**deserialize_result_payload(data, strict_version=strict_version))

    @classmethod
    def from_json(cls, raw: str, *, strict_version: bool = False) -> VisionResult:
        """Reconstruct a :class:`VisionResult` from a serialized JSON string."""
        return cls.from_dict(json.loads(raw), strict_version=strict_version)

    def to_numpy_landmarks(self, index: int = 0) -> np.ndarray:
        """Convert object ``index`` landmarks into an ``(N, 3)`` NumPy array."""
        if not self.landmarks or not (0 <= index < len(self.landmarks)):
            return np.zeros((0, 3), dtype=np.float32)
        return landmarks_to_numpy(self.landmarks[index])

    def snapshot(self) -> FrozenVisionResult:
        """Return an immutable deep snapshot safe against downstream mutation."""
        return build_frozen_snapshot(self)

    def has_valid_landmarks(self, index: int = 0) -> bool:
        """Return ``True`` when object ``index`` has non-empty finite landmarks."""
        if not self.landmarks or not (0 <= index < len(self.landmarks)):
            return False
        group = self.landmarks[index]
        return bool(group) and all(is_finite_landmark(lm) for lm in group)

    def confidence_status(
        self,
        index: int = 0,
        *,
        min_confidence: float = 0.5,
    ) -> str:
        """Classify object ``index`` confidence as missing, invalid, low, or valid."""
        if not self.confidence or not (0 <= index < len(self.confidence)):
            return "missing"
        return classify_confidence(self.confidence[index], min_confidence=min_confidence)


__all__ = ["VisionResult"]
