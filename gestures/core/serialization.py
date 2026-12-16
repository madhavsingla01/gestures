"""Unified result metadata, schema versioning, JSON/CSV serialization, and immutable snapshots."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import csv
from dataclasses import dataclass, field
import io
import json
import math
from types import MappingProxyType
from typing import Any

import numpy as np

from gestures.core.geometry import is_finite_number
from gestures.core.types import BBox, Landmark

RESULT_SCHEMA_VERSION = "1.0.0"


def _major_version(version: str) -> int:
    try:
        return int(str(version).split(".", 1)[0])
    except (ValueError, IndexError):
        raise ValueError(f"Invalid result schema version: {version!r}") from None


@dataclass(frozen=True, slots=True)
class CoordinateSpace:
    """Coordinate system contract attached to detection and landmark results."""

    space: str = "normalized"  # "normalized" | "pixel" | "world"
    units: str = "ratio"       # "ratio" | "px" | "meters"
    origin: str = "top-left"   # "top-left" | "camera" | "wrist"
    width: int | None = None
    height: int | None = None

    def __post_init__(self) -> None:
        if self.space not in {"normalized", "pixel", "world"}:
            raise ValueError(f"Unsupported coordinate space {self.space!r}.")
        if self.width is not None and (isinstance(self.width, bool) or self.width <= 0):
            raise ValueError("width must be a positive integer when provided.")
        if self.height is not None and (isinstance(self.height, bool) or self.height <= 0):
            raise ValueError("height must be a positive integer when provided.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "space": self.space,
            "units": self.units,
            "origin": self.origin,
            "width": self.width,
            "height": self.height,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CoordinateSpace:
        return cls(
            space=str(data.get("space", "normalized")),
            units=str(data.get("units", "ratio")),
            origin=str(data.get("origin", "top-left")),
            width=data.get("width"),
            height=data.get("height"),
        )


@dataclass(frozen=True, slots=True)
class TrackMetadata:
    """Association and lifecycle metadata for one tracked detection."""

    track_id: int
    age: int = 1
    confidence: float = 1.0
    state: str = "observed"  # "observed" | "predicted" | "lost"
    source_id: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.track_id, bool) or not isinstance(self.track_id, int):
            raise ValueError("track_id must be an integer.")
        if isinstance(self.age, bool) or self.age < 0:
            raise ValueError("age must be a non-negative integer.")
        if not is_finite_number(self.confidence):
            raise ValueError("confidence must be finite.")
        if self.state not in {"observed", "predicted", "lost"}:
            raise ValueError(f"Invalid track state {self.state!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "age": self.age,
            "confidence": float(self.confidence),
            "state": self.state,
            "source_id": self.source_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrackMetadata:
        return cls(
            track_id=int(data["track_id"]),
            age=int(data.get("age", 1)),
            confidence=float(data.get("confidence", 1.0)),
            state=str(data.get("state", "observed")),
            source_id=data.get("source_id"),
        )


@dataclass(frozen=True, slots=True)
class RecognitionMetadata:
    """Detailed gesture recognition output and timing span."""

    label: str
    confidence: float = 1.0
    start_timestamp: float | None = None
    end_timestamp: float | None = None
    class_id: int | None = None
    classifier_id: str | None = None
    explanation: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not is_finite_number(self.confidence):
            raise ValueError("confidence must be finite.")
        if self.start_timestamp is not None and not is_finite_number(self.start_timestamp):
            raise ValueError("start_timestamp must be finite.")
        if self.end_timestamp is not None and not is_finite_number(self.end_timestamp):
            raise ValueError("end_timestamp must be finite.")
        object.__setattr__(self, "explanation", MappingProxyType(dict(self.explanation)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": float(self.confidence),
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "class_id": self.class_id,
            "classifier_id": self.classifier_id,
            "explanation": dict(self.explanation),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RecognitionMetadata:
        return cls(
            label=str(data.get("label", "UNKNOWN")),
            confidence=float(data.get("confidence", 0.0)),
            start_timestamp=data.get("start_timestamp"),
            end_timestamp=data.get("end_timestamp"),
            class_id=data.get("class_id"),
            classifier_id=data.get("classifier_id"),
            explanation=dict(data.get("explanation") or {}),
        )


@dataclass(frozen=True, slots=True)
class FrozenVisionResult:
    """Read-only deep snapshot of a :class:`VisionResult` safe for concurrent sharing."""

    detected: bool
    landmarks: tuple[tuple[Landmark, ...], ...] | None = None
    bbox: tuple[BBox, ...] | None = None
    gesture: tuple[Any, ...] | None = None
    handedness: tuple[str, ...] | None = None
    confidence: tuple[float, ...] | None = None
    features: tuple[Any, ...] | None = None
    blendshapes: tuple[Mapping[str, float], ...] | None = None
    track_ids: tuple[int, ...] | None = None
    task: str | None = None
    schema_version: str = RESULT_SCHEMA_VERSION
    coordinate_space: CoordinateSpace | None = None
    track_metadata: tuple[TrackMetadata, ...] | None = None
    recognition: tuple[RecognitionMetadata, ...] | None = None
    source_id: str | None = None
    frame_id: int | None = None
    timestamp: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


def classify_confidence(
    value: float | None,
    *,
    min_confidence: float = 0.5,
) -> str:
    """Distinguish ``"missing"``, ``"invalid"``, ``"low"``, and ``"valid"`` confidence scores."""
    if value is None:
        return "missing"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "invalid"
    f = float(value)
    if not math.isfinite(f) or f < 0.0 or f > 1.0:
        return "invalid"
    if f < min_confidence:
        return "low"
    return "valid"


def _serialize_gesture_item(item: Any) -> Any:
    if hasattr(item, "value") and hasattr(item, "name"):
        return str(item.name)
    if hasattr(item, "to_dict") and callable(item.to_dict):
        return item.to_dict()
    if isinstance(item, (str, int, float, bool)) or item is None:
        return item
    return str(item)


def serialize_result_payload(result: Any, *, include_image: bool = False) -> dict[str, Any]:
    """Convert a ``VisionResult``-like object into a versioned JSON-ready dict."""
    landmarks_data: list[list[dict[str, float]]] | None = None
    if result.landmarks is not None:
        landmarks_data = [
            [{"x": float(lm.x), "y": float(lm.y), "z": float(lm.z)} for lm in group]
            for group in result.landmarks
        ]

    bbox_data: list[dict[str, float]] | None = None
    if result.bbox is not None:
        bbox_data = [
            {
                "x_min": float(box.x_min),
                "y_min": float(box.y_min),
                "x_max": float(box.x_max),
                "y_max": float(box.y_max),
            }
            for box in result.bbox
        ]

    gesture_data = (
        [_serialize_gesture_item(g) for g in result.gesture]
        if result.gesture is not None
        else None
    )

    payload: dict[str, Any] = {
        "schema_version": getattr(result, "schema_version", RESULT_SCHEMA_VERSION),
        "detected": bool(result.detected),
        "task": getattr(result, "task", None),
        "source_id": getattr(result, "source_id", None),
        "frame_id": getattr(result, "frame_id", None),
        "timestamp": getattr(result, "timestamp", None),
        "coordinate_space": (
            result.coordinate_space.to_dict()
            if getattr(result, "coordinate_space", None) is not None
            else None
        ),
        "landmarks": landmarks_data,
        "bbox": bbox_data,
        "gesture": gesture_data,
        "handedness": list(result.handedness) if result.handedness is not None else None,
        "confidence": [float(c) for c in result.confidence] if result.confidence is not None else None,
        "blendshapes": [dict(b) for b in result.blendshapes] if result.blendshapes is not None else None,
        "track_ids": [int(t) for t in result.track_ids] if result.track_ids is not None else None,
        "track_metadata": (
            [tm.to_dict() for tm in result.track_metadata]
            if getattr(result, "track_metadata", None) is not None
            else None
        ),
        "recognition": (
            [rm.to_dict() for rm in result.recognition]
            if getattr(result, "recognition", None) is not None
            else None
        ),
        "metadata": dict(getattr(result, "metadata", None) or {}),
    }
    if include_image and getattr(result, "image", None) is not None:
        payload["image_shape"] = tuple(int(dim) for dim in np.asarray(result.image).shape)
    return payload


def deserialize_result_payload(
    data: Mapping[str, Any],
    *,
    strict_version: bool = False,
) -> dict[str, Any]:
    """Validate and decode a serialized result mapping into constructor kwargs."""
    version = str(data.get("schema_version", RESULT_SCHEMA_VERSION))
    if _major_version(version) != _major_version(RESULT_SCHEMA_VERSION):
        raise ValueError(
            f"Incompatible schema major version {version!r} (expected {RESULT_SCHEMA_VERSION!r})."
        )
    if strict_version and version != RESULT_SCHEMA_VERSION:
        raise ValueError(
            f"Exact schema version mismatch: got {version!r}, expected {RESULT_SCHEMA_VERSION!r}."
        )

    known_keys = {
        "schema_version",
        "detected",
        "task",
        "source_id",
        "frame_id",
        "timestamp",
        "coordinate_space",
        "landmarks",
        "bbox",
        "gesture",
        "handedness",
        "confidence",
        "features",
        "blendshapes",
        "track_ids",
        "track_metadata",
        "recognition",
        "metadata",
        "image_shape",
    }
    extra_unknown = {k: v for k, v in data.items() if k not in known_keys}
    merged_meta = dict(data.get("metadata") or {})
    if extra_unknown:
        merged_meta.setdefault("_unknown_fields", extra_unknown)

    raw_landmarks = data.get("landmarks")
    landmarks = (
        [
            [Landmark(float(p["x"]), float(p["y"]), float(p.get("z", 0.0))) for p in group]
            for group in raw_landmarks
        ]
        if raw_landmarks is not None
        else None
    )

    raw_bbox = data.get("bbox")
    bbox = (
        [
            BBox(
                x_min=float(b["x_min"]),
                y_min=float(b["y_min"]),
                x_max=float(b["x_max"]),
                y_max=float(b["y_max"]),
            )
            for b in raw_bbox
        ]
        if raw_bbox is not None
        else None
    )

    raw_cs = data.get("coordinate_space")
    coord_space = CoordinateSpace.from_dict(raw_cs) if raw_cs is not None else None

    raw_tm = data.get("track_metadata")
    track_meta = [TrackMetadata.from_dict(t) for t in raw_tm] if raw_tm is not None else None

    raw_rec = data.get("recognition")
    recognition = [RecognitionMetadata.from_dict(r) for r in raw_rec] if raw_rec is not None else None

    return {
        "detected": bool(data.get("detected", False)),
        "landmarks": landmarks,
        "bbox": bbox,
        "gesture": list(data["gesture"]) if data.get("gesture") is not None else None,
        "handedness": [str(h) for h in data["handedness"]] if data.get("handedness") is not None else None,
        "confidence": [float(c) for c in data["confidence"]] if data.get("confidence") is not None else None,
        "blendshapes": [dict(b) for b in data["blendshapes"]] if data.get("blendshapes") is not None else None,
        "track_ids": [int(t) for t in data["track_ids"]] if data.get("track_ids") is not None else None,
        "task": data.get("task"),
        "schema_version": version,
        "coordinate_space": coord_space,
        "track_metadata": track_meta,
        "recognition": recognition,
        "source_id": data.get("source_id"),
        "frame_id": data.get("frame_id"),
        "timestamp": data.get("timestamp"),
        "metadata": merged_meta or None,
    }


def landmarks_to_numpy(landmarks: Sequence[Landmark]) -> np.ndarray:
    """Convert one sequence of :class:`Landmark` objects into an ``(N, 3)`` float32 array."""
    if not landmarks:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)


def results_to_csv(results: Iterable[Any]) -> str:
    """Export summary rows for a sequence of :class:`VisionResult` objects as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "schema_version",
            "frame_id",
            "timestamp",
            "source_id",
            "task",
            "detected",
            "object_count",
            "track_ids",
            "gestures",
            "confidence",
        ]
    )
    for res in results:
        obj_count = len(res.landmarks) if res.landmarks else (len(res.bbox) if res.bbox else 0)
        gestures_str = ";".join(_serialize_gesture_item(g) for g in (res.gesture or ()))
        tracks_str = ";".join(str(t) for t in (res.track_ids or ()))
        conf_str = ";".join(f"{float(c):.4f}" for c in (res.confidence or ()))
        writer.writerow(
            [
                getattr(res, "schema_version", RESULT_SCHEMA_VERSION),
                getattr(res, "frame_id", None) if getattr(res, "frame_id", None) is not None else "",
                getattr(res, "timestamp", None) if getattr(res, "timestamp", None) is not None else "",
                getattr(res, "source_id", None) or "",
                getattr(res, "task", None) or "",
                bool(res.detected),
                obj_count,
                tracks_str,
                gestures_str,
                conf_str,
            ]
        )
    return buf.getvalue()


def result_to_json(result: Any, *, indent: int | None = None, include_image: bool = False) -> str:
    """Serialize a :class:`VisionResult` to JSON with schema version."""
    return json.dumps(serialize_result_payload(result, include_image=include_image), indent=indent)


def build_frozen_snapshot(result: Any) -> FrozenVisionResult:
    """Create a deep, read-only :class:`FrozenVisionResult` snapshot from ``result``."""
    landmarks = (
        tuple(
            tuple(Landmark(float(lm.x), float(lm.y), float(lm.z)) for lm in group)
            for group in result.landmarks
        )
        if result.landmarks is not None
        else None
    )
    bbox = (
        tuple(BBox(float(b.x_min), float(b.y_min), float(b.x_max), float(b.y_max)) for b in result.bbox)
        if result.bbox is not None
        else None
    )
    blendshapes = (
        tuple(MappingProxyType(dict(b)) for b in result.blendshapes)
        if result.blendshapes is not None
        else None
    )
    return FrozenVisionResult(
        detected=bool(result.detected),
        landmarks=landmarks,
        bbox=bbox,
        gesture=tuple(result.gesture) if result.gesture is not None else None,
        handedness=tuple(result.handedness) if result.handedness is not None else None,
        confidence=tuple(float(c) for c in result.confidence) if result.confidence is not None else None,
        features=tuple(result.features) if result.features is not None else None,
        blendshapes=blendshapes,
        track_ids=tuple(int(t) for t in result.track_ids) if result.track_ids is not None else None,
        task=getattr(result, "task", None),
        schema_version=getattr(result, "schema_version", RESULT_SCHEMA_VERSION),
        coordinate_space=getattr(result, "coordinate_space", None),
        track_metadata=tuple(result.track_metadata) if getattr(result, "track_metadata", None) is not None else None,
        recognition=tuple(result.recognition) if getattr(result, "recognition", None) is not None else None,
        source_id=getattr(result, "source_id", None),
        frame_id=getattr(result, "frame_id", None),
        timestamp=getattr(result, "timestamp", None),
        metadata=MappingProxyType(dict(getattr(result, "metadata", None) or {})),
    )


__all__ = [
    "CoordinateSpace",
    "FrozenVisionResult",
    "RESULT_SCHEMA_VERSION",
    "RecognitionMetadata",
    "TrackMetadata",
    "build_frozen_snapshot",
    "classify_confidence",
    "deserialize_result_payload",
    "landmarks_to_numpy",
    "result_to_json",
    "results_to_csv",
    "serialize_result_payload",
]
