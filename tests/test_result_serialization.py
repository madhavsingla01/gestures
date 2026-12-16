"""Tests for Phase 05 — Unified Results, Metadata, Immutability, and Versioned Serialization."""

from __future__ import annotations

import dataclasses
import math

import pytest

from gestures.core.enums import HandGesture
from gestures.core.result import VisionResult
from gestures.core.serialization import (
    RESULT_SCHEMA_VERSION,
    CoordinateSpace,
    RecognitionMetadata,
    TrackMetadata,
    classify_confidence,
    results_to_csv,
)
from gestures.core.types import BBox, Landmark


def test_result_metadata_json_and_csv_roundtrip():
    result = VisionResult(
        detected=True,
        landmarks=[[Landmark(0.1, 0.2, -0.05), Landmark(0.3, 0.4, 0.0)]],
        bbox=[BBox(0.1, 0.2, 0.3, 0.4)],
        gesture=[HandGesture.THUMBS_UP],
        handedness=["Right"],
        confidence=[0.92],
        track_ids=[7],
        task="hand",
        source_id="cam_0",
        frame_id=42,
        timestamp=1234.5,
        coordinate_space=CoordinateSpace(space="normalized", units="ratio", width=640, height=480),
        track_metadata=[TrackMetadata(track_id=7, age=12, confidence=0.95, state="observed", source_id="cam_0")],
        recognition=[
            RecognitionMetadata(
                label="THUMBS_UP",
                confidence=0.92,
                start_timestamp=1234.0,
                end_timestamp=1234.5,
                class_id=1,
                classifier_id="static_pack",
                explanation={"thumb_up": True},
            )
        ],
        metadata={"note": "unit-test"},
    )

    payload = result.to_dict()
    assert payload["schema_version"] == RESULT_SCHEMA_VERSION
    assert payload["coordinate_space"]["width"] == 640

    restored = VisionResult.from_json(result.to_json())
    assert restored.detected is True
    assert restored.task == "hand"
    assert restored.frame_id == 42
    assert restored.track_ids == [7]
    assert restored.landmarks is not None and len(restored.landmarks[0]) == 2
    assert restored.track_metadata is not None and restored.track_metadata[0].age == 12
    assert restored.recognition is not None and restored.recognition[0].explanation["thumb_up"] is True

    arr = result.to_numpy_landmarks(0)
    assert arr.shape == (2, 3)

    csv_text = results_to_csv([result])
    assert "THUMBS_UP" in csv_text
    assert "cam_0" in csv_text


def test_schema_compatibility_unknown_fields_and_rejection():
    minor_forward = {
        "schema_version": "1.2.0",
        "detected": False,
        "future_optional_field": "kept-in-metadata",
    }
    restored = VisionResult.from_dict(minor_forward, strict_version=False)
    assert restored.metadata is not None
    assert restored.metadata["_unknown_fields"]["future_optional_field"] == "kept-in-metadata"

    with pytest.raises(ValueError):
        VisionResult.from_dict(minor_forward, strict_version=True)

    with pytest.raises(ValueError):
        VisionResult.from_dict({"schema_version": "2.0.0", "detected": False})


def test_result_snapshot_immutability_and_missing_semantics():
    original = VisionResult(
        detected=True,
        landmarks=[[Landmark(0.5, 0.5, 0.0)]],
        confidence=[0.35],
    )
    snap = original.snapshot()
    # Mutating original does not mutate snapshot
    original.landmarks[0][0].x = 0.99
    assert snap.landmarks is not None
    assert snap.landmarks[0][0].x == pytest.approx(0.5)

    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.detected = False  # type: ignore[misc]

    assert original.has_valid_landmarks(0)
    assert original.confidence_status(0, min_confidence=0.5) == "low"
    assert original.confidence_status(5) == "missing"
    assert classify_confidence(math.nan) == "invalid"
    assert classify_confidence(0.85, min_confidence=0.5) == "valid"
