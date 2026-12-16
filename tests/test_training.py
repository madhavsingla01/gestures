"""Tests for Phase 12 — Custom Gesture Training, Evaluation, Export & Inference Isolation."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from gestures.datasets import DatasetManifest, DatasetSample, GestureDataset
from gestures.gesture.classifier import load_classifier_bundle
from gestures.training import TrainingConfig, landmarks_to_feature_vector, train_classifier


def _build_two_class_dataset() -> GestureDataset:
    manifest = DatasetManifest(name="binary_pose", version="1.0.0", consent_recorded=True)
    ds = GestureDataset(manifest)
    # Two clean separable 3-landmark shapes across 4 subjects
    for idx in range(4):
        sub = f"sub_{idx}"
        ds.add_sample(
            DatasetSample(
                f"up_{idx}",
                "UP",
                sub,
                "s1",
                [[(0.5, 0.8, 0.0), (0.5, 0.3, 0.0), (0.52, 0.28, 0.0)]],
            )
        )
        ds.add_sample(
            DatasetSample(
                f"side_{idx}",
                "SIDE",
                sub,
                "s1",
                [[(0.5, 0.8, 0.0), (0.9, 0.8, 0.0), (0.95, 0.78, 0.0)]],
            )
        )
    return ds


@pytest.mark.parametrize("algorithm", ["centroid", "knn", "linear"])
def test_train_evaluate_export_and_inference_parity(tmp_path, algorithm):
    ds = _build_two_class_dataset()
    cfg = TrainingConfig(algorithm=algorithm, epochs=80, learning_rate=0.5, random_seed=42)
    bundle, metrics = train_classifier(ds, cfg)

    assert metrics.accuracy >= 0.99
    assert metrics.macro_f1 >= 0.99
    assert "UP" in metrics.per_class and "SIDE" in metrics.per_class
    assert bundle.report["split_strategy"] == "subject_independent"

    export_path = bundle.export_bundle(tmp_path / f"model_{algorithm}.json")
    loaded = load_classifier_bundle(export_path, expected_schema="landmarks_v1")

    sample_vec = landmarks_to_feature_vector(ds.samples[0].frames[0], normalize=True)
    assert loaded.predict([sample_vec]) == bundle.predict([sample_vec]) == ["UP"]

    # Schema mismatch rejection
    with pytest.raises(ValueError):
        load_classifier_bundle(export_path, expected_schema="other_schema")

    # Feature dimension mismatch rejection
    with pytest.raises(ValueError):
        loaded.predict([[0.1, 0.2]])

    # Tampered checksum rejection
    raw = json.loads(export_path.read_text(encoding="utf-8"))
    raw["labels"][0] = "TAMPERED"
    tampered = tmp_path / f"tampered_{algorithm}.json"
    tampered.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_classifier_bundle(tampered)


def test_exported_bundle_loads_without_importing_gestures_training(tmp_path):
    ds = _build_two_class_dataset()
    bundle, _ = train_classifier(ds, TrainingConfig(algorithm="centroid"))
    export_path = bundle.export_bundle(tmp_path / "standalone.json")

    code = (
        "import sys; "
        "from gestures.gesture.classifier import load_classifier_bundle; "
        f"b = load_classifier_bundle(r'{export_path}'); "
        "assert 'gestures.training' not in sys.modules; "
        "assert b.predict([[0.0]*9])[0] in {'UP', 'SIDE'}"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
