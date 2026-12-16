"""Tests for Phase 13 — Lightweight Deep Learning Recognition, Quantization Parity & Model Cards."""

from __future__ import annotations

import numpy as np

from gestures.datasets import DatasetManifest, DatasetSample, GestureDataset
from gestures.gesture.classifier import load_classifier_bundle
from gestures.gesture.feature_extractor import Features
from gestures.temporal.buffer import FeatureFrame
from gestures.training.deep import (
    DeepTrainConfig,
    TemporalConv1DSequenceClassifier,
    quantize_mlp_bundle_int8,
    train_landmark_mlp,
)
from gestures.training.trainer import landmarks_to_feature_vector


def test_mlp_training_checkpoints_quantization_parity_and_model_card(tmp_path):
    manifest = DatasetManifest(name="mlp_set", version="1.0.0", consent_recorded=True)
    ds = GestureDataset(manifest)
    for i in range(6):
        sub = f"sub_{i % 3}"
        ds.add_sample(
            DatasetSample(f"a_{i}", "ALPHA", sub, "1", [[(0.5, 0.8, 0.0), (0.5, 0.2, 0.0), (0.55, 0.2, 0.0)]])
        )
        ds.add_sample(
            DatasetSample(f"b_{i}", "BETA", sub, "1", [[(0.5, 0.8, 0.0), (0.9, 0.8, 0.0), (0.92, 0.85, 0.0)]])
        )

    ckpt_dir = tmp_path / "ckpts"
    bundle, metrics, card = train_landmark_mlp(
        ds,
        DeepTrainConfig(hidden_dim=16, epochs=120, learning_rate=0.25, random_seed=7),
        checkpoint_dir=ckpt_dir,
    )
    assert (ckpt_dir / "checkpoint_best.json").exists()
    assert metrics.accuracy >= 0.99
    assert "Model Card" in card.to_markdown()

    quantized = quantize_mlp_bundle_int8(bundle)
    q_path = quantized.export_bundle(tmp_path / "mlp_int8.json")
    loaded_q = load_classifier_bundle(q_path)

    for sample in ds.samples:
        vec = landmarks_to_feature_vector(sample.frames[0])
        assert bundle.predict([vec]) == loaded_q.predict([vec])


def test_temporal_conv1d_variable_length_sequence():
    # 2 channels detecting x increasing vs y increasing
    filters = np.zeros((2, 2, 2), dtype=np.float64)
    filters[0, 0, 0] = -1.0
    filters[1, 0, 0] = 1.0   # ch0 fires on dx > 0
    filters[0, 1, 1] = -1.0
    filters[1, 1, 1] = 1.0   # ch1 fires on dy > 0
    clf = TemporalConv1DSequenceClassifier(
        filters=filters,
        bias=np.zeros(2),
        head_w=np.array([[10.0, -10.0], [-10.0, 10.0]]),
        head_b=np.zeros(2),
        labels=["MOVE_X", "MOVE_Y"],
        feature_dim=2,
        min_frames=2,
    )

    seq_x = [
        FeatureFrame(Features(distances={"a": 0.1 * i, "b": 0.0}), timestamp=0.05 * i)
        for i in range(4)
    ]
    res = clf.classify_sequence(seq_x)
    assert res.label == "MOVE_X"
    assert res.confidence > 0.7
