"""Lightweight NumPy MLP & temporal-conv recognition models, quantization, and model cards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from gestures.core.math_utils import softmax
from gestures.datasets.dataset import DatasetSample, GestureDataset, subject_independent_split
from gestures.gesture.classifier import BaseTemporalClassifier, ClassificationResult, flatten_features
from gestures.training.trainer import (
    EvaluationMetrics,
    TrainedGestureBundle,
    evaluate_predictions,
    landmarks_to_feature_vector,
)


@dataclass(frozen=True, slots=True)
class ModelCard:
    """Documentation & provenance card accompanying a trained neural model."""

    model_name: str
    architecture: str
    intended_use: str
    dataset_name: str
    dataset_version: str
    input_layout: str
    output_labels: tuple[str, ...]
    evaluation_metrics: Mapping[str, Any] = field(default_factory=dict)
    limitations: str = "Trained for evaluated gesture classes and normalized landmark layouts only."

    def to_markdown(self) -> str:
        return (
            f"# Model Card — {self.model_name}\n\n"
            f"- **Architecture:** {self.architecture}\n"
            f"- **Intended use:** {self.intended_use}\n"
            f"- **Dataset:** {self.dataset_name} ({self.dataset_version})\n"
            f"- **Input layout:** `{self.input_layout}`\n"
            f"- **Labels:** {', '.join(self.output_labels)}\n"
            f"- **Limitations:** {self.limitations}\n"
        )


@dataclass(frozen=True, slots=True)
class DeepTrainConfig:
    """Hyperparameters for static MLP or temporal sequence deep classifiers."""

    hidden_dim: int = 24
    learning_rate: float = 0.08
    lr_decay: float = 0.99
    epochs: int = 150
    early_stopping_patience: int = 20
    l2_reg: float = 1e-4
    random_seed: int = 42
    max_seq_len: int = 16

    def __post_init__(self) -> None:
        if isinstance(self.hidden_dim, bool) or self.hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer.")
        if isinstance(self.epochs, bool) or self.epochs < 1:
            raise ValueError("epochs must be a positive integer.")
        if isinstance(self.early_stopping_patience, bool) or self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be a positive integer.")
        if isinstance(self.max_seq_len, bool) or self.max_seq_len < 1:
            raise ValueError("max_seq_len must be a positive integer.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive.")
        if not math.isfinite(self.lr_decay) or not (0.0 < self.lr_decay <= 1.0):
            raise ValueError("lr_decay must be finite and within (0.0, 1.0].")
        if not math.isfinite(self.l2_reg) or self.l2_reg < 0.0:
            raise ValueError("l2_reg must be finite and non-negative.")


def _quantize_symmetric_int8(arr: np.ndarray) -> tuple[list[list[int]], float]:
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    scale = (max_abs / 127.0) if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q.tolist(), scale


def quantize_mlp_bundle_int8(bundle: TrainedGestureBundle) -> TrainedGestureBundle:
    """Quantize trained float64/float32 MLP weight matrices to symmetric int8 representation."""
    if bundle.algorithm != "mlp":
        raise ValueError("quantize_mlp_bundle_int8 requires an 'mlp' TrainedGestureBundle.")
    w1_q, w1_scale = _quantize_symmetric_int8(np.asarray(bundle.weights["w1"], dtype=np.float64))
    w2_q, w2_scale = _quantize_symmetric_int8(np.asarray(bundle.weights["w2"], dtype=np.float64))
    q_weights = {
        "w1_q": w1_q,
        "w1_scale": w1_scale,
        "b1": bundle.weights["b1"],
        "w2_q": w2_q,
        "w2_scale": w2_scale,
        "b2": bundle.weights["b2"],
    }
    return TrainedGestureBundle(
        algorithm="mlp_int8",
        labels=bundle.labels,
        feature_dim=bundle.feature_dim,
        feature_schema=bundle.feature_schema,
        normalize_features=bundle.normalize_features,
        weights=q_weights,
        report={**bundle.report, "quantization": "symmetric_int8"},
    )


def train_landmark_mlp(
    dataset: GestureDataset,
    config: DeepTrainConfig | None = None,
    *,
    checkpoint_dir: str | Path | None = None,
) -> tuple[TrainedGestureBundle, EvaluationMetrics, ModelCard]:
    """Train a compact 2-layer ReLU MLP with LR decay, early stopping & checkpointing."""
    cfg = config or DeepTrainConfig()
    train_s, val_s, test_s = subject_independent_split(dataset.samples, seed=cfg.random_seed)
    val_s = val_s or train_s
    test_s = test_s or val_s

    labels = sorted({s.label for s in train_s})
    lbl_idx = {l: i for i, l in enumerate(labels)}
    unseen_val = sorted({s.label for s in val_s if s.label not in lbl_idx})
    unseen_test = sorted({s.label for s in test_s if s.label not in lbl_idx})
    if unseen_val or unseen_test:
        missing = sorted(set(unseen_val) | set(unseen_test))
        raise ValueError(
            f"Validation/test splits contain classes absent from training split: {missing}. "
            "Provide multiple subjects per class so every class appears in the training split."
        )
    x_tr = np.asarray([landmarks_to_feature_vector(s.frames[0]) for s in train_s], dtype=np.float64)
    y_tr = np.asarray([lbl_idx[s.label] for s in train_s], dtype=np.int64)
    x_val = np.asarray([landmarks_to_feature_vector(s.frames[0]) for s in val_s], dtype=np.float64)
    y_val = np.asarray([lbl_idx[s.label] for s in val_s], dtype=np.int64)
    x_te = np.asarray([landmarks_to_feature_vector(s.frames[0]) for s in test_s], dtype=np.float64)

    n_in = x_tr.shape[1]
    n_hid = cfg.hidden_dim
    n_cls = len(labels)
    rng = np.random.default_rng(cfg.random_seed)
    w1 = rng.normal(0.0, np.sqrt(2.0 / max(1, n_in)), size=(n_in, n_hid))
    b1 = np.zeros(n_hid, dtype=np.float64)
    w2 = rng.normal(0.0, np.sqrt(2.0 / max(1, n_hid)), size=(n_hid, n_cls))
    b2 = np.zeros(n_cls, dtype=np.float64)
    one_hot = np.eye(n_cls, dtype=np.float64)[y_tr]

    best_loss = float("inf")
    best_weights = (w1.copy(), b1.copy(), w2.copy(), b2.copy())
    patience = 0
    lr = cfg.learning_rate

    for epoch in range(1, cfg.epochs + 1):
        h_pre = x_tr @ w1 + b1
        h = np.maximum(0.0, h_pre)
        logits = h @ w2 + b2
        probs = softmax(logits, axis=1)

        dlogits = (probs - one_hot) / float(len(x_tr))
        dw2 = h.T @ dlogits + cfg.l2_reg * w2
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ w2.T
        dh[h_pre <= 0.0] = 0.0
        dw1 = x_tr.T @ dh + cfg.l2_reg * w1
        db1 = dh.sum(axis=0)

        w1 -= lr * dw1
        b1 -= lr * db1
        w2 -= lr * dw2
        b2 -= lr * db2
        lr *= cfg.lr_decay

        vh = np.maximum(0.0, x_val @ w1 + b1)
        vlog = vh @ w2 + b2
        vprob = softmax(vlog, axis=1)
        val_loss = float(-np.mean(np.log(np.clip(vprob[np.arange(len(x_val)), y_val], 1e-12, 1.0))))

        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_weights = (w1.copy(), b1.copy(), w2.copy(), b2.copy())
            patience = 0
            if checkpoint_dir is not None:
                cdir = Path(checkpoint_dir)
                cdir.mkdir(parents=True, exist_ok=True)
                (cdir / "checkpoint_best.json").write_text(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "val_loss": val_loss,
                            "labels": labels,
                            "feature_dim": n_in,
                            "weights": {
                                "w1": w1.tolist(),
                                "b1": b1.tolist(),
                                "w2": w2.tolist(),
                                "b2": b2.tolist(),
                            },
                        }
                    ),
                    encoding="utf-8",
                )
        else:
            patience += 1
            if patience >= cfg.early_stopping_patience:
                break

    bw1, bb1, bw2, bb2 = best_weights
    prelim = TrainedGestureBundle(
        algorithm="mlp",
        labels=labels,
        feature_dim=n_in,
        feature_schema="landmarks_v1",
        normalize_features=True,
        weights={
            "w1": bw1.tolist(),
            "b1": bb1.tolist(),
            "w2": bw2.tolist(),
            "b2": bb2.tolist(),
        },
        report={},
    )
    y_pred = prelim.predict(x_te)
    metrics = evaluate_predictions([s.label for s in test_s], y_pred, labels=sorted(set(labels) | {s.label for s in test_s}))
    report = {
        "dataset_name": dataset.manifest.name,
        "dataset_version": dataset.manifest.version,
        "algorithm": "mlp",
        "accuracy": metrics.accuracy,
        "macro_f1": metrics.macro_f1,
        "best_val_loss": best_loss,
    }
    final_bundle = TrainedGestureBundle(
        algorithm="mlp",
        labels=labels,
        feature_dim=n_in,
        feature_schema="landmarks_v1",
        normalize_features=True,
        weights=prelim.weights,
        report=report,
    )
    card = ModelCard(
        model_name=f"{dataset.manifest.name}_mlp",
        architecture=f"2-layer ReLU MLP ({n_in}->{n_hid}->{n_cls})",
        intended_use="Static normalized landmark gesture classification.",
        dataset_name=dataset.manifest.name,
        dataset_version=dataset.manifest.version,
        input_layout=f"float32[{n_in}]",
        output_labels=tuple(labels),
        evaluation_metrics={"accuracy": metrics.accuracy, "macro_f1": metrics.macro_f1},
    )
    return final_bundle, metrics, card


class TemporalConv1DSequenceClassifier(BaseTemporalClassifier):
    """Lightweight variable-length padded 1D temporal convolution + pooled MLP classifier."""

    def __init__(
        self,
        *,
        filters: np.ndarray,
        bias: np.ndarray,
        head_w: np.ndarray,
        head_b: np.ndarray,
        labels: Sequence[str],
        feature_dim: int,
        min_frames: int = 3,
    ) -> None:
        self.filters = np.asarray(filters, dtype=np.float64)   # (kernel_size, feature_dim, out_ch)
        self.bias = np.asarray(bias, dtype=np.float64)         # (out_ch,)
        self.head_w = np.asarray(head_w, dtype=np.float64)     # (out_ch, num_classes)
        self.head_b = np.asarray(head_b, dtype=np.float64)     # (num_classes,)
        self.labels = list(labels)
        self.feature_dim = int(feature_dim)
        self.min_frames = min_frames

    def forward_sequence(self, vectors: Sequence[Sequence[float]]) -> list[float]:
        seq = np.asarray(vectors, dtype=np.float64)
        if seq.ndim != 2 or seq.shape[1] != self.feature_dim:
            raise ValueError(f"Expected sequence shape (T, {self.feature_dim}), got {seq.shape}.")
        if len(seq) == 0:
            raise ValueError("Sequence must contain at least one frame vector.")
        k = self.filters.shape[0]
        if len(seq) < k:
            pad = np.repeat(seq[-1:], k - len(seq), axis=0)
            seq = np.concatenate([seq, pad], axis=0)
        conv_outputs: list[np.ndarray] = []
        for t in range(len(seq) - k + 1):
            window = seq[t : t + k]
            act = np.maximum(0.0, np.tensordot(window, self.filters, axes=([0, 1], [0, 1])) + self.bias)
            conv_outputs.append(act)
        pooled = np.mean(np.stack(conv_outputs, axis=0), axis=0)
        logits = pooled @ self.head_w + self.head_b
        return softmax(logits, axis=-1).tolist()

    def classify_sequence(self, sequence: Sequence[Any]) -> ClassificationResult:
        if len(sequence) < self.min_frames:
            return ClassificationResult(label="UNKNOWN", confidence=0.0)
        vectors = [flatten_features(frame.features) for frame in sequence]
        probs = self.forward_sequence(vectors)
        idx = int(np.argmax(probs))
        return ClassificationResult(label=self.labels[idx], confidence=float(probs[idx]))


__all__ = [
    "DeepTrainConfig",
    "ModelCard",
    "TemporalConv1DSequenceClassifier",
    "quantize_mlp_bundle_int8",
    "train_landmark_mlp",
]
