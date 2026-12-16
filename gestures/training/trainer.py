"""Dependency-light custom gesture training, evaluation, and bundle export framework."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from gestures.core.geometry import normalize_landmarks
from gestures.core.math_utils import softmax
from gestures.core.types import Landmark
from gestures.datasets.dataset import DatasetSample, GestureDataset, subject_independent_split
from gestures.gesture.classifier import ExportedClassifierBundle


def landmarks_to_feature_vector(
    points: Sequence[Landmark | tuple[float, float, float]],
    *,
    normalize: bool = True,
) -> list[float]:
    """Deterministic coordinate feature transform shared between training & inference."""
    lms = [
        p if isinstance(p, Landmark) else Landmark(float(p[0]), float(p[1]), float(p[2]))
        for p in points
    ]
    if normalize and lms:
        lms = normalize_landmarks(lms, anchor_index=0, mode="anchor")
    vec: list[float] = []
    for lm in lms:
        vec.extend((float(lm.x), float(lm.y), float(lm.z)))
    return vec


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Explicit hyperparameters and split controls for reproducible training."""

    algorithm: str = "linear"  # "centroid" | "knn" | "linear"
    k_neighbors: int = 3
    learning_rate: float = 0.2
    epochs: int = 60
    l2_reg: float = 1e-3
    random_seed: int = 42
    class_weighted: bool = True
    normalize_features: bool = True
    feature_schema: str = "landmarks_v1"

    def __post_init__(self) -> None:
        if self.algorithm not in {"centroid", "knn", "linear"}:
            raise ValueError(f"Unsupported algorithm {self.algorithm!r}.")
        if self.k_neighbors < 1 or self.epochs < 1 or self.learning_rate <= 0.0:
            raise ValueError("k_neighbors, epochs, and learning_rate must be positive.")


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    """Per-class and macro classification metrics plus confusion matrix."""

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    labels: tuple[str, ...]
    per_class: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]


def evaluate_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
) -> EvaluationMetrics:
    """Compute precision, recall, F1, accuracy, and confusion matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    label_list = tuple(labels) if labels is not None else tuple(sorted(set(y_true) | set(y_pred)))
    idx_of = {lbl: i for i, lbl in enumerate(label_list)}
    n_cls = len(label_list)
    cm = [[0] * n_cls for _ in range(n_cls)]

    correct = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            correct += 1
        if yt in idx_of and yp in idx_of:
            cm[idx_of[yt]][idx_of[yp]] += 1

    per_class: dict[str, dict[str, float]] = {}
    precs: list[float] = []
    recs: list[float] = []
    f1s: list[float] = []
    for i, lbl in enumerate(label_list):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n_cls) if r != i)
        fn = sum(cm[i][c] for c in range(n_cls) if c != i)
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        support = float(sum(cm[i]))
        per_class[lbl] = {"precision": prec, "recall": rec, "f1": f1, "support": support}
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)

    acc = (correct / float(len(y_true))) if y_true else 0.0
    return EvaluationMetrics(
        accuracy=acc,
        macro_precision=sum(precs) / len(precs) if precs else 0.0,
        macro_recall=sum(recs) / len(recs) if recs else 0.0,
        macro_f1=sum(f1s) / len(f1s) if f1s else 0.0,
        labels=label_list,
        per_class=per_class,
        confusion_matrix=cm,
    )


class TrainedGestureBundle:
    """Trained baseline classifier capable of local prediction and JSON bundle export."""

    def __init__(
        self,
        *,
        algorithm: str,
        labels: Sequence[str],
        feature_dim: int,
        feature_schema: str,
        normalize_features: bool,
        weights: dict[str, Any],
        report: dict[str, Any],
    ) -> None:
        self.algorithm = algorithm
        self.labels = list(labels)
        self.feature_dim = int(feature_dim)
        self.feature_schema = feature_schema
        self.normalize_features = normalize_features
        self.weights = weights
        self.report = report

    def predict(self, vectors: Sequence[Sequence[float]] | np.ndarray) -> list[str]:
        return [self.labels[int(np.argmax(row))] for row in self.predict_proba(vectors)]

    def predict_proba(self, vectors: Sequence[Sequence[float]] | np.ndarray) -> list[list[float]]:
        bundle = ExportedClassifierBundle(self.to_bundle_dict(), expected_schema=self.feature_schema)
        return bundle.predict_proba(vectors)  # type: ignore[arg-type]

    def to_bundle_dict(self) -> dict[str, Any]:
        payload = {
            "bundle_version": "1.0.0",
            "algorithm": self.algorithm,
            "labels": self.labels,
            "feature_dim": self.feature_dim,
            "feature_schema": self.feature_schema,
            "normalize_features": self.normalize_features,
            "weights": self.weights,
            "report": self.report,
        }
        canonical = json.dumps(payload, sort_keys=True)
        payload["artifact_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return payload

    def export_bundle(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_bundle_dict(), indent=2), encoding="utf-8")
        return out


def _sample_to_vector(sample: DatasetSample, *, normalize: bool) -> list[float]:
    if not sample.frames:
        raise ValueError(f"Sample {sample.sample_id!r} has no frames.")
    return landmarks_to_feature_vector(sample.frames[0], normalize=normalize)


def train_classifier(
    dataset: GestureDataset,
    config: TrainingConfig | None = None,
    *,
    train_samples: Sequence[DatasetSample] | None = None,
    eval_samples: Sequence[DatasetSample] | None = None,
) -> tuple[TrainedGestureBundle, EvaluationMetrics]:
    """Train a baseline gesture classifier, evaluate it, and return bundle + report."""
    cfg = config or TrainingConfig()
    if train_samples is None:
        tr, val, te = subject_independent_split(dataset.samples, seed=cfg.random_seed)
        train_set = tr
        test_set = te if te else val
        split_strategy = "subject_independent"
    else:
        train_set = list(train_samples)
        test_set = list(train_samples if eval_samples is None else eval_samples)
        split_strategy = "caller_supplied"

    if not train_set:
        raise ValueError("Cannot train on an empty training sample set.")

    labels = sorted({s.label for s in train_set})
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    x_train = np.asarray(
        [_sample_to_vector(s, normalize=cfg.normalize_features) for s in train_set],
        dtype=np.float64,
    )
    y_train = np.asarray([label_to_idx[s.label] for s in train_set], dtype=np.int64)
    n_samples, feat_dim = x_train.shape
    n_cls = len(labels)

    counts = Counter(int(y) for y in y_train)
    sample_weights = np.ones(n_samples, dtype=np.float64)
    if cfg.class_weighted:
        for i, cls_i in enumerate(y_train):
            sample_weights[i] = float(n_samples) / (float(n_cls) * float(counts[int(cls_i)]))

    if cfg.algorithm == "centroid":
        centers = []
        for c in range(n_cls):
            mask = y_train == c
            centers.append(x_train[mask].mean(axis=0).tolist())
        weights_dict: dict[str, Any] = {"centers": centers}
    elif cfg.algorithm == "knn":
        weights_dict = {
            "train_x": x_train.tolist(),
            "train_y": y_train.tolist(),
            "k_neighbors": cfg.k_neighbors,
        }
    else:
        rng = np.random.default_rng(cfg.random_seed)
        w = rng.normal(0.0, 0.01, size=(n_cls, feat_dim))
        b = np.zeros(n_cls, dtype=np.float64)
        one_hot = np.eye(n_cls, dtype=np.float64)[y_train]
        for _ in range(cfg.epochs):
            logits = x_train @ w.T + b
            probs = softmax(logits, axis=1)
            diff = (probs - one_hot) * sample_weights[:, None] / float(n_samples)
            grad_w = diff.T @ x_train + cfg.l2_reg * w
            grad_b = diff.sum(axis=0)
            w -= cfg.learning_rate * grad_w
            b -= cfg.learning_rate * grad_b
        weights_dict = {"coef": w.tolist(), "intercept": b.tolist()}

    prelim_bundle = TrainedGestureBundle(
        algorithm=cfg.algorithm,
        labels=labels,
        feature_dim=feat_dim,
        feature_schema=cfg.feature_schema,
        normalize_features=cfg.normalize_features,
        weights=weights_dict,
        report={},
    )

    if test_set:
        x_eval = np.asarray(
            [_sample_to_vector(s, normalize=cfg.normalize_features) for s in test_set],
            dtype=np.float64,
        )
        y_true = [s.label for s in test_set]
        y_pred = prelim_bundle.predict(x_eval)
    else:
        y_true = []
        y_pred = []
    metrics = evaluate_predictions(y_true, y_pred, labels=sorted(set(labels) | set(y_true)))

    report = {
        "dataset_name": dataset.manifest.name,
        "dataset_version": dataset.manifest.version,
        "split_strategy": split_strategy,
        "random_seed": cfg.random_seed,
        "algorithm": cfg.algorithm,
        "accuracy": metrics.accuracy,
        "macro_f1": metrics.macro_f1,
        "per_class": metrics.per_class,
        "confusion_matrix": metrics.confusion_matrix,
    }
    final_bundle = TrainedGestureBundle(
        algorithm=cfg.algorithm,
        labels=labels,
        feature_dim=feat_dim,
        feature_schema=cfg.feature_schema,
        normalize_features=cfg.normalize_features,
        weights=weights_dict,
        report=report,
    )
    return final_bundle, metrics


__all__ = [
    "EvaluationMetrics",
    "TrainedGestureBundle",
    "TrainingConfig",
    "evaluate_predictions",
    "landmarks_to_feature_vector",
    "train_classifier",
]
