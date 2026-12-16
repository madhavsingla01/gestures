"""Consent-aware dataset collection, annotation, quality checking, splitting & export."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

from gestures.core.geometry import is_finite_number

DATASET_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """Provenance, consent, license, and schema metadata for a gesture dataset."""

    name: str
    version: str = "1.0.0"
    schema_version: str = DATASET_SCHEMA_VERSION
    task: str = "hand"
    feature_schema: str = "landmarks_v1"
    license: str = "UNSPECIFIED"
    consent_recorded: bool = False
    store_raw_video: bool = False
    source: str = "local_capture"
    augmentations: tuple[str, ...] = ()
    random_seed: int | None = None
    notes: str = ""

    def validate(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("DatasetManifest.name cannot be empty.")
        if not self.consent_recorded:
            raise ValueError("Consent confirmation (consent_recorded=True) is required before dataset export.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "schema_version": self.schema_version,
            "task": self.task,
            "feature_schema": self.feature_schema,
            "license": self.license,
            "consent_recorded": self.consent_recorded,
            "store_raw_video": self.store_raw_video,
            "source": self.source,
            "augmentations": list(self.augmentations),
            "random_seed": self.random_seed,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatasetManifest:
        return cls(
            name=str(data["name"]),
            version=str(data.get("version", "1.0.0")),
            schema_version=str(data.get("schema_version", DATASET_SCHEMA_VERSION)),
            task=str(data.get("task", "hand")),
            feature_schema=str(data.get("feature_schema", "landmarks_v1")),
            license=str(data.get("license", "UNSPECIFIED")),
            consent_recorded=bool(data.get("consent_recorded", False)),
            store_raw_video=bool(data.get("store_raw_video", False)),
            source=str(data.get("source", "local_capture")),
            augmentations=tuple(str(a) for a in (data.get("augmentations") or ())),
            random_seed=data.get("random_seed"),
            notes=str(data.get("notes", "")),
        )


@dataclass
class DatasetSample:
    """One labeled static or sequence landmark sample belonging to a subject/session."""

    sample_id: str
    label: str
    subject_id: str
    session_id: str
    frames: list[list[tuple[float, float, float]]]
    timestamps: list[float] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)
    raw_frame_ref: str | None = None

    def fingerprint(self) -> str:
        payload = json.dumps({"label": self.label, "frames": self.frames}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self, *, strip_raw_ref: bool = False) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "label": self.label,
            "subject_id": self.subject_id,
            "session_id": self.session_id,
            "frames": self.frames,
            "timestamps": self.timestamps,
            "attributes": dict(self.attributes),
            "raw_frame_ref": None if strip_raw_ref else self.raw_frame_ref,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatasetSample:
        return cls(
            sample_id=str(data["sample_id"]),
            label=str(data["label"]),
            subject_id=str(data["subject_id"]),
            session_id=str(data.get("session_id", "default")),
            frames=[
                [(float(p[0]), float(p[1]), float(p[2])) for p in frame]
                for frame in data.get("frames", [])
            ],
            timestamps=[float(t) for t in data.get("timestamps", [])],
            attributes=dict(data.get("attributes") or {}),
            raw_frame_ref=data.get("raw_frame_ref"),
        )


@dataclass(frozen=True, slots=True)
class DatasetQualityReport:
    """Validation and review statistics produced by :func:`validate_dataset`."""

    sample_count: int
    class_counts: dict[str, int]
    subject_counts: dict[str, int]
    empty_samples: tuple[str, ...]
    corrupt_samples: tuple[str, ...]
    duplicate_samples: tuple[str, ...]
    imbalance_ratio: float
    passed: bool


def validate_dataset(samples: Sequence[DatasetSample]) -> DatasetQualityReport:
    """Detect empty sequences, non-finite coordinates, duplicates, and class imbalance."""
    empty_ids: list[str] = []
    corrupt_ids: list[str] = []
    dup_ids: list[str] = []
    seen_hashes: set[str] = set()
    classes: Counter[str] = Counter()
    subjects: Counter[str] = Counter()

    for sample in samples:
        classes[sample.label] += 1
        subjects[sample.subject_id] += 1

        if not sample.frames or any(not frame for frame in sample.frames):
            empty_ids.append(sample.sample_id)
            continue

        bad_coord = False
        for frame in sample.frames:
            for pt in frame:
                if len(pt) != 3 or not all(is_finite_number(c) for c in pt):
                    bad_coord = True
                    break
            if bad_coord:
                break
        if sample.timestamps and len(sample.timestamps) != len(sample.frames):
            bad_coord = True
        if sample.label == "" or sample.subject_id == "":
            bad_coord = True
        if bad_coord:
            corrupt_ids.append(sample.sample_id)
            continue

        fp = sample.fingerprint()
        if fp in seen_hashes:
            dup_ids.append(sample.sample_id)
        else:
            seen_hashes.add(fp)

    counts = list(classes.values())
    imbalance = (max(counts) / min(counts)) if counts and min(counts) > 0 else (math.inf if counts else 0.0)
    passed = not (empty_ids or corrupt_ids or dup_ids)
    return DatasetQualityReport(
        sample_count=len(samples),
        class_counts=dict(classes),
        subject_counts=dict(subjects),
        empty_samples=tuple(empty_ids),
        corrupt_samples=tuple(corrupt_ids),
        duplicate_samples=tuple(dup_ids),
        imbalance_ratio=float(imbalance),
        passed=passed,
    )


def subject_independent_split(
    samples: Sequence[DatasetSample],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[DatasetSample], list[DatasetSample], list[DatasetSample]]:
    """Split samples by ``subject_id`` so no subject appears in more than one split."""
    if any(not is_finite_number(r) or float(r) < 0.0 for r in (train_ratio, val_ratio, test_ratio)):
        raise ValueError("train_ratio, val_ratio, and test_ratio must be finite and non-negative.")
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

    by_subject: dict[str, list[DatasetSample]] = {}
    for s in samples:
        by_subject.setdefault(s.subject_id, []).append(s)

    subjects = sorted(by_subject.keys())
    if len(subjects) < 2 and samples:
        raise ValueError("Subject-independent split requires at least 2 distinct subjects.")

    rng = random.Random(seed)
    rng.shuffle(subjects)

    n = len(subjects)
    n_train = max(1, int(round(n * train_ratio))) if train_ratio > 0 else 0
    n_val = max(0, int(round(n * val_ratio))) if val_ratio > 0 else 0
    if n >= 3 and n_val == 0 and val_ratio > 0:
        n_val = 1
    if test_ratio == 0.0:
        n_val = max(0, n - n_train)
        if n_train == n and n >= 2 and val_ratio > 0:
            n_train = n - 1
            n_val = 1
    elif n_train + n_val >= n and n >= 2:
        if n >= 3 and val_ratio > 0:
            n_val = min(max(1, n_val), n - 2)
            n_train = max(1, n - n_val - 1)
        else:
            n_train = max(1, n - 1)
            n_val = 0

    train_subs = set(subjects[:n_train])
    val_subs = set(subjects[n_train : n_train + n_val])
    test_subs = set(subjects[n_train + n_val :])

    train = [s for s in samples if s.subject_id in train_subs]
    val = [s for s in samples if s.subject_id in val_subs]
    test = [s for s in samples if s.subject_id in test_subs]
    return train, val, test


class GestureDataset:
    """Consent-aware local dataset container with annotation & export workflows."""

    def __init__(self, manifest: DatasetManifest, samples: Sequence[DatasetSample] | None = None) -> None:
        self.manifest = manifest
        self.samples: list[DatasetSample] = list(samples or ())

    def add_sample(self, sample: DatasetSample) -> None:
        if not self.manifest.store_raw_video and sample.raw_frame_ref is not None:
            sample = DatasetSample(
                sample_id=sample.sample_id,
                label=sample.label,
                subject_id=sample.subject_id,
                session_id=sample.session_id,
                frames=sample.frames,
                timestamps=sample.timestamps,
                attributes=sample.attributes,
                raw_frame_ref=None,
            )
        self.samples.append(sample)

    def relabel(self, sample_id: str, new_label: str) -> None:
        if not new_label.strip():
            raise ValueError("new_label cannot be empty.")
        for sample in self.samples:
            if sample.sample_id == sample_id:
                sample.label = new_label
                return
        raise KeyError(f"Sample {sample_id!r} not found.")

    def delete_subject(self, subject_id: str) -> int:
        """Delete all samples belonging to ``subject_id`` (privacy/retention control)."""
        before = len(self.samples)
        self.samples = [s for s in self.samples if s.subject_id != subject_id]
        return before - len(self.samples)

    def review(self) -> DatasetQualityReport:
        return validate_dataset(self.samples)

    def split(
        self,
        *,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ) -> tuple[list[DatasetSample], list[DatasetSample], list[DatasetSample]]:
        return subject_independent_split(
            self.samples,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )

    def export_jsonl(self, directory: str | Path) -> Path:
        """Write ``manifest.json`` + ``samples.jsonl`` locally (requires consent)."""
        self.manifest.validate()
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        strip_raw = not self.manifest.store_raw_video
        (root / "manifest.json").write_text(
            json.dumps(self.manifest.to_dict(), indent=2), encoding="utf-8"
        )
        samples_path = root / "samples.jsonl"
        lines = [json.dumps(s.to_dict(strip_raw_ref=strip_raw)) for s in self.samples]
        samples_path.write_text("\n".join(lines), encoding="utf-8")
        return samples_path

    @classmethod
    def load_jsonl(cls, directory: str | Path) -> GestureDataset:
        root = Path(directory)
        manifest = DatasetManifest.from_dict(
            json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        )
        text = (root / "samples.jsonl").read_text(encoding="utf-8")
        samples = [
            DatasetSample.from_dict(json.loads(line))
            for line in text.splitlines()
            if line.strip()
        ]
        return cls(manifest=manifest, samples=samples)

    def export_csv(self, path: str | Path) -> Path:
        """Write flattened first-frame landmark coordinates alongside labels to CSV."""
        self.manifest.validate()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["sample_id", "label", "subject_id", "session_id", "num_frames", "coords_json"])
            for s in self.samples:
                writer.writerow([s.sample_id, s.label, s.subject_id, s.session_id, len(s.frames), json.dumps(s.frames[0] if s.frames else [])])
        return out

    def export_npz(self, path: str | Path) -> Path:
        """Export fixed-length sample coordinates & labels as a compressed NumPy archive."""
        self.manifest.validate()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not self.samples:
            np.savez(out, X=np.zeros((0, 0), dtype=np.float32), y=np.asarray([], dtype=str))
            return out
        first_frame_vecs = [
            [c for pt in s.frames[0] for c in pt]
            for s in self.samples
        ]
        np.savez(
            out,
            X=np.asarray(first_frame_vecs, dtype=np.float32),
            y=np.asarray([s.label for s in self.samples]),
            subjects=np.asarray([s.subject_id for s in self.samples]),
        )
        return out


__all__ = [
    "DATASET_SCHEMA_VERSION",
    "DatasetManifest",
    "DatasetQualityReport",
    "DatasetSample",
    "GestureDataset",
    "subject_independent_split",
    "validate_dataset",
]
