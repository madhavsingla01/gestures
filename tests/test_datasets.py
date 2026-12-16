"""Tests for Phase 11 — Consent-Aware Dataset Collection, Validation, Splitting & Export."""

from __future__ import annotations

import math
import pytest

from gestures.datasets import (
    DatasetManifest,
    DatasetSample,
    GestureDataset,
    subject_independent_split,
    validate_dataset,
)


def _pts(offset: float) -> list[tuple[float, float, float]]:
    return [(offset, 0.2, 0.0), (offset + 0.1, 0.3, 0.0)]


def test_dataset_consent_privacy_validation_relabel_and_roundtrip(tmp_path):
    manifest = DatasetManifest(
        name="demo_gestures",
        consent_recorded=True,
        store_raw_video=False,
        license="MIT",
        random_seed=7,
    )
    ds = GestureDataset(manifest)
    ds.add_sample(DatasetSample("s1", "THUMBS_UP", "sub_a", "sess1", [_pts(0.1)], raw_frame_ref="secret.png"))
    ds.add_sample(DatasetSample("s2", "FIST", "sub_b", "sess1", [_pts(0.2)]))
    ds.add_sample(DatasetSample("s3", "PEACE", "sub_c", "sess1", [_pts(0.3)]))

    # Raw frame ref stripped because store_raw_video=False
    assert ds.samples[0].raw_frame_ref is None
    assert ds.review().passed is True

    ds.relabel("s3", "PEACE_SIGN")
    jsonl_path = ds.export_jsonl(tmp_path / "ds")
    assert jsonl_path.exists()
    loaded = GestureDataset.load_jsonl(tmp_path / "ds")
    assert [s.label for s in loaded.samples] == ["THUMBS_UP", "FIST", "PEACE_SIGN"]

    assert (ds.export_csv(tmp_path / "out.csv")).exists()
    assert (ds.export_npz(tmp_path / "out.npz")).exists()

    removed = loaded.delete_subject("sub_b")
    assert removed == 1
    assert all(s.subject_id != "sub_b" for s in loaded.samples)

    no_consent = GestureDataset(DatasetManifest(name="bad", consent_recorded=False))
    with pytest.raises(ValueError):
        no_consent.export_jsonl(tmp_path / "blocked")


def test_dataset_quality_checks_and_subject_independent_split():
    samples = [
        DatasetSample("s1", "A", "sub_1", "s", [_pts(0.1)]),
        DatasetSample("s1_dup", "A", "sub_1", "s", [_pts(0.1)]),  # duplicate content
        DatasetSample("s2_empty", "B", "sub_2", "s", []),
        DatasetSample("s3_nan", "B", "sub_3", "s", [[(math.nan, 0.0, 0.0)]]),
    ]
    report = validate_dataset(samples)
    assert report.passed is False
    assert "s1_dup" in report.duplicate_samples
    assert "s2_empty" in report.empty_samples
    assert "s3_nan" in report.corrupt_samples

    clean = [
        DatasetSample(f"s{i}", "A" if i % 2 == 0 else "B", f"sub_{i // 2}", "1", [_pts(0.05 * i)])
        for i in range(8)
    ]
    train, val, test = subject_independent_split(clean, seed=42)
    train_subs = {s.subject_id for s in train}
    val_subs = {s.subject_id for s in val}
    test_subs = {s.subject_id for s in test}
    assert train_subs and test_subs
    assert train_subs.isdisjoint(val_subs)
    assert train_subs.isdisjoint(test_subs)
    assert val_subs.isdisjoint(test_subs)
