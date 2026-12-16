"""Regression tests for Phase 1 — Stabilize Existing Implementations."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from gestures.calibration.calib import (
    CalibrationProfile,
    FewShotPrototypeAdapter,
    PoseCalibrator,
    fit_camera_intrinsics,
)
from gestures.core.advanced_tracker import linear_sum_assignment_min_cost
from gestures.core.logger import disable_file_logging, enable_file_logging, logger
from gestures.core.result import VisionResult
from gestures.datasets.dataset import (
    DatasetManifest,
    DatasetQualityReport,
    DatasetSample,
    GestureDataset,
    subject_independent_split,
)
from gestures.fusion.engine import (
    CompositeGestureRule,
    ModalityConfidenceCalibrator,
    ModalityObservation,
    MultimodalFusionEngine,
)
from gestures.gesture.feature_extractor import Features
from gestures.integrations.server import (
    ActionBridge,
    LocalRESTService,
    VersionedEventEnvelope,
    _ClientRateLimiter,
)
from gestures.models.mediapipe_detector import MediaPipeLandmarkerDetector
from gestures.pipeline.engine import ExecutionConfig, ExecutionEngine
from gestures.pipeline.pipeline import VisionPipeline
from gestures.temporal.buffer import FeatureFrame, TemporalBuffer
from gestures.temporal.dtw import DTWTemplate, DTWTemporalClassifier, dtw_distance
from gestures.temporal.segmentation import GestureSegmenter, RepetitionCounter, SegmentState
from gestures.temporal.trajectory import extract_trajectory_stats, resample_trajectory
from gestures.training.deep import (
    DeepTrainConfig,
    TemporalConv1DSequenceClassifier,
    train_landmark_mlp,
)
from gestures.training.trainer import TrainingConfig, train_classifier


# 1. DTW
def test_dtw_dimension_mismatch_and_per_template_threshold() -> None:
    with pytest.raises(ValueError, match="dimension mismatch"):
        dtw_distance([(0.0, 0.0)], [(0.0, 0.0, 0.0)])

    with pytest.raises(ValueError, match="min_frames"):
        DTWTemporalClassifier([], min_frames=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="resample_count"):
        DTWTemporalClassifier([], resample_count=0)
    with pytest.raises(ValueError, match="resample_count"):
        DTWTemporalClassifier([], resample_count=True)  # type: ignore[arg-type]

    # Closer template has a tight max_distance that rejects; farther template accepts.
    clf = DTWTemporalClassifier(
        templates=[
            DTWTemplate(label="TIGHT", points=[(0.0, 0.0, 0.0), (0.9, 0.0, 0.0)], max_distance=0.02),
            DTWTemplate(label="WIDE", points=[(0.0, 0.0, 0.0), (1.3, 0.0, 0.0)], max_distance=1.0),
        ],
        min_frames=2,
        resample_count=None,
        relative_to_start=False,
    )
    seq = [
        FeatureFrame(features=Features(positions={"wrist": (0.0, 0.0, 0.0)}), timestamp=0.0),
        FeatureFrame(features=Features(positions={"wrist": (1.0, 0.0, 0.0)}), timestamp=0.1),
    ]
    res = clf.classify_sequence(seq)
    assert res.label == "WIDE"

    # feature_fn keeps templates symmetric (no shape normalization / resampling applied to templates).
    clf_fn = DTWTemporalClassifier(
        templates=[DTWTemplate(label="CUSTOM", points=[(10.0, 20.0), (11.0, 21.0)], max_distance=0.1)],
        min_frames=2,
        relative_to_start=True,
        resample_count=5,
        feature_fn=lambda s: [tuple(pt) for pt in s],
    )
    res_fn = clf_fn.classify_sequence([(10.0, 20.0), (11.0, 21.0)])
    assert res_fn.label == "CUSTOM"


# 2. Segmentation & RepetitionCounter
def test_segmentation_validation_non_monotonic_and_start_alignment() -> None:
    with pytest.raises(ValueError):
        GestureSegmenter(start_speed=0.5, stop_speed=1.0)
    with pytest.raises(ValueError):
        GestureSegmenter(start_speed=float("nan"))
    with pytest.raises(ValueError):
        GestureSegmenter(min_duration=-0.1)
    with pytest.raises(ValueError):
        RepetitionCounter(high_threshold=float("inf"), low_threshold=0.0)
    with pytest.raises(ValueError):
        RepetitionCounter(high_threshold=1.0, low_threshold=0.0, min_interval_seconds=-1.0)

    seg = GestureSegmenter(start_speed=1.0, stop_speed=0.2, min_duration=0.05)
    assert seg.update((0.0, 0.0, 0.0), timestamp=1.0).state == SegmentState.IDLE
    active = seg.update((1.0, 0.0, 0.0), timestamp=1.5)
    assert active.state == SegmentState.ACTIVE
    assert active.start_timestamp == pytest.approx(1.0)
    assert active.path_distance == pytest.approx(1.0)

    cancelled = seg.update((1.1, 0.0, 0.0), timestamp=1.4)
    assert cancelled.state == SegmentState.CANCELLED
    assert cancelled.start_timestamp == pytest.approx(1.0)
    assert cancelled.end_timestamp == pytest.approx(1.4)


# 3. Trajectory
def test_trajectory_mean_speed_and_resample_validation() -> None:
    seq = [
        FeatureFrame(features=Features(positions={"wrist": (0.0, 0.0, 0.0)}), timestamp=0.0),
        FeatureFrame(features=Features(positions={"wrist": (10.0, 0.0, 0.0)}), timestamp=0.0),  # zero dt step ignored for speed
        FeatureFrame(features=Features(positions={"wrist": (11.0, 0.0, 0.0)}), timestamp=1.0),
    ]
    stats = extract_trajectory_stats(seq)
    assert stats.mean_speed == pytest.approx(1.0)

    with pytest.raises(ValueError, match="finite coordinates"):
        resample_trajectory([(0.0, 0.0, 0.0), (float("nan"), 1.0, 0.0)], num_samples=4)
    with pytest.raises(ValueError, match="finite coordinates"):
        resample_trajectory([(0.0, 0.0)], num_samples=4)  # type: ignore[list-item]


# 4. TemporalBuffer
def test_temporal_buffer_validation_and_thread_safety() -> None:
    with pytest.raises(ValueError):
        TemporalBuffer(max_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TemporalBuffer(max_size=5, window_seconds=float("nan"))
    with pytest.raises(ValueError):
        TemporalBuffer(max_size=5, window_seconds=True)  # type: ignore[arg-type]

    buf = TemporalBuffer(max_size=20, window_seconds=10.0)
    with pytest.raises(ValueError):
        buf.push({}, timestamp=float("inf"))
    with pytest.raises(ValueError):
        buf.last(True)  # type: ignore[arg-type]
    buf.push({}, timestamp=1.0)
    with pytest.raises(ValueError):
        buf.window(float("nan"))

    errors: list[Exception] = []

    def _worker(offset: int) -> None:
        try:
            for i in range(50):
                buf.push({"v": float(offset + i)}, timestamp=float(offset + i))
                _ = buf.window(5.0)
                _ = buf.last(3)
                _ = len(buf)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(k * 10,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


# 5. Fusion engine
def test_fusion_calibrator_alignment_weights_and_rule_guards() -> None:
    with pytest.raises(ValueError):
        ModalityConfidenceCalibrator({"hand": (float("nan"), 0.0)})

    cal = ModalityConfidenceCalibrator({"HAND": (0.5, 0.0)})
    assert cal.calibrate("hand", 0.8) == pytest.approx(1.0 / (1.0 + math.exp(-(0.5 * 0.8))))

    engine = MultimodalFusionEngine(expected_modalities=("hand", "face"), tolerance_ms=100.0)
    engine.register_rule(
        CompositeGestureRule(
            name="BAD_NAN",
            predicate=lambda _obs, _sp: float("nan"),
            required_modalities=("HAND",),
            min_confidence=0.1,
        )
    )
    engine.register_rule(
        CompositeGestureRule(
            name="HIGH_CLAMP",
            predicate=lambda _obs, _sp: 5.0,
            required_modalities=("HAND",),
            min_confidence=0.5,
        )
    )
    obs = [
        ModalityObservation(modality="hand", result=VisionResult(detected=True, confidence=[0.8]), timestamp=1.00),
        ModalityObservation(modality="HAND", result=VisionResult(detected=True, confidence=[0.5]), timestamp=2.00),
        ModalityObservation(modality="audio", result=VisionResult(detected=True, confidence=[0.9]), timestamp=1.01),
    ]
    res = engine.fuse(obs, reference_timestamp=1.00)
    assert "hand" not in res.diagnostics.rejected_modalities
    assert "BAD_NAN" not in res.confidences
    assert res.confidences["HIGH_CLAMP"] == pytest.approx(1.0)


# 6. Datasets
def test_dataset_split_validation_and_docstring() -> None:
    assert "validate_dataset" in (DatasetQualityReport.__doc__ or "")
    samples = [
        DatasetSample(sample_id=f"id{i}", label="A", subject_id=f"s{i}", session_id="ses", frames=[[(0.0, 0.0, 0.0)]])
        for i in range(4)
    ]
    with pytest.raises(ValueError, match="non-negative"):
        subject_independent_split(samples, train_ratio=1.2, val_ratio=-0.2, test_ratio=0.0)

    tr, va, te = subject_independent_split(samples, train_ratio=0.5, val_ratio=0.5, test_ratio=0.0)
    assert len(tr) == 2 and len(va) == 2 and len(te) == 0


# 7. Trainer
def test_trainer_empty_eval_samples_does_not_fallback() -> None:
    s_a = DatasetSample(sample_id="1", label="A", subject_id="s1", session_id="ses1", frames=[[(0.0, 0.0, 0.0)]])
    ds = GestureDataset(manifest=DatasetManifest(name="ds", consent_recorded=True), samples=[s_a])
    _bundle, metrics = train_classifier(ds, train_samples=[s_a], eval_samples=[], config=TrainingConfig(algorithm="centroid"))
    assert metrics.accuracy == 0.0
    assert metrics.per_class["A"]["support"] == 0.0


# 8. Deep training
def test_deep_config_validation_checkpoint_weights_and_empty_seq(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        DeepTrainConfig(hidden_dim=0)
    with pytest.raises(ValueError):
        DeepTrainConfig(epochs=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DeepTrainConfig(learning_rate=float("nan"))
    with pytest.raises(ValueError):
        DeepTrainConfig(lr_decay=1.5)
    with pytest.raises(ValueError):
        DeepTrainConfig(l2_reg=-0.1)

    samples = [
        DatasetSample(sample_id="1", label="A", subject_id="s1", session_id="ses1", frames=[[(0.0, 0.0, 0.0)]]),
        DatasetSample(sample_id="2", label="B", subject_id="s2", session_id="ses2", frames=[[(1.0, 1.0, 1.0)]]),
    ]
    ds_leak = GestureDataset(manifest=DatasetManifest(name="leak", consent_recorded=True), samples=samples)
    with pytest.raises(ValueError, match="absent from training split"):
        train_landmark_mlp(ds_leak, config=DeepTrainConfig(epochs=5))

    samples_ok = samples + [
        DatasetSample(sample_id="3", label="A", subject_id="s2", session_id="ses2", frames=[[(0.1, 0.0, 0.0)]]),
        DatasetSample(sample_id="4", label="B", subject_id="s1", session_id="ses1", frames=[[(0.9, 1.0, 1.0)]]),
    ]
    ds_ok = GestureDataset(manifest=DatasetManifest(name="ok", consent_recorded=True), samples=samples_ok)
    ckpt_dir = tmp_path / "ckpt"
    train_landmark_mlp(ds_ok, config=DeepTrainConfig(epochs=5, early_stopping_patience=5), checkpoint_dir=ckpt_dir)
    ckpt = json.loads((ckpt_dir / "checkpoint_best.json").read_text(encoding="utf-8"))
    assert ckpt["labels"] == ["A", "B"]
    assert set(ckpt["weights"]) == {"w1", "b1", "w2", "b2"}
    assert ckpt["feature_dim"] == len(ckpt["weights"]["w1"])

    tconv = TemporalConv1DSequenceClassifier(
        filters=np.zeros((2, 2, 3), dtype=np.float32),
        bias=np.zeros((3,), dtype=np.float32),
        head_w=np.zeros((3, 2), dtype=np.float32),
        head_b=np.zeros((2,), dtype=np.float32),
        labels=["A", "B"],
        feature_dim=2,
    )
    with pytest.raises(ValueError, match="at least one frame"):
        tconv.forward_sequence(np.zeros((0, 2), dtype=np.float32))


# 9. Calibration
def test_calibration_validations_and_few_shot_rejection() -> None:
    with pytest.raises(ValueError):
        CalibrationProfile.from_dict({"hand_scale": -1.0})
    with pytest.raises(ValueError):
        CalibrationProfile.from_dict({"movement_bounds": [1.0, 0.0, 0.0, 1.0]})
    with pytest.raises(ValueError):
        PoseCalibrator.fit_movement_range([(float("nan"), 0.0)], CalibrationProfile())
    with pytest.raises(ValueError):
        fit_camera_intrinsics(True, 480)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fit_camera_intrinsics(640, 480, horizontal_fov_deg=180.0)
    with pytest.raises(ValueError):
        FewShotPrototypeAdapter(max_distance=0.0)
    with pytest.raises(ValueError):
        FewShotPrototypeAdapter(min_confidence=1.2)

    adapter = FewShotPrototypeAdapter(max_distance=1.0, min_confidence=0.8)
    adapter.fit({"A": [(0.0, 0.0)]})
    assert adapter.predict((0.5, 0.0)) == ("UNKNOWN", 0.0)
    metrics = adapter.evaluate_rejected([("A", (0.0, 0.0)), ("UNKNOWN", (0.5, 0.0))])
    assert metrics["coverage"] == pytest.approx(0.5)


# 10. Integrations server & ActionBridge
def test_integrations_hardening_and_action_bridge() -> None:
    with pytest.raises(ValueError, match="auth_token"):
        LocalRESTService(auth_token="   ")
    with pytest.raises(ValueError, match="max_payload_bytes"):
        LocalRESTService(max_payload_bytes=0)

    limiter = _ClientRateLimiter(max_requests=5, window_seconds=10.0, max_clients=2)
    assert limiter.allow("1.1.1.1")
    assert limiter.allow("2.2.2.2")
    assert limiter.allow("3.3.3.3")
    assert len(limiter._hits) == 2

    svc = LocalRESTService(port=0, auth_token="secret", rate_limit_requests=1, rate_limit_window_seconds=10.0)
    svc.start()
    host, port = svc.bound_address  # type: ignore[misc]
    try:
        with urlopen(f"http://{host}:{port}/health?x=1", timeout=2) as resp:
            assert resp.status == 200
        # /health is now rate-limited
        with pytest.raises(HTTPError) as exc:
            urlopen(f"http://{host}:{port}/health", timeout=2)
        assert exc.value.code == 429
    finally:
        svc.stop()

    svc2 = LocalRESTService(port=0, rate_limit_requests=10)
    svc2.start()
    host2, port2 = svc2.bound_address  # type: ignore[misc]
    try:
        bad_env = VersionedEventEnvelope(event_type="ok", payload={}).to_dict()
        bad_env["schema_version"] = ["bad"]  # triggers TypeError/ValueError on parsing
        req = Request(
            f"http://{host2}:{port2}/events",
            data=json.dumps(bad_env).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc2:
            urlopen(req, timeout=2)
        assert exc2.value.code == 400
    finally:
        svc2.stop()

    bridge = ActionBridge(dry_run=False, max_audit_log=2)

    def _boom(_evt: Any) -> None:
        raise RuntimeError("kaboom")

    bridge.bind("err", "start", _boom)
    assert bridge.dispatch("err", "start") is False
    assert "error: kaboom" in bridge.audit_log[-1]["reason"]
    assert "timestamp" in bridge.audit_log[-1]
    bridge.unbind("err", "start")
    assert bridge.dispatch("err", "start") is False
    bridge.emergency_stop()
    bridge.dispatch("a", "s")
    bridge.dispatch("b", "s")
    bridge.dispatch("c", "s")
    assert len(bridge.audit_log) == 2


# 11. MediaPipeLandmarkerDetector validation & lock
def test_mediapipe_detector_validates_image_and_closes_safely() -> None:
    closed_calls = 0

    class _FakeDetector:
        def detect(self, _img: Any) -> str:
            return "ok"

        def close(self) -> None:
            nonlocal closed_calls
            closed_calls += 1

    det = object.__new__(MediaPipeLandmarkerDetector)
    det._closed = False
    det.detector = _FakeDetector()

    with pytest.raises(ValueError, match="non-empty"):
        det.detect(np.zeros((0, 0, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="non-empty"):
        det.detect(np.zeros((4, 4), dtype=np.uint8))

    det.close()
    det.close()
    assert closed_calls == 1
    with pytest.raises(RuntimeError, match="closed"):
        det.__enter__()


# 12. ExecutionEngine parallel timing, error cancellation & closed __enter__
def test_execution_engine_parallel_timings_cancel_and_closed_enter() -> None:
    class _SlowModel:
        def infer(self, _img: np.ndarray) -> VisionResult:
            time.sleep(0.02)
            return VisionResult(detected=True)

    class _FailModel:
        def infer(self, _img: np.ndarray) -> VisionResult:
            raise RuntimeError("model failed")

    ok_engine = ExecutionEngine(
        VisionPipeline({"a": _SlowModel(), "b": _SlowModel()}),
        config=ExecutionConfig(parallel=True, max_workers=2),
    )
    with ok_engine:
        out = ok_engine.run_frame(np.zeros((4, 4, 3), dtype=np.uint8))
        assert "model.a" in out.timings_ms and "model.b" in out.timings_ms
        assert set(out.results) == {"a", "b"}
    with pytest.raises(RuntimeError, match="closed"):
        ok_engine.__enter__()

    fail_engine = ExecutionEngine(
        VisionPipeline({"ok": _SlowModel(), "fail": _FailModel()}),
        config=ExecutionConfig(parallel=True, max_workers=2, max_in_flight=1),
    )
    with fail_engine:
        with pytest.raises(RuntimeError, match="model failed"):
            fail_engine.run_frame(np.zeros((4, 4, 3), dtype=np.uint8))
        # Semaphore must have been released after awaiting running worker.
        assert fail_engine._semaphore.acquire(blocking=False)
        fail_engine._semaphore.release()


# 13. Logger disable_file_logging
def test_logger_disable_file_logging(tmp_path: Path) -> None:
    log_path = tmp_path / "phase1.log"
    enable_file_logging(log_path)
    assert any(isinstance(h, logging.FileHandler) for h in logger.handlers)
    disable_file_logging()
    assert not any(isinstance(h, logging.FileHandler) for h in logger.handlers)


# 14. linear_sum_assignment_min_cost
def test_linear_sum_assignment_rejects_ragged_and_non_2d() -> None:
    with pytest.raises(ValueError, match="2D sequence"):
        linear_sum_assignment_min_cost(["ab"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="uniform length"):
        linear_sum_assignment_min_cost([[1.0, 2.0], [3.0]])
    with pytest.raises(ValueError, match="uniform length"):
        linear_sum_assignment_min_cost([[1.0], "x"])  # type: ignore[list-item]
    assert math.isfinite(linear_sum_assignment_min_cost([[1.0, 2.0], [3.0, 0.5]])[0][0])
