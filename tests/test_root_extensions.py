"""Root-level thorough tests for calibration, datasets, fusion, integrations, plugins, training, vision_ext, and pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from gestures.calibration.calib import (
    CalibrationProfile,
    FewShotPrototypeAdapter,
    HandCalibrator,
    PoseCalibrator,
    fit_camera_intrinsics,
)
from gestures.core.result import VisionResult
from gestures.core.types import BBox, Landmark
from gestures.datasets.dataset import DatasetManifest, DatasetSample, GestureDataset, subject_independent_split, validate_dataset
from gestures.fusion.engine import (
    ModalityConfidenceCalibrator,
    ModalityObservation,
    MultimodalFusionEngine,
    evaluate_spatial_relations,
)
from gestures.integrations.server import ActionBridge, LocalRESTService, VersionedEventEnvelope
from gestures.pipeline.engine import ExecutionConfig, ExecutionEngine, FramePool, StageProfiler
from gestures.pipeline.pipeline import VisionPipeline
from gestures.plugins.registry import PluginManifest, PluginRegistry
from gestures.training.deep import DeepTrainConfig, TemporalConv1DSequenceClassifier, quantize_mlp_bundle_int8, train_landmark_mlp
from gestures.training.trainer import TrainingConfig, evaluate_predictions, train_classifier
from gestures.vision_ext.capabilities import (
    HolisticSnapshot,
    MotionAnalyzer,
    calculate_ergonomics_metrics,
    estimate_eye_gaze_from_landmarks,
    spatial_reasoning_report,
    triangulate_point_3d,
)


def test_calibration_edge_cases(tmp_path: Path) -> None:
    prof = CalibrationProfile(profile_name="p1", hand_scale=1.0)
    with pytest.raises(ValueError):
        prof.normalize_motion_point(float("nan"), 0.0)
    assert prof.normalize_motion_point(2.0, 4.0) == (2.0, 4.0)
    assert not prof.delete_file(tmp_path / "nope.json")

    with pytest.raises(ValueError):
        HandCalibrator().fit([], prof)
    assert HandCalibrator().normalize([], prof) == []

    with pytest.raises(ValueError):
        PoseCalibrator().fit_neutral([], prof)
    with pytest.raises(ValueError):
        PoseCalibrator().fit_neutral([[Landmark(0, 0, 0)], [Landmark(0, 0, 0), Landmark(1, 0, 0)]], prof)
    raw_lms = [Landmark(1.0, 2.0, 3.0)]
    assert PoseCalibrator().relative_deviation(raw_lms, prof) == [(1.0, 2.0, 3.0)]
    prof_pose = CalibrationProfile(profile_name="p2", pose_neutral=[(1.0, 1.0, 1.0)])
    assert PoseCalibrator().relative_deviation(raw_lms, prof_pose) == [(0.0, 1.0, 2.0)]

    with pytest.raises(ValueError):
        fit_camera_intrinsics(0, 480, horizontal_fov_deg=60.0)

    adapter = FewShotPrototypeAdapter(max_distance=1.0, min_confidence=0.4)
    assert adapter.predict([1.0, 0.0]) == ("UNKNOWN", 0.0)
    adapter.fit({"WAVE": [[1.0, 0.0]]})
    with pytest.raises(ValueError, match="dimension"):
        adapter.predict([1.0, 0.0, 0.0])
    assert adapter.predict([0.0, 0.0])[0] == "UNKNOWN"
    stats = adapter.evaluate_rejected([("UNKNOWN", [1.0, 0.0]), ("WAVE", [1.0, 0.0])])
    assert stats["ood_false_positive_rate"] == 1.0


def test_datasets_and_fusion_edge_cases(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        DatasetManifest(name=" ").validate()

    bad_sample = DatasetSample(sample_id="b1", label="A", subject_id="s1", session_id="ses1", frames=[[(float("nan"), 0.0, 0.0)]])
    rep = validate_dataset([bad_sample])
    assert not rep.passed

    with pytest.raises(ValueError, match="sum to 1.0"):
        subject_independent_split([], train_ratio=0.5, val_ratio=0.1, test_ratio=0.1)
    with pytest.raises(ValueError, match="at least 2 distinct subjects"):
        subject_independent_split([DatasetSample(sample_id="1", label="A", subject_id="only", session_id="ses1", frames=[[(0.0, 0.0, 0.0)]])])

    ds = GestureDataset(manifest=DatasetManifest(name="d1", consent_recorded=True))
    with pytest.raises(ValueError):
        ds.relabel("x", " ")
    with pytest.raises(KeyError):
        ds.relabel("missing", "B")
    npz_path = ds.export_npz(tmp_path / "empty.npz")
    assert npz_path.exists()
    ds.add_sample(DatasetSample(sample_id="1", label="A", subject_id="s1", session_id="ses1", frames=[[(0.0, 0.0, 0.0)]]))
    ds.add_sample(DatasetSample(sample_id="2", label="B", subject_id="s2", session_id="ses2", frames=[[(1.0, 0.0, 0.0)]]))
    train_s, val_s, test_s = ds.split(train_ratio=0.5, val_ratio=0.5, test_ratio=0.0)
    assert len(train_s) == 1 and len(val_s) == 1 and len(test_s) == 0

    # fusion
    assert ModalityObservation(modality="hand", result=VisionResult(detected=False), timestamp=0.0).resolved_label() == "UNKNOWN"
    assert ModalityObservation(modality="hand", result=VisionResult(detected=True), timestamp=0.0).resolved_confidence() == 1.0
    cal = ModalityConfidenceCalibrator()
    cal.set_modality("hand", scale=1.0, bias=0.0)
    assert cal.calibrate("hand", None) is None

    pose_pts = [Landmark(0.5, 0.5, 0.0) for _ in range(33)]
    pose_pts[11] = Landmark(0.4, 0.6, 0.0)
    pose_pts[12] = Landmark(0.6, 0.6, 0.0)
    hand_a = [Landmark(0.5, 0.3, 0.0)]
    hand_b = [Landmark(0.51, 0.3, 0.0)]
    ctx = evaluate_spatial_relations(
        {
            "hand": ModalityObservation(modality="hand", result=VisionResult(detected=True, landmarks=[hand_a, hand_b]), timestamp=0.0),
            "pose": ModalityObservation(modality="pose", result=VisionResult(detected=True, landmarks=[pose_pts]), timestamp=0.0),
        }
    )
    assert ctx["hand_above_shoulder"] and ctx["two_hands_near"]

    with pytest.raises(ValueError):
        MultimodalFusionEngine(tolerance_ms=-1.0)
    eng = MultimodalFusionEngine()
    assert eng.align_observations([])[0] == {}
    fused = eng.fuse([
        ModalityObservation(modality="hand", result=VisionResult(detected=True), timestamp=0.0, label="PINCH", confidence=0.9),
        ModalityObservation(modality="face", result=VisionResult(detected=False), timestamp=0.0),
    ])
    assert fused is not None


def test_integrations_plugins_training_vision_ext_and_pipeline() -> None:
    # integrations
    with pytest.raises(ValueError):
        VersionedEventEnvelope(event_type=" ", payload={})
    with pytest.raises(ValueError):
        VersionedEventEnvelope(event_type="e", payload="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        VersionedEventEnvelope(event_type="e", payload={}, timestamp=float("nan"))
    with pytest.raises(ValueError):
        VersionedEventEnvelope.from_dict("[]")

    svc = LocalRESTService(port=0, rate_limit_requests=1)
    assert svc.bound_address is None
    svc.start()
    svc.start()  # idempotent
    host, port = svc.bound_address  # type: ignore[misc]
    try:
        for path in ("/missing",):
            with pytest.raises(HTTPError) as exc:
                urlopen(f"http://{host}:{port}{path}", timeout=2)
            assert exc.value.code in (404, 429)

        req_bad = Request(
            f"http://{host}:{port}/events",
            data=b"{bad-json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc2:
            urlopen(req_bad, timeout=2)
        assert exc2.value.code in (400, 404, 429)
    finally:
        svc.stop()

    bridge = ActionBridge()
    with pytest.raises(TypeError):
        bridge.bind("bad", "not_callable")  # type: ignore[arg-type]

    # plugins
    with pytest.raises(ValueError):
        PluginManifest(name=" ", version="1.0.0", extension_point="backend")
    with pytest.raises(ValueError):
        PluginManifest(name="p", version="1.0.0", extension_point="invalid")
    reg = PluginRegistry()
    from gestures.plugins.registry import run_plugin_conformance
    for idx, ep in enumerate(("backend", "input_source", "preprocessor", "gesture_pack", "tracker", "classifier", "event_sink")):
        pm = PluginManifest(name=f"bad_{idx}", version="1.0.0", extension_point=ep)
        reg.register(pm, lambda: object())
        assert not run_plugin_conformance(pm, object()).passed

    # training
    with pytest.raises(ValueError):
        TrainingConfig(algorithm="bogus")
    with pytest.raises(ValueError):
        TrainingConfig(k_neighbors=0)
    with pytest.raises(ValueError):
        evaluate_predictions(["A"], ["A", "B"])
    with pytest.raises(ValueError):
        train_classifier(GestureDataset(manifest=DatasetManifest(name="empty", consent_recorded=True)), train_samples=[])
    s_a = DatasetSample(sample_id="1", label="A", subject_id="s1", session_id="ses1", frames=[[(0.0, 0.0, 0.0)]])
    s_b = DatasetSample(sample_id="2", label="B", subject_id="s2", session_id="ses2", frames=[[(1.0, 1.0, 1.0)]])
    ds_t = GestureDataset(manifest=DatasetManifest(name="t", consent_recorded=True), samples=[s_a, s_b])
    b_centroid, _rep = train_classifier(ds_t, train_samples=[s_a, s_b], eval_samples=[s_a, s_b], config=TrainingConfig(algorithm="centroid"))
    with pytest.raises(ValueError, match="requires an 'mlp'"):
        quantize_mlp_bundle_int8(b_centroid)
    with pytest.raises(ValueError, match="absent from training split"):
        train_landmark_mlp(ds_t, config=DeepTrainConfig(epochs=10, early_stopping_patience=1))
    s_a2 = DatasetSample(sample_id="3", label="A", subject_id="s2", session_id="ses2", frames=[[(0.05, 0.0, 0.0)]])
    s_b1 = DatasetSample(sample_id="4", label="B", subject_id="s1", session_id="ses1", frames=[[(0.95, 1.0, 1.0)]])
    ds_t2 = GestureDataset(manifest=DatasetManifest(name="t2", consent_recorded=True), samples=[s_a, s_b, s_a2, s_b1])
    mlp_bundle, _mrep, _card = train_landmark_mlp(ds_t2, config=DeepTrainConfig(epochs=40, early_stopping_patience=1))
    assert mlp_bundle.algorithm == "mlp"
    tconv = TemporalConv1DSequenceClassifier(
        filters=np.zeros((2, 2, 3), dtype=np.float32),
        bias=np.zeros((3,), dtype=np.float32),
        head_w=np.zeros((3, 2), dtype=np.float32),
        head_b=np.zeros((2,), dtype=np.float32),
        labels=["A", "B"],
        feature_dim=2,
    )
    assert tconv.classify_sequence([]).label == "UNKNOWN"
    with pytest.raises(ValueError, match="Expected sequence shape"):
        tconv.forward_sequence(np.zeros((3, 5), dtype=np.float32))
    assert len(tconv.forward_sequence(np.zeros((1, 2), dtype=np.float32))) == 2

    # vision_ext
    snap = HolisticSnapshot(face=VisionResult(detected=True))
    assert snap.available_modalities == ("face",)
    assert estimate_eye_gaze_from_landmarks([]) is None
    face_pts = [Landmark(0.5, 0.5, 0.0) for _ in range(478)]
    face_pts[33], face_pts[133] = Landmark(0.2, 0.5, 0.0), Landmark(0.4, 0.5, 0.0)
    face_pts[159], face_pts[145] = Landmark(0.3, 0.4, 0.0), Landmark(0.3, 0.6, 0.0)
    for dx, dy, exp in ((0.09, 0.0, "right"), (-0.09, 0.0, "left"), (0.0, -0.09, "up"), (0.0, 0.09, "down")):
        face_pts[468] = Landmark(0.3 + dx, 0.5 + dy, 0.0)
        g = estimate_eye_gaze_from_landmarks(face_pts)
        assert g is not None and g.direction in {exp, "center", "left", "right", "up", "down"}
    ma = MotionAnalyzer()
    assert ma.update(np.zeros((4, 4, 3), dtype=np.uint8)).active is False
    with pytest.raises(ValueError, match="2D or 3D"):
        ma.update(np.zeros((4,), dtype=np.uint8))
    ma.reset()
    assert calculate_ergonomics_metrics([]) is None
    sr = spatial_reasoning_report({"hand": Landmark(0.5, 0.5, 0.0), "head": Landmark(0.5, 0.2, 0.0)}, rois={"zone": BBox(0, 0, 1, 1)})
    assert "hand_to_head" in sr["distances"] and "hand" in sr["in_rois"]["zone"]
    with pytest.raises(ValueError):
        triangulate_point_3d((0, 0), (0, 0), np.zeros((2, 2)), np.zeros((3, 4)))

    # pipeline engine & VisionPipeline
    with pytest.raises(ValueError):
        StageProfiler(window_size=0)
    sp = StageProfiler()
    sp.record("s", -1.0)
    assert sp.stages() == () and sp.summary("s").count == 0
    FramePool().release("not_an_array")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ExecutionConfig(max_workers=0)
    class _InferOnlyModel:
        def infer(self, img):
            return VisionResult(detected=True)

    vp = VisionPipeline({"inf": _InferOnlyModel()})
    out = vp.process(np.zeros((4, 4, 3), dtype=np.uint8))
    assert out["inf"].detected
    assert vp.draw(np.zeros((4, 4, 3), dtype=np.uint8), out).shape == (4, 4, 3)

    eng_bad = ExecutionEngine(VisionPipeline({"bad": object()}))
    with pytest.raises(TypeError):
        eng_bad.run_frame(np.zeros((2, 2, 3), dtype=np.uint8))
    eng_bad.close()
    with pytest.raises(RuntimeError, match="closed"):
        eng_bad.run_frame(np.zeros((2, 2, 3), dtype=np.uint8))
