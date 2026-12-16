"""Multimodal alignment, early/late fusion, spatial reasoning, and composite recognition."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import threading
from types import MappingProxyType
from typing import Any

from gestures.core.advanced_tracker import PersonAssociator, PersonGroup
from gestures.core.geometry import calculate_bbox, is_finite_number
from gestures.core.result import VisionResult
from gestures.core.types import Landmark


def _centroid(landmarks: Sequence[Landmark]) -> tuple[float, float, float] | None:
    if not landmarks:
        return None
    n = float(len(landmarks))
    return (
        sum(lm.x for lm in landmarks) / n,
        sum(lm.y for lm in landmarks) / n,
        sum(lm.z for lm in landmarks) / n,
    )


def _label_name(item: Any) -> str:
    if hasattr(item, "name"):
        return str(item.name)
    return str(item)


@dataclass(frozen=True, slots=True)
class ModalityObservation:
    """Normalized observation produced by one modality (hand, face, pose, motion)."""

    modality: str
    result: VisionResult
    timestamp: float
    source_id: str | None = None
    label: str | None = None
    confidence: float | None = None

    def resolved_label(self) -> str:
        if self.label is not None:
            return self.label
        if self.result.gesture:
            return _label_name(self.result.gesture[0])
        return "UNKNOWN"

    def resolved_confidence(self) -> float | None:
        if self.confidence is not None:
            return float(self.confidence)
        if self.result.confidence:
            return float(self.result.confidence[0])
        return 1.0 if self.result.detected else None


class ModalityConfidenceCalibrator:
    """Affine-sigmoid confidence calibrator preserving per-modality meaning."""

    def __init__(self, params: Mapping[str, tuple[float, float]] | None = None) -> None:
        # modality -> (scale, bias)
        self._params: dict[str, tuple[float, float]] = {}
        for k, (scale, bias) in (params or {}).items():
            self.set_modality(k, scale=scale, bias=bias)

    def set_modality(self, modality: str, *, scale: float = 1.0, bias: float = 0.0) -> None:
        if not (is_finite_number(scale) and is_finite_number(bias)):
            raise ValueError("Calibrator scale and bias must be finite.")
        self._params[modality.lower()] = (float(scale), float(bias))

    def calibrate(self, modality: str, raw_score: float | None) -> float | None:
        if raw_score is None or not is_finite_number(raw_score):
            return None
        key = modality.lower()
        scale, bias = self._params.get(key, (1.0, 0.0))
        if key not in self._params:
            return max(0.0, min(1.0, float(raw_score)))
        logit = scale * float(raw_score) + bias
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))


@dataclass(frozen=True, slots=True)
class FusionDiagnostics:
    """Provenance and timing report emitted by :class:`MultimodalFusionEngine`."""

    reference_timestamp: float
    tolerance_ms: float
    contributing_modalities: tuple[str, ...]
    missing_modalities: tuple[str, ...]
    rejected_modalities: Mapping[str, str]
    modality_timestamps: Mapping[str, float]
    calibrated_confidences: Mapping[str, float]
    spatial_relations: Mapping[str, bool]


@dataclass(frozen=True, slots=True)
class CompositeGestureRule:
    """Declarative multimodal rule combining multiple modalities & spatial predicates."""

    name: str
    predicate: Callable[[Mapping[str, ModalityObservation], Mapping[str, bool]], float]
    required_modalities: tuple[str, ...] = ()
    min_confidence: float = 0.5


@dataclass(frozen=True, slots=True)
class MultimodalFusionResult:
    """Unified output combining composite matches, late/early fusion & diagnostics."""

    labels: tuple[str, ...]
    confidences: Mapping[str, float]
    early_features: Mapping[str, float | None]
    person_groups: tuple[PersonGroup, ...]
    diagnostics: FusionDiagnostics


def evaluate_spatial_relations(
    observations: Mapping[str, ModalityObservation],
    *,
    near_threshold: float = 0.18,
) -> dict[str, bool]:
    """Compute interpretable cross-modality spatial relationships."""
    hand_obs = observations.get("hand")
    face_obs = observations.get("face")
    pose_obs = observations.get("pose")

    hand_groups = (hand_obs.result.landmarks or []) if hand_obs and hand_obs.result.detected else []
    face_groups = (face_obs.result.landmarks or []) if face_obs and face_obs.result.detected else []
    pose_groups = (pose_obs.result.landmarks or []) if pose_obs and pose_obs.result.detected else []

    hand_near_face = False
    if hand_groups and face_groups:
        face_box = calculate_bbox(face_groups[0])
        face_c = ((face_box.x_min + face_box.x_max) * 0.5, (face_box.y_min + face_box.y_max) * 0.5)
        for hg in hand_groups:
            hc = _centroid(hg)
            if hc is not None and math.hypot(hc[0] - face_c[0], hc[1] - face_c[1]) <= near_threshold:
                hand_near_face = True
                break

    hand_above_shoulder = False
    if hand_groups and pose_groups and len(pose_groups[0]) > 12:
        sh_y = 0.5 * (pose_groups[0][11].y + pose_groups[0][12].y)
        for hg in hand_groups:
            hc = _centroid(hg)
            if hc is not None and hc[1] < sh_y - 0.03:
                hand_above_shoulder = True
                break

    two_hands_near = False
    if len(hand_groups) >= 2:
        c0 = _centroid(hand_groups[0])
        c1 = _centroid(hand_groups[1])
        if c0 is not None and c1 is not None:
            two_hands_near = math.hypot(c0[0] - c1[0], c0[1] - c1[1]) <= near_threshold

    return {
        "hand_near_face": hand_near_face,
        "hand_above_shoulder": hand_above_shoulder,
        "two_hands_near": two_hands_near,
    }


class MultimodalFusionEngine:
    """Align, associate, and fuse hand/face/pose/motion observations into composite gestures."""

    def __init__(
        self,
        *,
        expected_modalities: Sequence[str] = ("hand", "face", "pose"),
        tolerance_ms: float = 120.0,
        modality_weights: Mapping[str, float] | None = None,
        calibrator: ModalityConfidenceCalibrator | None = None,
        person_associator: PersonAssociator | None = None,
    ) -> None:
        if not is_finite_number(tolerance_ms) or float(tolerance_ms) < 0.0:
            raise ValueError("tolerance_ms must be finite and non-negative.")
        self.expected_modalities = tuple(m.lower() for m in expected_modalities)
        self.tolerance_ms = float(tolerance_ms)
        self.weights = {k.lower(): float(v) for k, v in (modality_weights or {}).items()}
        self.calibrator = calibrator or ModalityConfidenceCalibrator()
        self.associator = person_associator or PersonAssociator()
        self._rules: list[CompositeGestureRule] = []
        self._lock = threading.RLock()

    def register_rule(self, rule: CompositeGestureRule) -> None:
        with self._lock:
            self._rules.append(rule)

    def align_observations(
        self,
        observations: Sequence[ModalityObservation],
        *,
        reference_timestamp: float | None = None,
    ) -> tuple[dict[str, ModalityObservation], dict[str, str], float]:
        """Align modality observations within ``tolerance_ms``; reject stale/invalid entries."""
        valid_obs = [o for o in observations if is_finite_number(o.timestamp)]
        if not valid_obs:
            ref = 0.0 if reference_timestamp is None else float(reference_timestamp)
            return {}, {}, ref

        ref = max(o.timestamp for o in valid_obs) if reference_timestamp is None else float(reference_timestamp)
        tol_sec = self.tolerance_ms / 1000.0
        aligned: dict[str, ModalityObservation] = {}
        rejected: dict[str, str] = {}

        for obs in valid_obs:
            key = obs.modality.lower()
            delta = abs(obs.timestamp - ref)
            if delta > tol_sec:
                if key not in aligned:
                    rejected[key] = f"timestamp_skew_{delta * 1000.0:.1f}ms"
                continue
            prev = aligned.get(key)
            if prev is None or abs(obs.timestamp - ref) < abs(prev.timestamp - ref):
                aligned[key] = obs
                rejected.pop(key, None)

        return aligned, rejected, ref

    def fuse(
        self,
        observations: Sequence[ModalityObservation],
        *,
        reference_timestamp: float | None = None,
    ) -> MultimodalFusionResult:
        """Execute alignment, person grouping, early/late fusion & composite rules."""
        aligned, rejected, ref = self.align_observations(
            observations, reference_timestamp=reference_timestamp
        )

        # Preserve missing semantics via explicit None values (never 0-filled fakes).
        early_features: dict[str, float | None] = {}
        calibrated_confs: dict[str, float] = {}
        modality_timestamps: dict[str, float] = {}
        late_scores: dict[str, float] = {}

        for mod in self.expected_modalities:
            if mod not in aligned:
                early_features[f"{mod}.present"] = 0.0
                early_features[f"{mod}.confidence"] = None
                continue
            obs = aligned[mod]
            modality_timestamps[mod] = obs.timestamp
            cal = self.calibrator.calibrate(mod, obs.resolved_confidence())
            early_features[f"{mod}.present"] = 1.0 if obs.result.detected else 0.0
            early_features[f"{mod}.confidence"] = cal
            if cal is not None:
                calibrated_confs[mod] = cal
                lbl = obs.resolved_label()
                if lbl != "UNKNOWN" and obs.result.detected:
                    w = self.weights.get(mod, 1.0)
                    late_scores[lbl] = late_scores.get(lbl, 0.0) + w * cal

        # Normalize late scores strictly by expected participating weight
        participating_expected = [m for m in self.expected_modalities if m in aligned]
        total_weight = sum(self.weights.get(m, 1.0) for m in participating_expected) or 1.0
        normalized_late = {lbl: min(1.0, score / total_weight) for lbl, score in late_scores.items()}

        spatial = evaluate_spatial_relations(aligned)

        # Person association using modality centroids + track IDs
        poses_map: dict[int, tuple[float, float, float]] = {}
        faces_map: dict[int, tuple[float, float, float]] = {}
        hands_map: dict[int, tuple[float, float, float]] = {}
        for mod, target in (("pose", poses_map), ("face", faces_map), ("hand", hands_map)):
            mod_obs = aligned.get(mod)
            if mod_obs is not None and mod_obs.result.detected and mod_obs.result.landmarks:
                for idx, lm_group in enumerate(mod_obs.result.landmarks):
                    c = _centroid(lm_group)
                    if c is not None:
                        tid = (
                            mod_obs.result.track_ids[idx]
                            if mod_obs.result.track_ids and idx < len(mod_obs.result.track_ids)
                            else idx + 1
                        )
                        target[tid] = c
        groups = tuple(self.associator.associate(poses=poses_map, faces=faces_map, hands=hands_map))

        composite_scores: dict[str, float] = {}
        with self._lock:
            rules_snapshot = list(self._rules)
        for rule in rules_snapshot:
            req = tuple(m.lower() for m in rule.required_modalities)
            if any(m not in aligned or not aligned[m].result.detected for m in req):
                continue
            score = float(rule.predicate(aligned, spatial))
            if is_finite_number(score) and score >= rule.min_confidence:
                composite_scores[rule.name] = max(0.0, min(1.0, score))

        combined_scores = {**normalized_late, **composite_scores}
        labels = tuple(
            lbl
            for lbl, _ in sorted(combined_scores.items(), key=lambda kv: kv[1], reverse=True)
        )
        missing = tuple(m for m in self.expected_modalities if m not in aligned)
        diag = FusionDiagnostics(
            reference_timestamp=ref,
            tolerance_ms=self.tolerance_ms,
            contributing_modalities=tuple(sorted(aligned.keys())),
            missing_modalities=missing,
            rejected_modalities=MappingProxyType(rejected),
            modality_timestamps=MappingProxyType(modality_timestamps),
            calibrated_confidences=MappingProxyType(calibrated_confs),
            spatial_relations=MappingProxyType(spatial),
        )
        return MultimodalFusionResult(
            labels=labels,
            confidences=MappingProxyType(combined_scores),
            early_features=MappingProxyType(early_features),
            person_groups=groups,
            diagnostics=diag,
        )


__all__ = [
    "CompositeGestureRule",
    "FusionDiagnostics",
    "ModalityConfidenceCalibrator",
    "ModalityObservation",
    "MultimodalFusionEngine",
    "MultimodalFusionResult",
    "evaluate_spatial_relations",
]
