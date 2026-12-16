"""Kalman-predicted, globally assigned multi-object tracker and person associator."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
import math

import numpy as np

from gestures.core.geometry import Vec3, is_finite_number


class TrackLifecycleState(Enum):
    """Lifecycle stage of a tracked object."""

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    REMOVED = "removed"


@dataclass(frozen=True, slots=True)
class TrackedObject:
    """Snapshot of one tracked object produced by :class:`AdvancedTracker`."""

    track_id: int
    position: Vec3
    velocity: Vec3
    state: TrackLifecycleState
    observed: bool
    age: int
    hits: int
    lost_frames: int
    last_seen: float
    confidence: float = 1.0
    label: str | None = None
    scale: float | None = None
    history: tuple[Vec3, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class TrackerDiagnostics:
    """Summary evaluation metrics exposed by :class:`AdvancedTracker`."""

    total_created: int
    active_count: int
    confirmed_count: int
    lost_count: int
    id_switches: int
    fragmentations: int


def linear_sum_assignment_min_cost(cost_matrix: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Solve rectangular minimum-cost assignment (Jonker-Volgenant / Hungarian O(N^3)).

    Returns matched ``(row_idx, col_idx)`` pairs sorted by ``row_idx``.
    """
    n_rows = len(cost_matrix)
    if n_rows == 0:
        return []
    first_row = cost_matrix[0]
    if isinstance(first_row, (str, bytes)) or not hasattr(first_row, "__len__"):
        raise ValueError("cost_matrix must be a 2D sequence of rows.")
    n_cols = len(first_row)
    if n_cols == 0:
        return []
    if any(isinstance(row, (str, bytes)) or not hasattr(row, "__len__") or len(row) != n_cols for row in cost_matrix):
        raise ValueError("cost_matrix rows must have uniform length.")

    transposed = n_rows > n_cols
    mat = np.asarray(cost_matrix, dtype=np.float64)
    if transposed:
        mat = mat.T
        n_rows, n_cols = mat.shape

    # Standard O(n^2 * m) shortest-augmenting-path Hungarian algorithm (1-indexed).
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, math.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        row_vals = mat[i - 1]
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            u_i0 = u[i0]
            row_i0 = mat[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            if not math.isfinite(delta):
                break
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        if p[j0] == 0:
            while True:
                j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
                if j0 == 0:
                    break
        _ = row_vals

    pairs: list[tuple[int, int]] = []
    for col in range(1, n_cols + 1):
        row = int(p[col])
        if row > 0:
            r, c = row - 1, col - 1
            pairs.append((c, r) if transposed else (r, c))
    pairs.sort(key=lambda pair: pair[0])
    return pairs


def evaluate_track_continuity(
    ground_truth_ids: Sequence[int | None],
    predicted_ids: Sequence[int | None],
) -> tuple[int, int]:
    """Compute ``(id_switches, fragmentations)`` for one tracked target over time."""
    if len(ground_truth_ids) != len(predicted_ids):
        raise ValueError("ground_truth_ids and predicted_ids must have equal length.")
    last_gt_to_pred: dict[int, int] = {}
    id_switches = 0
    fragmentations = 0
    was_tracked: dict[int, bool] = {}

    for gt, pred in zip(ground_truth_ids, predicted_ids):
        if gt is None:
            continue
        if pred is None:
            if was_tracked.get(gt, False):
                fragmentations += 1
                was_tracked[gt] = False
            continue
        prev_pred = last_gt_to_pred.get(gt)
        if prev_pred is not None and prev_pred != pred:
            id_switches += 1
        last_gt_to_pred[gt] = pred
        was_tracked[gt] = True

    return (id_switches, fragmentations)


class KalmanMotion3D:
    """Constant-velocity 3D Kalman filter for ``[x, y, z, vx, vy, vz]`` state."""

    def __init__(
        self,
        initial_position: Vec3,
        *,
        process_noise: float = 0.05,
        measurement_noise: float = 0.01,
    ) -> None:
        self.state = np.array(
            [
                float(initial_position[0]),
                float(initial_position[1]),
                float(initial_position[2]),
                0.0,
                0.0,
                0.0,
            ],
            dtype=np.float64,
        )
        self.covariance = np.diag([0.05, 0.05, 0.05, 50.0, 50.0, 50.0])
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)
        self._h = np.zeros((3, 6), dtype=np.float64)
        self._h[0, 0] = self._h[1, 1] = self._h[2, 2] = 1.0
        self._r = np.eye(3, dtype=np.float64) * self.measurement_noise

    def predict(self, dt: float) -> Vec3:
        """Advance state by ``dt > 0`` seconds and return predicted ``(x, y, z)``."""
        step = max(float(dt), 1e-4)
        f = np.eye(6, dtype=np.float64)
        f[0, 3] = f[1, 4] = f[2, 5] = step

        q_pos = 0.25 * (step ** 4) * self.process_noise
        q_cross = 0.5 * (step ** 3) * self.process_noise
        q_vel = (step ** 2) * self.process_noise
        q = np.zeros((6, 6), dtype=np.float64)
        for axis in range(3):
            q[axis, axis] = q_pos
            q[axis, axis + 3] = q_cross
            q[axis + 3, axis] = q_cross
            q[axis + 3, axis + 3] = q_vel

        self.state = f @ self.state
        self.covariance = f @ self.covariance @ f.T + q
        return (float(self.state[0]), float(self.state[1]), float(self.state[2]))

    def update(self, measurement: Vec3) -> Vec3:
        """Assimilate observed ``(x, y, z)`` position and return posterior position."""
        z = np.array(
            [float(measurement[0]), float(measurement[1]), float(measurement[2])],
            dtype=np.float64,
        )
        y = z - (self._h @ self.state)
        s = self._h @ self.covariance @ self._h.T + self._r
        k = self.covariance @ self._h.T @ np.linalg.inv(s)
        self.state = self.state + (k @ y)
        identity = np.eye(6, dtype=np.float64)
        self.covariance = (identity - k @ self._h) @ self.covariance
        return self.position

    @property
    def position(self) -> Vec3:
        return (float(self.state[0]), float(self.state[1]), float(self.state[2]))

    @property
    def velocity(self) -> Vec3:
        return (float(self.state[3]), float(self.state[4]), float(self.state[5]))


@dataclass
class _TrackSlot:
    track_id: int
    kalman: KalmanMotion3D
    last_seen: float
    created_at: float
    state: TrackLifecycleState = TrackLifecycleState.TENTATIVE
    observed: bool = True
    age: int = 1
    hits: int = 1
    lost_frames: int = 0
    confidence: float = 1.0
    label: str | None = None
    scale: float | None = None
    history: deque[Vec3] = field(default_factory=lambda: deque(maxlen=64))
    was_lost_before: bool = False


class AdvancedTracker:
    """Kalman-predicted global-assignment multi-object tracker implementing ``TrackerProtocol``."""

    def __init__(
        self,
        *,
        max_distance: float = 0.35,
        max_lost_seconds: float = 1.0,
        max_disappeared: int | None = None,
        min_hits: int = 2,
        default_dt: float = 1.0 / 30.0,
        scale_weight: float = 0.2,
        label_mismatch_penalty: float = 0.08,
        process_noise: float = 0.05,
        measurement_noise: float = 0.01,
        history_size: int = 64,
    ) -> None:
        if not is_finite_number(max_distance) or float(max_distance) <= 0.0:
            raise ValueError("max_distance must be finite and positive.")
        if not is_finite_number(max_lost_seconds) or float(max_lost_seconds) < 0.0:
            raise ValueError("max_lost_seconds must be finite and non-negative.")
        if isinstance(min_hits, bool) or min_hits < 1:
            raise ValueError("min_hits must be >= 1.")
        if not is_finite_number(default_dt) or float(default_dt) <= 0.0:
            raise ValueError("default_dt must be finite and positive.")

        self.max_distance = float(max_distance)
        self.max_lost_seconds = float(max_lost_seconds)
        self.max_disappeared = max_disappeared
        self.min_hits = min_hits
        self.default_dt = float(default_dt)
        self.scale_weight = float(scale_weight)
        self.label_mismatch_penalty = float(label_mismatch_penalty)
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)
        self.history_size = max(1, int(history_size))

        self._next_id = 1
        self._tracks: dict[int, _TrackSlot] = {}
        self._last_timestamp: float | None = None
        self._id_switches = 0
        self._fragmentations = 0

    def update(self, current_centroids: Sequence[Vec3]) -> list[int]:
        """TrackerProtocol entry point assigning deterministic track IDs."""
        ts = self.default_dt if self._last_timestamp is None else self._last_timestamp + self.default_dt
        tracks = self.update_tracks(current_centroids, timestamp=ts)
        observed_only = [t.track_id for t in tracks if t.observed]
        return observed_only

    def update_tracks(
        self,
        current_centroids: Sequence[Vec3],
        *,
        timestamp: float | None = None,
        confidences: Sequence[float] | None = None,
        labels: Sequence[str | None] | None = None,
        scales: Sequence[float | None] | None = None,
    ) -> list[TrackedObject]:
        """Update Kalman states, run Hungarian matching, and return active track snapshots."""
        now = (
            (0.0 if self._last_timestamp is None else self._last_timestamp + self.default_dt)
            if timestamp is None
            else float(timestamp)
        )
        if not is_finite_number(now):
            raise ValueError("timestamp must be finite.")
        dt = (
            self.default_dt
            if self._last_timestamp is None or now <= self._last_timestamp
            else now - self._last_timestamp
        )
        self._last_timestamp = now

        # Filter out invalid/non-finite detections safely while retaining index alignment.
        valid_indices: list[int] = []
        valid_centroids: list[Vec3] = []
        for idx, c in enumerate(current_centroids):
            if len(c) == 3 and all(is_finite_number(v) for v in c):
                valid_indices.append(idx)
                valid_centroids.append((float(c[0]), float(c[1]), float(c[2])))

        # 1. Predict all existing tracks forward by dt
        track_ids = list(self._tracks.keys())
        for tid in track_ids:
            slot = self._tracks[tid]
            slot.kalman.predict(dt)
            slot.age += 1
            slot.observed = False

        matched_track_by_det: dict[int, int] = {}
        matched_tracks: set[int] = set()

        # 2. Global minimum-cost Hungarian assignment
        if track_ids and valid_centroids:
            cost_matrix: list[list[float]] = []
            unmatchable_cost = 1e6
            for tid in track_ids:
                slot = self._tracks[tid]
                pred_pos = slot.kalman.position
                row: list[float] = []
                for det_pos_idx, det in enumerate(valid_centroids):
                    raw_i = valid_indices[det_pos_idx]
                    dist = math.sqrt(
                        (det[0] - pred_pos[0]) ** 2
                        + (det[1] - pred_pos[1]) ** 2
                        + (det[2] - pred_pos[2]) ** 2
                    )
                    if dist > self.max_distance:
                        row.append(unmatchable_cost)
                        continue
                    cost = dist
                    if scales is not None and slot.scale is not None and scales[raw_i] is not None:
                        s_val = float(scales[raw_i])  # type: ignore[arg-type]
                        cost += self.scale_weight * abs(s_val - slot.scale)
                    if labels is not None and slot.label is not None and labels[raw_i] is not None:
                        if labels[raw_i] != slot.label:
                            cost += self.label_mismatch_penalty
                    row.append(cost)
                cost_matrix.append(row)

            for r_idx, c_idx in linear_sum_assignment_min_cost(cost_matrix):
                if cost_matrix[r_idx][c_idx] >= 1e5:
                    continue
                tid = track_ids[r_idx]
                matched_track_by_det[c_idx] = tid
                matched_tracks.add(tid)

        # 3. Update matched tracks and register unmatched detections
        detection_order_snapshots: list[TrackedObject] = []
        for det_pos_idx, det in enumerate(valid_centroids):
            raw_i = valid_indices[det_pos_idx]
            conf = (
                float(confidences[raw_i])
                if confidences is not None and is_finite_number(confidences[raw_i])
                else 1.0
            )
            lbl = labels[raw_i] if labels is not None else None
            raw_scale = scales[raw_i] if scales is not None else None
            scl = (
                float(raw_scale)
                if raw_scale is not None and is_finite_number(raw_scale)
                else None
            )

            matched_tid = matched_track_by_det.get(det_pos_idx)
            if matched_tid is not None:
                slot = self._tracks[matched_tid]
                pos = slot.kalman.update(det)
                slot.last_seen = now
                slot.observed = True
                slot.hits += 1
                slot.lost_frames = 0
                slot.confidence = conf
                if lbl is not None:
                    slot.label = lbl
                if scl is not None:
                    slot.scale = scl
                slot.history.append(pos)
                if slot.state == TrackLifecycleState.LOST:
                    self._fragmentations += 1
                if slot.hits >= self.min_hits or slot.state == TrackLifecycleState.LOST:
                    slot.state = TrackLifecycleState.CONFIRMED
            else:
                tid = self._next_id
                self._next_id += 1
                km = KalmanMotion3D(
                    det,
                    process_noise=self.process_noise,
                    measurement_noise=self.measurement_noise,
                )
                init_state = (
                    TrackLifecycleState.CONFIRMED
                    if self.min_hits == 1
                    else TrackLifecycleState.TENTATIVE
                )
                hist: deque[Vec3] = deque(maxlen=self.history_size)
                hist.append(det)
                slot = _TrackSlot(
                    track_id=tid,
                    kalman=km,
                    last_seen=now,
                    created_at=now,
                    state=init_state,
                    observed=True,
                    age=1,
                    hits=1,
                    lost_frames=0,
                    confidence=conf,
                    label=lbl,
                    scale=scl,
                    history=hist,
                )
                self._tracks[tid] = slot
            detection_order_snapshots.append(self._snapshot(slot))

        # 4. Handle unmatched (occluded/expired) tracks
        unmatched_snapshots: list[TrackedObject] = []
        for tid in list(self._tracks.keys()):
            if tid in matched_tracks:
                continue
            slot = self._tracks[tid]
            if slot.observed:
                continue
            slot.lost_frames += 1
            slot.state = TrackLifecycleState.LOST
            elapsed_lost = now - slot.last_seen
            expired_by_time = elapsed_lost > self.max_lost_seconds
            expired_by_frames = (
                self.max_disappeared is not None and slot.lost_frames >= self.max_disappeared
            )
            if expired_by_time or expired_by_frames:
                del self._tracks[tid]
                continue
            slot.history.append(slot.kalman.position)
            unmatched_snapshots.append(self._snapshot(slot))

        return detection_order_snapshots + unmatched_snapshots

    @staticmethod
    def _snapshot(slot: _TrackSlot) -> TrackedObject:
        return TrackedObject(
            track_id=slot.track_id,
            position=slot.kalman.position,
            velocity=slot.kalman.velocity,
            state=slot.state,
            observed=slot.observed,
            age=slot.age,
            hits=slot.hits,
            lost_frames=slot.lost_frames,
            last_seen=slot.last_seen,
            confidence=slot.confidence,
            label=slot.label,
            scale=slot.scale,
            history=tuple(slot.history),
        )

    @property
    def objects(self) -> dict[int, Vec3]:
        """Mapping of active ``track_id`` to current 3D position (``TrackerProtocol``)."""
        return {tid: slot.kalman.position for tid, slot in self._tracks.items()}

    def get_track(self, track_id: int) -> TrackedObject | None:
        """Return current snapshot for ``track_id``, or ``None`` if absent."""
        slot = self._tracks.get(track_id)
        return self._snapshot(slot) if slot is not None else None

    @property
    def diagnostics(self) -> TrackerDiagnostics:
        """Current tracker continuity and lifecycle diagnostics."""
        confirmed = sum(
            1 for s in self._tracks.values() if s.state == TrackLifecycleState.CONFIRMED
        )
        lost = sum(1 for s in self._tracks.values() if s.state == TrackLifecycleState.LOST)
        return TrackerDiagnostics(
            total_created=self._next_id - 1,
            active_count=len(self._tracks),
            confirmed_count=confirmed,
            lost_count=lost,
            id_switches=self._id_switches,
            fragmentations=self._fragmentations,
        )

    def reset(self) -> None:
        """Reset all tracked objects and counters."""
        self._tracks.clear()
        self._next_id = 1
        self._last_timestamp = None
        self._id_switches = 0
        self._fragmentations = 0


@dataclass(frozen=True, slots=True)
class PersonGroup:
    """Probabilistic grouping of face, pose, and hand tracks belonging to one person."""

    person_id: int
    pose_track_id: int | None = None
    face_track_id: int | None = None
    hand_track_ids: tuple[int, ...] = ()
    anchor: Vec3 = (0.0, 0.0, 0.0)
    confidence: float = 1.0


class PersonAssociator:
    """Associate hand, face, and pose track centroids into multi-person hypotheses."""

    def __init__(self, *, max_distance: float = 0.45) -> None:
        if not is_finite_number(max_distance) or float(max_distance) <= 0.0:
            raise ValueError("max_distance must be finite and positive.")
        self.max_distance = float(max_distance)

    def associate(
        self,
        *,
        poses: dict[int, Vec3] | None = None,
        faces: dict[int, Vec3] | None = None,
        hands: dict[int, Vec3] | None = None,
    ) -> list[PersonGroup]:
        """Group modality tracks spatially around pose/face anchors (temporary IDs only)."""
        poses = dict(poses or {})
        faces = dict(faces or {})
        hands = dict(hands or {})

        groups: list[PersonGroup] = []
        used_faces: set[int] = set()
        used_hands: set[int] = set()
        next_person_id = 1

        # Prefer pose anchors, then unattached faces.
        anchors: list[tuple[int | None, int | None, Vec3]] = []
        for pid, ppos in poses.items():
            best_face = None
            best_fdist = self.max_distance
            for fid, fpos in faces.items():
                if fid in used_faces:
                    continue
                d = math.dist(ppos[:2], fpos[:2])
                if d <= best_fdist:
                    best_fdist = d
                    best_face = fid
            if best_face is not None:
                used_faces.add(best_face)
            anchors.append((pid, best_face, ppos))

        for fid, fpos in faces.items():
            if fid not in used_faces:
                used_faces.add(fid)
                anchors.append((None, fid, fpos))

        hand_buckets: list[list[int]] = [[] for _ in anchors]
        for hid, hpos in hands.items():
            best_idx = -1
            best_dist = self.max_distance
            for idx, (_, _, apos) in enumerate(anchors):
                d = math.dist(apos[:2], hpos[:2])
                if d <= best_dist:
                    best_dist = d
                    best_idx = idx
            if best_idx >= 0:
                hand_buckets[best_idx].append(hid)
                used_hands.add(hid)

        for idx, (pose_id, face_id, apos) in enumerate(anchors):
            h_ids = tuple(sorted(hand_buckets[idx]))
            groups.append(
                PersonGroup(
                    person_id=next_person_id,
                    pose_track_id=pose_id,
                    face_track_id=face_id,
                    hand_track_ids=h_ids,
                    anchor=apos,
                    confidence=1.0 if (pose_id is not None or face_id is not None) else 0.5,
                )
            )
            next_person_id += 1

        # Leave completely unassociated hands as single-modality unresolved groups.
        for hid, hpos in hands.items():
            if hid not in used_hands:
                groups.append(
                    PersonGroup(
                        person_id=next_person_id,
                        pose_track_id=None,
                        face_track_id=None,
                        hand_track_ids=(hid,),
                        anchor=hpos,
                        confidence=0.5,
                    )
                )
                next_person_id += 1

        return groups


__all__ = [
    "AdvancedTracker",
    "KalmanMotion3D",
    "PersonAssociator",
    "PersonGroup",
    "TrackLifecycleState",
    "TrackedObject",
    "TrackerDiagnostics",
    "evaluate_track_continuity",
    "linear_sum_assignment_min_cost",
]
