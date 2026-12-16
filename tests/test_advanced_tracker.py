"""Tests for Phase 06 — Kalman Motion, Hungarian Assignment, Time-Based Expiry & Person Grouping."""

from __future__ import annotations

import math
import pytest

from gestures.core.advanced_tracker import (
    AdvancedTracker,
    PersonAssociator,
    TrackLifecycleState,
    evaluate_track_continuity,
    linear_sum_assignment_min_cost,
)


def test_hungarian_global_assignment_optimality():
    from gestures.core.protocols import TrackerProtocol

    assert isinstance(AdvancedTracker(), TrackerProtocol)
    cost = [
        [10.0, 2.0, 9.0],
        [3.0, 12.0, 5.0],
        [8.0, 6.0, 1.0],
    ]
    pairs = linear_sum_assignment_min_cost(cost)
    assert pairs == [(0, 1), (1, 0), (2, 2)]


def test_crossing_trajectories_and_occlusion_prediction():
    tracker = AdvancedTracker(max_distance=0.4, max_lost_seconds=0.5, min_hits=2)

    # Frame 1 & 2: two objects moving in opposite X directions
    t1 = tracker.update_tracks([(0.1, 0.5, 0.0), (0.9, 0.5, 0.0)], timestamp=0.0)
    assert all(t.state == TrackLifecycleState.TENTATIVE for t in t1)

    t2 = tracker.update_tracks([(0.3, 0.5, 0.0), (0.7, 0.5, 0.0)], timestamp=0.1)
    assert len(t2) == 2
    assert all(t.state == TrackLifecycleState.CONFIRMED for t in t2)
    id_left_to_right = t2[0].track_id
    id_right_to_left = t2[1].track_id

    # Frame 3: short occlusion on both tracks (0 dets) -> predicted forward while LOST
    t3 = tracker.update_tracks([], timestamp=0.2)
    assert len(t3) == 2
    assert all(t.state == TrackLifecycleState.LOST and not t.observed for t in t3)

    # Frame 4: re-emerge after crossing -> Kalman + Hungarian preserves identity
    t4 = tracker.update_tracks([(0.7, 0.5, 0.0), (0.3, 0.5, 0.0)], timestamp=0.3)
    by_x = {round(t.position[0], 1): t.track_id for t in t4 if t.observed}
    assert by_x[0.7] == id_left_to_right
    assert by_x[0.3] == id_right_to_left
    assert tracker.diagnostics.fragmentations == 2


def test_time_based_expiry_independent_of_frame_count():
    tracker = AdvancedTracker(max_distance=0.3, max_lost_seconds=0.25, min_hits=1)
    tracker.update_tracks([(0.5, 0.5, 0.0)], timestamp=10.0)
    # 0.10s gap -> still alive
    still_there = tracker.update_tracks([], timestamp=10.10)
    assert len(still_there) == 1
    # 0.30s total since last_seen -> expired by elapsed timestamp
    expired = tracker.update_tracks([], timestamp=10.30)
    assert expired == []


def test_invalid_inputs_label_resilience_and_person_associator():
    tracker = AdvancedTracker(max_distance=0.4, min_hits=1)
    # Handedness flips from "Left" to "Right" must not break spatial track identity
    s1 = tracker.update_tracks(
        [(0.2, 0.2, 0.0), (math.nan, 0.1, 0.0)],
        timestamp=0.0,
        labels=["Left", "Right"],
        confidences=[0.9, 0.2],
    )
    assert len(s1) == 1
    tid = s1[0].track_id

    s2 = tracker.update_tracks([(0.22, 0.2, 0.0)], timestamp=0.1, labels=["Right"])
    assert s2[0].track_id == tid

    switches, frags = evaluate_track_continuity([1, 1, 1, 1], [10, None, 10, 11])
    assert switches == 1 and frags == 1

    associator = PersonAssociator(max_distance=0.3)
    groups = associator.associate(
        poses={1: (0.2, 0.5, 0.0), 2: (0.8, 0.5, 0.0)},
        faces={11: (0.21, 0.45, 0.0)},
        hands={21: (0.25, 0.52, 0.0), 22: (0.82, 0.55, 0.0), 99: (0.5, 0.9, 0.0)},
    )
    assert len(groups) == 3  # 2 anchored persons + 1 unresolved stray hand
    assert groups[0].face_track_id == 11 and groups[0].hand_track_ids == (21,)
    assert groups[1].face_track_id is None and groups[1].hand_track_ids == (22,)
