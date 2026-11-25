"""Synthetic tracking tests for disappearance and centroid crossings."""

from gestures.core.tracker import Tracker


def test_track_id_survives_temporary_detection_loss_and_expires_at_limit():
    tracker = Tracker(max_distance=0.2, max_disappeared=2)
    original_id = tracker.update([(0.25, 0.5, 0.0)])[0]

    assert tracker.update([]) == []
    assert tracker.update([(0.3, 0.5, 0.0)]) == [original_id]

    tracker.update([])
    tracker.update([])
    replacement_id = tracker.update([(0.3, 0.5, 0.0)])[0]

    assert replacement_id != original_id


def test_nearest_centroid_matching_can_swap_identity_when_objects_cross():
    tracker = Tracker(max_distance=1.0)
    initial_ids = tracker.update([(0.3, 0.5, 0.0), (0.7, 0.5, 0.0)])

    crossed_ids = tracker.update([(0.65, 0.5, 0.0), (0.35, 0.5, 0.0)])

    assert crossed_ids == initial_ids[::-1]
