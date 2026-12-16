"""Tests for Phase 18 — Diagnostics Overlays, Non-Mutation, SVG & 3D Projection."""

from __future__ import annotations

import numpy as np

from gestures.core.advanced_tracker import TrackLifecycleState, TrackedObject
from gestures.core.geometry import HAND_TOPOLOGY
from gestures.core.orchestrator import OrchestratedEvent, OrchestratedState
from gestures.core.types import Landmark
from gestures.drawing import (
    DiagnosticsRenderer,
    OverlayVisibility,
    draw_world_landmarks_3d_projection,
    export_annotated_image,
    render_skeleton_svg,
)
from gestures.pipeline.engine import LatencySummary


def test_diagnostics_renderer_overlays_non_mutation_and_export(tmp_path):
    base = np.zeros((160, 240, 3), dtype=np.uint8)
    original_copy = base.copy()

    tracks = [
        TrackedObject(
            track_id=3,
            position=(0.5, 0.5, 0.0),
            velocity=(0.1, 0.0, 0.0),
            state=TrackLifecycleState.CONFIRMED,
            observed=True,
            age=10,
            hits=10,
            lost_frames=0,
            last_seen=1.0,
            history=((0.3, 0.5, 0.0), (0.4, 0.5, 0.0), (0.5, 0.5, 0.0)),
        )
    ]
    events = [
        OrchestratedEvent(
            event_id=1,
            gesture_id="PINCH",
            track_id=3,
            source_id="cam_0",
            state=OrchestratedState.HELD,
            timestamp=1.0,
            duration=0.45,
            confidence=0.92,
            reason="hold_elapsed",
        )
    ]
    lat = LatencySummary("total", 10, 5.0, 4.8, 6.1, 7.0, 200.0)

    renderer = DiagnosticsRenderer(OverlayVisibility(show_landmarks=True, show_tracks=True, show_gestures=True, show_diagnostics=True))
    rendered = renderer.render(
        base,
        tracks=tracks,
        events=events,
        source_id="cam_0",
        frame_id=5,
        timestamp=1.25,
        latency_summary=lat,
        copy=True,
    )

    assert np.array_equal(base, original_copy)
    assert rendered.shape == base.shape
    assert rendered.sum() > 0

    exported = export_annotated_image(rendered, tmp_path / "out.png")
    assert exported.exists()


def test_headless_svg_and_3d_wireframe_projection():
    lms = [Landmark(0.1 + 0.03 * i, 0.2 + 0.02 * i, -0.01 * i) for i in range(21)]
    svg = render_skeleton_svg(lms, HAND_TOPOLOGY, width=300, height=200)
    assert "<svg" in svg and "<line" in svg and "<circle" in svg

    img3d = draw_world_landmarks_3d_projection(lms, HAND_TOPOLOGY, width=160, height=160)
    assert img3d.shape == (160, 160, 3)
    assert img3d.sum() > 0
