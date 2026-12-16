"""Tests for Phase 07 — Pack Manifests, Lazy Discovery, Dynamic/Interaction Packs & Conformance."""

from __future__ import annotations

import math
import pytest

from gestures.core.types import Landmark
from gestures.gesture.feature_extractor import Features
from gestures.packs import interaction
from gestures.packs.discovery import create_default_pack_registry
from gestures.packs.hand import dynamic, static
from gestures.packs.manifest import PackManifest, validate_pack_conformance
from gestures.temporal.buffer import FeatureFrame


def _make_21_landmarks() -> list[Landmark]:
    # Minimal neutral 21-landmark hand shape
    pts = [Landmark(0.5, 0.8, 0.0) for _ in range(21)]
    pts[0] = Landmark(0.5, 0.9, 0.0)   # wrist
    pts[4] = Landmark(0.35, 0.7, 0.0)  # thumb tip
    pts[6] = Landmark(0.5, 0.55, 0.0)  # index pip
    pts[8] = Landmark(0.5, 0.3, 0.0)   # index tip
    return pts


def test_pack_manifest_validation_and_lazy_discovery():
    reg = create_default_pack_registry()
    available = reg.available()
    assert {"static", "numbers", "asl", "mudras", "two_hand", "dynamic", "interaction", "face", "pose"}.issubset(available)

    m = reg.get_manifest("asl")
    assert m.task == "hand"
    assert "not full ASL" in m.limitations
    loaded_static = reg.load("static")
    assert loaded_static is static.pack

    with pytest.raises(ValueError):
        PackManifest(name="", task="hand")


def test_dynamic_hand_pack_rules():
    # Circle CW trajectory around (0.5, 0.5)
    circle_seq = []
    for k in range(10):
        ang = (2.0 * math.pi * k) / 9.0
        feats = Features(positions={"wrist": (0.5 + 0.1 * math.cos(ang), 0.5 + 0.1 * math.sin(ang), 0.0)})
        circle_seq.append(FeatureFrame(features=feats, timestamp=k * 0.05))
    assert dynamic.pack.classify_sequence(circle_seq) == "CIRCLE_CW"

    # Upward flick
    flick_seq = [
        FeatureFrame(Features(positions={"wrist": (0.5, 0.8, 0.0)}, velocities={"wrist_velocity_y": 0.0}), timestamp=0.0),
        FeatureFrame(Features(positions={"wrist": (0.5, 0.65, 0.0)}, velocities={"wrist_velocity_y": -0.6}), timestamp=0.1),
        FeatureFrame(Features(positions={"wrist": (0.5, 0.5, 0.0)}, velocities={"wrist_velocity_y": -0.8}), timestamp=0.2),
    ]
    assert dynamic.pack.classify_sequence(flick_seq) == "FLICK_UP"


def test_interaction_pack_and_conformance_report():
    lm_select = _make_21_landmarks()
    lm_select[4] = Landmark(0.5, 0.3, 0.0)
    lm_select[8] = Landmark(0.51, 0.31, 0.0)
    select_fs = [True, False, True, True, True]

    lm_drag = list(lm_select)
    drag_fs = [False, False, False, False, False]

    lm_scroll_up = _make_21_landmarks()
    scroll_fs = [False, True, False, False, False]

    lm_negative = _make_21_landmarks()
    lm_negative[8] = Landmark(0.5, 0.55, 0.0)
    neg_fs = [False, False, False, False, False]

    report = validate_pack_conformance(
        interaction.pack,
        positive_samples=[
            ("SELECT_TAP", lm_select, select_fs),
            ("DRAG_PINCH", lm_drag, drag_fs),
            ("SCROLL_UP", lm_scroll_up, scroll_fs),
        ],
        negative_samples=[(lm_negative, neg_fs)],
    )
    assert report.passed is True
    assert report.positive_matched == 3
    assert report.false_positives == 0
    assert interaction.manifest.validate() is None
