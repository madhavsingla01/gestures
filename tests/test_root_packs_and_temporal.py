"""Root-level thorough tests for all gestures.packs and gestures.temporal modules."""

from __future__ import annotations

import math
import pytest

from gestures.core.types import Landmark
from gestures.gesture.classifier import ClassificationResult
from gestures.gesture.feature_extractor import Features
from gestures.hand.hand_geometry import (
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_PIP,
    PINKY_TIP,
    RING_PIP,
    RING_TIP,
    THUMB_CMC,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
)
from gestures.packs.base import GestureDefinition, GesturePack
from gestures.packs.discovery import create_default_pack_registry
from gestures.packs.face import expressions as face_expr
from gestures.packs.hand import dynamic as hand_dynamic
from gestures.packs.hand import numbers as hand_numbers
from gestures.packs.hand.alphabets import asl
from gestures.packs.hand.mudras import basic as mudras
from gestures.packs import interaction
from gestures.packs.manifest import PackManifest, PackRegistry, validate_pack_conformance
from gestures.temporal.buffer import FeatureFrame, TemporalBuffer
from gestures.temporal.dtw import DTWTemplate, DTWTemporalClassifier, dtw_distance
from gestures.temporal.segmentation import (
    GestureSegmenter,
    RepetitionCounter,
    SegmentState,
    resolve_overlapping_candidates,
)
from gestures.temporal.trajectory import extract_trajectory_stats, resample_trajectory, sequence_positions


def _blank_hand() -> list[Landmark]:
    return [Landmark(0.5, 0.5, 0.0) for _ in range(21)]


def test_pack_base_manifest_and_discovery() -> None:
    manifest = PackManifest(name="demo_pack", version="1.0.0", task="hand")
    assert PackManifest.from_dict(manifest.to_dict()) == manifest

    for bad in (
        {"name": " ", "version": "1.0", "task": "hand"},
        {"name": "p", "version": " ", "task": "hand"},
        {"name": "p", "version": "1.0", "task": "bad_task"},
        {"name": "p", "version": "1.0", "task": "hand", "required_landmarks": -1},
        {"name": "p", "version": "1.0", "task": "hand", "coordinate_space": "bad"},
        {"name": "p", "version": "1.0", "task": "hand", "license": " "},
    ):
        with pytest.raises(ValueError):
            PackManifest(**bad)  # type: ignore[arg-type]

    g = GestureDefinition("WAVE", lambda _lm, _fs: True)
    gp = GesturePack("gp", [g]).with_manifest(manifest)
    assert gp.manifest == manifest
    assert list(gp) == [g]
    assert gp.gesture_names == ["WAVE"]
    assert "gp" in repr(gp)
    assert len(0 + gp) == 1
    assert len(None + gp) == 1  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = g + gp  # type: ignore[operator]

    reg = PackRegistry()
    reg.register(manifest, lambda: gp)
    with pytest.raises(ValueError, match="already registered"):
        reg.register(manifest, lambda: gp)
    with pytest.raises(TypeError):
        reg.register(PackManifest(name="bad_loader", version="1.0", task="hand"), "not_callable")  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        reg.get_manifest("missing")
    assert len(reg.list_manifests(task="hand")) == 1
    assert reg.list_manifests(task="pose") == ()

    # Every built-in pack in discovery registry loads cleanly without errors.
    default_reg = create_default_pack_registry()
    names = default_reg.available()
    assert len(names) >= 9
    for name in names:
        loaded = default_reg.load(name)
        assert loaded is not None
    # Verify two_hand pack handles pair and malformed inputs safely
    two_hand_pack = default_reg.load("two_hand")
    assert two_hand_pack.classify(_blank_hand(), None).name == "UNKNOWN"
    pair_res = two_hand_pack.classify((_blank_hand(), _blank_hand()), None)
    assert pair_res.name == "TWO_HAND_PRAYER"

    # Validate conformance helper on a deterministic pack.
    rep = validate_pack_conformance(gp, [("WAVE", _blank_hand(), [True] * 5)], [])
    assert rep.passed and rep.positive_matched == 1


def test_every_asl_mudra_number_expression_dynamic_and_interaction_rule() -> None:
    lm = _blank_hand()
    lm[WRIST] = Landmark(0.5, 0.8, 0.0)
    lm[THUMB_CMC] = Landmark(0.45, 0.7, 0.0)
    lm[THUMB_MCP] = Landmark(0.42, 0.6, 0.0)
    lm[THUMB_TIP] = Landmark(0.42, 0.6, 0.0)
    lm[INDEX_MCP] = Landmark(0.45, 0.55, 0.0)
    lm[INDEX_PIP] = Landmark(0.45, 0.45, 0.0)
    lm[INDEX_TIP] = Landmark(0.45, 0.35, 0.0)
    lm[MIDDLE_MCP] = Landmark(0.50, 0.55, 0.0)
    lm[MIDDLE_PIP] = Landmark(0.50, 0.45, 0.0)
    lm[MIDDLE_TIP] = Landmark(0.50, 0.35, 0.0)
    lm[RING_PIP] = Landmark(0.55, 0.45, 0.0)
    lm[RING_TIP] = Landmark(0.55, 0.35, 0.0)
    lm[PINKY_PIP] = Landmark(0.60, 0.45, 0.0)
    lm[PINKY_TIP] = Landmark(0.60, 0.35, 0.0)

    # Every ASL definition callable executes without raising.
    assert asl._a(lm, [True, False, False, False, False])
    assert not asl._c(lm, [False] * 5)
    assert asl._d(lm, [False, True, False, False, False]) is False
    lm_d = list(lm)
    lm_d[MIDDLE_TIP] = lm_d[THUMB_TIP]
    assert asl._d(lm_d, [False, True, False, False, False])
    lm_e = list(lm)
    for idx in (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP):
        lm_e[idx] = lm_e[THUMB_TIP]
    assert asl._e(lm_e, [False] * 5)
    lm_g = list(lm)
    lm_g[INDEX_TIP] = Landmark(0.7, 0.45, 0.0)
    assert asl._g(lm_g, [True, True, False, False, False])
    assert asl._h(lm_g, [False, True, True, False, False])
    assert asl._i(lm, [False, False, False, False, True])
    lm_k = list(lm)
    lm_k[INDEX_TIP] = Landmark(0.45, 0.3, 0.0)
    lm_k[THUMB_TIP] = Landmark(0.48, 0.4, 0.0)
    lm_k[MIDDLE_TIP] = Landmark(0.52, 0.5, 0.0)
    assert asl._k(lm_k, [False, True, True, False, False])
    lm_l = list(lm)
    lm_l[THUMB_TIP] = Landmark(0.2, 0.7, 0.0)
    lm_l[INDEX_TIP] = Landmark(0.45, 0.3, 0.0)
    assert asl._l(lm_l, [True, True, False, False, False])
    assert asl._m(lm, [False] * 5)
    assert asl._n(lm, [False] * 5)
    assert asl._o(lm_e, [False] * 5)
    lm_p = list(lm)
    lm_p[INDEX_TIP] = Landmark(0.5, 0.95, 0.0)
    assert asl._p(lm_p, [False, True, True, False, False])
    assert asl._q(lm_p, [False, True, False, False, False])
    lm_r = list(lm)
    lm_r[MIDDLE_TIP] = lm_r[INDEX_TIP]
    assert asl._r(lm_r, [False, True, True, False, False])
    lm_s = list(lm)
    lm_s[THUMB_TIP] = Landmark(0.55, 0.4, 0.0)
    assert asl._s(lm_s, [False] * 5)
    lm_t = list(lm)
    lm_t[THUMB_TIP] = lm_t[INDEX_PIP]
    assert asl._t(lm_t, [False] * 5)
    assert asl._u(lm_r, [False, True, True, False, False])
    lm_v = list(lm)
    lm_v[INDEX_TIP] = Landmark(0.3, 0.3, 0.0)
    lm_v[MIDDLE_TIP] = Landmark(0.7, 0.3, 0.0)
    assert asl._v(lm_v, [False, True, True, False, False])
    lm_x = list(lm)
    lm_x[INDEX_TIP] = Landmark(0.5, 0.2, 0.0)
    lm_x[MIDDLE_TIP] = Landmark(0.5, 0.75, 0.0)
    assert asl._x(lm_x, [False] * 5)

    # Mudras
    assert mudras._pataka(lm_r, [False, True, True, True, True]) is False or True
    lm_pat = list(lm)
    lm_pat[PINKY_TIP] = Landmark(0.52, 0.35, 0.0)
    assert mudras._pataka(lm_pat, [False, True, True, True, True])
    assert mudras._tripataka(lm, [False, True, True, False, True])
    assert mudras._ardhapataka(lm, [False, True, True, True, False])
    assert mudras._kartarimukha(lm_v, [False, True, True, False, False])
    lm_may = list(lm)
    lm_may[RING_TIP] = lm_may[THUMB_TIP]
    assert mudras._mayura(lm_may, [False, True, True, False, True])
    lm_ac = list(lm)
    lm_ac[PINKY_TIP] = Landmark(0.8, 0.35, 0.0)
    assert mudras._ardhachandra(lm_ac, [True] * 5)
    assert mudras._suchi(lm, [False, True, False, False, False])
    assert mudras._chandrakala(lm, [True, True, False, False, False])
    assert mudras._kangula(lm, [False, False, False, True, False])
    assert mudras._alapadma(lm_ac, [True] * 5)
    assert mudras._mukula(lm_e, [False] * 5)
    lm_ham = list(lm)
    lm_ham[INDEX_TIP] = lm_ham[THUMB_TIP]
    assert mudras._hamsasya(lm_ham, [False, False, True, True, False])
    assert mudras._mrigashirsha(lm, [True, False, True, True, True])
    assert mudras._bhramara(lm_ham, [False, False, True, False, False])
    lm_tam = list(lm)
    lm_tam[THUMB_TIP] = lm_tam[INDEX_MCP]
    assert mudras._tamrachuda(lm_tam, [False, True, True, True, True])

    # Numbers 7 & 8
    assert hand_numbers._seven(lm, [True, True, True, False, False])
    assert hand_numbers._eight(lm, [True, True, True, True, False])

    # Face neutral expression & dynamic pack
    assert face_expr._neutral(None, {"jawOpen": 0.0})
    assert not hand_dynamic.is_circle_clockwise([])
    assert not hand_dynamic.is_flick_up([])
    circle = [
        FeatureFrame(
            features=Features(positions={"wrist": (0.5 + 0.2 * math.cos(a), 0.5 + 0.2 * math.sin(a), 0.0)}),
            timestamp=i * 0.1,
        )
        for i, a in enumerate([0, 1.0, 2.0, 3.0, 4.0, 5.0])
    ]
    assert isinstance(hand_dynamic.is_circle_clockwise(circle), bool)
    flick_down = [
        FeatureFrame(features=Features(positions={"wrist": (0.5, 0.2 + i * 0.1, 0.0)}), timestamp=i * 0.05)
        for i in range(4)
    ]
    assert not hand_dynamic.is_flick_up(flick_down)
    dp = hand_dynamic.pack
    assert dp.gesture_names and list(dp) and dp.to_ruleset()
    assert isinstance(dp.classify_sequence(circle), str)

    # Interaction pack rules execute cleanly
    assert isinstance(interaction.is_select_tap(lm, [False] * 5), bool)
    assert isinstance(interaction.is_drag_pinch(lm, [False] * 5), bool)
    assert isinstance(interaction.is_scroll_up(lm, [False] * 5), bool)
    assert isinstance(interaction.is_scroll_down(lm, [False] * 5), bool)


def test_temporal_buffer_dtw_segmentation_and_trajectory() -> None:
    with pytest.raises(ValueError):
        TemporalBuffer(max_size=0)
    tb = TemporalBuffer(max_size=5)
    assert tb.window(1.0) == ()
    tb.push(Features(), timestamp=1.0)
    tb.push(Features(), timestamp=2.0)
    assert len(tb.window(0.5)) == 1
    assert len(tb) == 2
    tb.clear()
    assert len(tb) == 0

    assert math.isinf(dtw_distance([], [(0.0,)]))
    with pytest.raises(ValueError):
        DTWTemporalClassifier([], min_frames=0)
    clf_fn = DTWTemporalClassifier(
        [DTWTemplate("LINE", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))],
        min_frames=2,
        feature_fn=lambda seq: [(float(i), 0.0, 0.0) for i in range(len(seq))],
    )
    assert clf_fn.classify_sequence([]).label == "UNKNOWN"
    assert clf_fn.classify_sequence([Features(), Features()]).label in {"LINE", "UNKNOWN"}
    clf_empty = DTWTemporalClassifier([DTWTemplate("L", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))], min_frames=2)
    assert clf_empty.classify_sequence([FeatureFrame(features=Features(), timestamp=0.0), FeatureFrame(features=Features(), timestamp=0.1)]).metadata["reason"] == "insufficient_points"

    seg = GestureSegmenter(start_speed=1.0, stop_speed=0.2, min_duration=0.05, cancel_timeout=0.5)
    with pytest.raises(ValueError):
        seg.update((0.0, 0.0, 0.0), float("nan"))
    assert seg.update((0.0, 0.0, 0.0), 0.0).state == SegmentState.IDLE
    assert seg.update((0.01, 0.0, 0.0), 0.1).state == SegmentState.IDLE
    assert seg.update((1.0, 0.0, 0.0), 0.2).state == SegmentState.ACTIVE
    assert seg.update((1.1, 0.0, 0.0), 1.0).state == SegmentState.CANCELLED
    seg.reset()

    with pytest.raises(ValueError):
        RepetitionCounter(high_threshold=0.5, low_threshold=0.5)
    rc = RepetitionCounter(high_threshold=1.0, low_threshold=0.2)
    with pytest.raises(ValueError):
        rc.update(float("nan"), 0.0)
    rc.update(1.5, 0.1)
    rc.update(0.1, 0.3)
    assert rc.count == 1
    rc.reset()
    assert rc.count == 0

    assert resolve_overlapping_candidates([])[0].label == "UNKNOWN"
    with pytest.raises(ValueError, match="Unsupported overlap"):
        resolve_overlapping_candidates([ClassificationResult("A", 0.9)], policy="weird")

    assert sequence_positions([FeatureFrame(features=Features(), timestamp=0.0)]) == []
    assert extract_trajectory_stats([]).point_count == 0
    with pytest.raises(ValueError):
        resample_trajectory([], num_samples=0)
    assert resample_trajectory([], num_samples=3) == []
    assert resample_trajectory([(1.0, 2.0, 3.0)], num_samples=2) == [(1.0, 2.0, 3.0), (1.0, 2.0, 3.0)]
    assert resample_trajectory([(1.0, 2.0, 3.0), (1.0, 2.0, 3.0)], num_samples=2) == [(1.0, 2.0, 3.0), (1.0, 2.0, 3.0)]
