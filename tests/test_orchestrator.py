"""Tests for Phase 10 — Gesture Orchestrator, Hysteresis, Composition, Backpressure & Replay."""

from __future__ import annotations

import pytest

from gestures.core.orchestrator import (
    AllOf,
    BoundedEventBus,
    GestureOrchestrator,
    GesturePolicy,
    NotGesture,
    OrchestratedEvent,
    OrchestratedState,
    SequenceRule,
)


def test_hysteresis_debounce_hold_cooldown_and_cancellation():
    pol = GesturePolicy(
        enter_confidence=0.70,
        exit_confidence=0.40,
        debounce_seconds=0.10,
        hold_seconds=0.30,
        cooldown_seconds=0.20,
    )
    orch = GestureOrchestrator(default_policy=pol)

    # Brief spike cancelled before debounce window elapses
    ev1 = orch.step(track_id=1, scores={"PINCH": 0.8}, timestamp=0.0)
    assert [e.state for e in ev1] == [OrchestratedState.CANDIDATE]
    ev2 = orch.step(track_id=1, scores={"PINCH": 0.2}, timestamp=0.05)
    assert [e.state for e in ev2] == [OrchestratedState.CANCELLED]

    # Confirmed start, hysteresis stays alive at 0.50 (> exit 0.40), then HELD, then ENDED
    orch.step(track_id=1, scores={"PINCH": 0.8}, timestamp=1.00)
    started = orch.step(track_id=1, scores={"PINCH": 0.50}, timestamp=1.12)
    assert started[0].state == OrchestratedState.STARTED
    held = orch.step(track_id=1, scores={"PINCH": 0.55}, timestamp=1.50)
    assert held[0].state == OrchestratedState.HELD
    ended = orch.step(track_id=1, scores={"PINCH": 0.20}, timestamp=1.60)
    assert ended[0].state == OrchestratedState.ENDED

    # Blocked during cooldown (1.60 + 0.20 = 1.80)
    assert orch.step(track_id=1, scores={"PINCH": 0.9}, timestamp=1.70) == []


def test_composition_priority_async_backpressure_and_replay():
    bus = BoundedEventBus(max_queue_size=4, drop_oldest=True)
    sync_seen = []
    async_seen = []

    def bad_handler(_ev):
        raise RuntimeError("subscriber failure isolated")

    bus.subscribe(bad_handler, asynchronous=False)
    bus.subscribe(sync_seen.append, asynchronous=False)
    bus.subscribe(async_seen.append, asynchronous=True)

    orch = GestureOrchestrator(
        default_policy=GesturePolicy(debounce_seconds=0.0, cooldown_seconds=0.0),
        policies={"THUMBS_UP": GesturePolicy(debounce_seconds=0.0, cooldown_seconds=0.0, priority=10)},
        conflict_mode="parallel",
        event_bus=bus,
    )
    orch.add_composite("READY_COMBO", AllOf(("OPEN_HAND", NotGesture("FIST"))))
    orch.add_composite("WAVE_THEN_OK", SequenceRule(("OPEN_HAND", "OK_SIGN"), max_window_seconds=2.0))

    inputs = [
        (1, {"OPEN_HAND": 0.9}, 0.0),
        (1, {"OPEN_HAND": 0.9, "OK_SIGN": 0.9}, 0.5),
    ]
    run1 = orch.replay(inputs)
    bus.flush()
    bus.close()

    names = [(e.gesture_id, e.state) for e in run1]
    assert ("READY_COMBO", OrchestratedState.STARTED) in names
    assert ("WAVE_THEN_OK", OrchestratedState.STARTED) in names
    assert bus.handler_errors == len(run1)
    assert len(sync_seen) == len(run1)
    assert len(async_seen) >= 1

    # Priority conflict mode keeps only the higher-priority candidate
    prio_orch = GestureOrchestrator(
        default_policy=GesturePolicy(debounce_seconds=0.0, cooldown_seconds=0.0, priority=1),
        policies={"THUMBS_UP": GesturePolicy(debounce_seconds=0.0, cooldown_seconds=0.0, priority=10)},
        conflict_mode="priority",
    )
    prio_events = prio_orch.step(track_id=1, scores={"OPEN_HAND": 0.99, "THUMBS_UP": 0.75}, timestamp=0.0)
    assert [e.gesture_id for e in prio_events] == ["THUMBS_UP"]

    # Serialization round-trip
    d = run1[0].to_dict()
    assert OrchestratedEvent.from_dict(d).gesture_id == run1[0].gesture_id

    # Exact replay determinism
    run2 = orch.replay(inputs)
    assert [e.to_dict() for e in run1] == [e.to_dict() for e in run2]
