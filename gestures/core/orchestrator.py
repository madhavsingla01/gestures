"""Deterministic debounced gesture orchestration, composition, and bounded event delivery."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
import queue
import threading
from typing import Any

from gestures.core.geometry import is_finite_number
from gestures.core.logger import get_logger

_logger = get_logger(__name__)


class OrchestratedState(Enum):
    """Lifecycle states enforced by :class:`GestureOrchestrator`."""

    IDLE = "idle"
    CANDIDATE = "candidate"
    STARTED = "started"
    HELD = "held"
    ENDED = "ended"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class OrchestratedEvent:
    """Rich lifecycle event schema independent of application side effects."""

    event_id: int
    gesture_id: str
    track_id: int
    source_id: str | None
    state: OrchestratedState
    timestamp: float
    duration: float
    confidence: float
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "gesture_id": self.gesture_id,
            "track_id": self.track_id,
            "source_id": self.source_id,
            "state": self.state.value,
            "timestamp": self.timestamp,
            "duration": self.duration,
            "confidence": self.confidence,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OrchestratedEvent:
        return cls(
            event_id=int(data["event_id"]),
            gesture_id=str(data["gesture_id"]),
            track_id=int(data["track_id"]),
            source_id=data.get("source_id"),
            state=OrchestratedState(str(data["state"])),
            timestamp=float(data["timestamp"]),
            duration=float(data.get("duration", 0.0)),
            confidence=float(data.get("confidence", 0.0)),
            reason=str(data.get("reason", "")),
        )


@dataclass(frozen=True, slots=True)
class GesturePolicy:
    """Per-gesture hysteresis, debounce, hold, repeat, cooldown, and priority config."""

    enter_confidence: float = 0.65
    exit_confidence: float = 0.45
    debounce_seconds: float = 0.08
    hold_seconds: float = 0.35
    repeat_interval_seconds: float | None = None
    cooldown_seconds: float = 0.2
    priority: int = 0

    def __post_init__(self) -> None:
        if not (0.0 <= self.exit_confidence <= self.enter_confidence <= 1.0):
            raise ValueError("Require 0 <= exit_confidence <= enter_confidence <= 1.")
        if self.debounce_seconds < 0.0 or self.hold_seconds < 0.0 or self.cooldown_seconds < 0.0:
            raise ValueError("Timing durations must be non-negative.")


class GestureRuleExpr:
    """Base composable gesture predicate over currently active gesture IDs."""

    def evaluate(self, active_gestures: Mapping[str, float], history: Sequence[tuple[float, str]], now: float) -> bool:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class HasGesture(GestureRuleExpr):
    gesture_id: str

    def evaluate(self, active_gestures: Mapping[str, float], history: Sequence[tuple[float, str]], now: float) -> bool:
        return self.gesture_id in active_gestures


@dataclass(frozen=True, slots=True)
class AllOf(GestureRuleExpr):
    children: tuple[GestureRuleExpr | str, ...]

    def evaluate(self, active_gestures: Mapping[str, float], history: Sequence[tuple[float, str]], now: float) -> bool:
        for child in self.children:
            expr = HasGesture(child) if isinstance(child, str) else child
            if not expr.evaluate(active_gestures, history, now):
                return False
        return bool(self.children)


@dataclass(frozen=True, slots=True)
class AnyOf(GestureRuleExpr):
    children: tuple[GestureRuleExpr | str, ...]

    def evaluate(self, active_gestures: Mapping[str, float], history: Sequence[tuple[float, str]], now: float) -> bool:
        for child in self.children:
            expr = HasGesture(child) if isinstance(child, str) else child
            if expr.evaluate(active_gestures, history, now):
                return True
        return False


@dataclass(frozen=True, slots=True)
class NotGesture(GestureRuleExpr):
    child: GestureRuleExpr | str

    def evaluate(self, active_gestures: Mapping[str, float], history: Sequence[tuple[float, str]], now: float) -> bool:
        expr = HasGesture(self.child) if isinstance(self.child, str) else self.child
        return not expr.evaluate(active_gestures, history, now)


@dataclass(frozen=True, slots=True)
class SequenceRule(GestureRuleExpr):
    """Matches when ``steps`` started in order within ``max_window_seconds``."""

    steps: tuple[str, ...]
    max_window_seconds: float = 2.0

    def evaluate(self, active_gestures: Mapping[str, float], history: Sequence[tuple[float, str]], now: float) -> bool:
        if not self.steps:
            return False
        recent = [item for item in history if (now - item[0]) <= self.max_window_seconds]
        step_idx = 0
        for _, gid in recent:
            if gid == self.steps[step_idx]:
                step_idx += 1
                if step_idx == len(self.steps):
                    return True
        return False


class BoundedEventBus:
    """Thread-safe event publisher with sync handlers and bounded async worker queue."""

    def __init__(self, *, max_queue_size: int = 128, drop_oldest: bool = True) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be at least 1.")
        self.max_queue_size = max_queue_size
        self.drop_oldest = drop_oldest
        self._sync_handlers: list[Callable[[OrchestratedEvent], None]] = []
        self._async_handlers: list[Callable[[OrchestratedEvent], None]] = []
        self._queue: queue.Queue[OrchestratedEvent | None] = queue.Queue(maxsize=max_queue_size)
        self._dropped_events = 0
        self._handler_errors = 0
        self._lock = threading.RLock()
        self._worker: threading.Thread | None = None
        self._stop_requested = False

    def subscribe(self, callback: Callable[[OrchestratedEvent], None], *, asynchronous: bool = False) -> None:
        with self._lock:
            if asynchronous:
                self._async_handlers.append(callback)
                if self._worker is None or not self._worker.is_alive():
                    self._stop_requested = False
                    self._worker = threading.Thread(target=self._run_async_loop, daemon=True)
                    self._worker.start()
            else:
                self._sync_handlers.append(callback)

    def _run_async_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            with self._lock:
                handlers = list(self._async_handlers)
            for cb in handlers:
                try:
                    cb(item)
                except Exception as exc:
                    with self._lock:
                        self._handler_errors += 1
                    _logger.error("Error in async event subscriber: %s", exc)
            self._queue.task_done()

    def publish(self, event: OrchestratedEvent) -> None:
        with self._lock:
            sync_list = list(self._sync_handlers)
            has_async = bool(self._async_handlers) and not self._stop_requested
        for cb in sync_list:
            try:
                cb(event)
            except Exception as exc:
                with self._lock:
                    self._handler_errors += 1
                _logger.error("Error in sync event subscriber: %s", exc)
        if has_async:
            try:
                self._queue.put_nowait(event)
            except queue.Full:
                if self.drop_oldest:
                    try:
                        self._queue.get_nowait()
                        self._queue.task_done()
                    except queue.Empty:
                        pass
                    try:
                        self._queue.put_nowait(event)
                    except queue.Full:
                        pass
                with self._lock:
                    self._dropped_events += 1

    def flush(self, timeout: float = 2.0) -> None:
        _ = timeout
        if self._worker is not None and self._worker.is_alive():
            self._queue.join()

    def close(self) -> None:
        with self._lock:
            self._stop_requested = True
            worker = self._worker
        if worker is not None and worker.is_alive():
            try:
                self._queue.put(None, timeout=1.0)
            except queue.Full:
                pass
            worker.join(timeout=2.0)

    @property
    def dropped_events(self) -> int:
        with self._lock:
            return self._dropped_events

    @property
    def handler_errors(self) -> int:
        with self._lock:
            return self._handler_errors


@dataclass
class _GestureSlot:
    state: OrchestratedState = OrchestratedState.IDLE
    candidate_since: float | None = None
    started_at: float | None = None
    held_emitted: bool = False
    last_repeat_at: float | None = None
    cooldown_until: float = -1e9
    last_confidence: float = 0.0


class GestureOrchestrator:
    """Deterministic per-track state machine with hysteresis, hold, cooldown & composition."""

    def __init__(
        self,
        *,
        default_policy: GesturePolicy | None = None,
        policies: Mapping[str, GesturePolicy] | None = None,
        conflict_mode: str = "priority",
        event_bus: BoundedEventBus | None = None,
    ) -> None:
        if conflict_mode not in {"priority", "parallel"}:
            raise ValueError("conflict_mode must be 'priority' or 'parallel'.")
        self.default_policy = default_policy or GesturePolicy()
        self.policies = dict(policies or {})
        self.conflict_mode = conflict_mode
        self.bus = event_bus or BoundedEventBus()
        self._slots: dict[tuple[int, str], _GestureSlot] = {}
        self._rules: dict[str, tuple[GestureRuleExpr, bool]] = {}
        self._rule_active: dict[tuple[int, str], bool] = {}
        self._start_history: dict[int, deque[tuple[float, str]]] = {}
        self._next_event_id = 1
        self._recorded_events: list[OrchestratedEvent] = []

    def add_composite(self, name: str, expr: GestureRuleExpr) -> None:
        self._rules[name] = (expr, True)

    def _emit(
        self,
        *,
        gesture_id: str,
        track_id: int,
        source_id: str | None,
        state: OrchestratedState,
        timestamp: float,
        duration: float,
        confidence: float,
        reason: str,
    ) -> OrchestratedEvent:
        ev = OrchestratedEvent(
            event_id=self._next_event_id,
            gesture_id=gesture_id,
            track_id=track_id,
            source_id=source_id,
            state=state,
            timestamp=timestamp,
            duration=duration,
            confidence=confidence,
            reason=reason,
        )
        self._next_event_id += 1
        self._recorded_events.append(ev)
        self.bus.publish(ev)
        return ev

    def step(
        self,
        *,
        track_id: int,
        scores: Mapping[str, float],
        timestamp: float,
        source_id: str | None = None,
    ) -> list[OrchestratedEvent]:
        """Advance state machines for ``track_id`` at ``timestamp``."""
        if not is_finite_number(timestamp):
            raise ValueError("timestamp must be finite.")
        ts = float(timestamp)
        emitted: list[OrchestratedEvent] = []

        # Track known gestures for this track plus currently scored ones
        known_gestures = {gid for (tid, gid) in self._slots if tid == track_id} | set(scores.keys())

        # Optional priority exclusivity filtering among above-enter candidates
        allowed_scores = dict(scores)
        if self.conflict_mode == "priority" and len(allowed_scores) > 1:
            winners = [
                (gid, float(conf))
                for gid, conf in allowed_scores.items()
                if conf >= self.policies.get(gid, self.default_policy).enter_confidence
            ]
            if len(winners) > 1:
                best_gid = max(
                    winners,
                    key=lambda item: (self.policies.get(item[0], self.default_policy).priority, item[1]),
                )[0]
                for gid in list(allowed_scores.keys()):
                    if gid != best_gid:
                        allowed_scores[gid] = 0.0

        active_for_rules: dict[str, float] = {}
        hist = self._start_history.setdefault(track_id, deque(maxlen=64))

        for gid in sorted(known_gestures):
            pol = self.policies.get(gid, self.default_policy)
            conf = float(allowed_scores.get(gid, 0.0))
            slot = self._slots.setdefault((track_id, gid), _GestureSlot())
            slot.last_confidence = conf

            if slot.state in {OrchestratedState.IDLE, OrchestratedState.ENDED, OrchestratedState.CANCELLED}:
                if ts < slot.cooldown_until:
                    continue
                if conf >= pol.enter_confidence:
                    slot.state = OrchestratedState.CANDIDATE
                    slot.candidate_since = ts
                    slot.held_emitted = False
                    if pol.debounce_seconds <= 0.0:
                        slot.state = OrchestratedState.STARTED
                        slot.started_at = ts
                        hist.append((ts, gid))
                        active_for_rules[gid] = conf
                        emitted.append(
                            self._emit(
                                gesture_id=gid,
                                track_id=track_id,
                                source_id=source_id,
                                state=OrchestratedState.STARTED,
                                timestamp=ts,
                                duration=0.0,
                                confidence=conf,
                                reason="confirmed",
                            )
                        )
                    else:
                        emitted.append(
                            self._emit(
                                gesture_id=gid,
                                track_id=track_id,
                                source_id=source_id,
                                state=OrchestratedState.CANDIDATE,
                                timestamp=ts,
                                duration=0.0,
                                confidence=conf,
                                reason="debouncing",
                            )
                        )
            elif slot.state == OrchestratedState.CANDIDATE:
                assert slot.candidate_since is not None
                if conf < pol.exit_confidence:
                    dur = ts - slot.candidate_since
                    slot.state = OrchestratedState.CANCELLED
                    emitted.append(
                        self._emit(
                            gesture_id=gid,
                            track_id=track_id,
                            source_id=source_id,
                            state=OrchestratedState.CANCELLED,
                            timestamp=ts,
                            duration=dur,
                            confidence=conf,
                            reason="cancelled_before_confirm",
                        )
                    )
                elif (ts - slot.candidate_since) >= pol.debounce_seconds:
                    slot.state = OrchestratedState.STARTED
                    slot.started_at = ts
                    hist.append((ts, gid))
                    active_for_rules[gid] = conf
                    emitted.append(
                        self._emit(
                            gesture_id=gid,
                            track_id=track_id,
                            source_id=source_id,
                            state=OrchestratedState.STARTED,
                            timestamp=ts,
                            duration=0.0,
                            confidence=conf,
                            reason="confirmed",
                        )
                    )
            elif slot.state in {OrchestratedState.STARTED, OrchestratedState.HELD}:
                assert slot.started_at is not None
                dur = ts - slot.started_at
                if conf < pol.exit_confidence:
                    slot.state = OrchestratedState.ENDED
                    slot.cooldown_until = ts + pol.cooldown_seconds
                    emitted.append(
                        self._emit(
                            gesture_id=gid,
                            track_id=track_id,
                            source_id=source_id,
                            state=OrchestratedState.ENDED,
                            timestamp=ts,
                            duration=dur,
                            confidence=conf,
                            reason="below_exit_threshold",
                        )
                    )
                else:
                    active_for_rules[gid] = conf
                    if not slot.held_emitted and dur >= pol.hold_seconds:
                        slot.state = OrchestratedState.HELD
                        slot.held_emitted = True
                        slot.last_repeat_at = ts
                        emitted.append(
                            self._emit(
                                gesture_id=gid,
                                track_id=track_id,
                                source_id=source_id,
                                state=OrchestratedState.HELD,
                                timestamp=ts,
                                duration=dur,
                                confidence=conf,
                                reason="hold_elapsed",
                            )
                        )
                    elif (
                        slot.held_emitted
                        and pol.repeat_interval_seconds is not None
                        and slot.last_repeat_at is not None
                        and (ts - slot.last_repeat_at) >= pol.repeat_interval_seconds
                    ):
                        slot.last_repeat_at = ts
                        emitted.append(
                            self._emit(
                                gesture_id=gid,
                                track_id=track_id,
                                source_id=source_id,
                                state=OrchestratedState.HELD,
                                timestamp=ts,
                                duration=dur,
                                confidence=conf,
                                reason="repeat",
                            )
                        )

        # Evaluate composite rules
        for rule_name, (expr, _) in self._rules.items():
            matched = expr.evaluate(active_for_rules, hist, ts)
            was_active = self._rule_active.get((track_id, rule_name), False)
            if matched and not was_active:
                self._rule_active[(track_id, rule_name)] = True
                emitted.append(
                    self._emit(
                        gesture_id=rule_name,
                        track_id=track_id,
                        source_id=source_id,
                        state=OrchestratedState.STARTED,
                        timestamp=ts,
                        duration=0.0,
                        confidence=1.0,
                        reason="composite_matched",
                    )
                )
            elif not matched and was_active:
                self._rule_active[(track_id, rule_name)] = False
                emitted.append(
                    self._emit(
                        gesture_id=rule_name,
                        track_id=track_id,
                        source_id=source_id,
                        state=OrchestratedState.ENDED,
                        timestamp=ts,
                        duration=0.0,
                        confidence=0.0,
                        reason="composite_ended",
                    )
                )

        return emitted

    @property
    def recorded_events(self) -> tuple[OrchestratedEvent, ...]:
        return tuple(self._recorded_events)

    def replay(
        self,
        frames: Sequence[tuple[int, Mapping[str, float], float]],
    ) -> list[OrchestratedEvent]:
        """Reset state and deterministically replay ``(track_id, scores, timestamp)`` inputs."""
        self.reset()
        out: list[OrchestratedEvent] = []
        for tid, scores, ts in frames:
            out.extend(self.step(track_id=tid, scores=scores, timestamp=ts))
        return out

    def reset(self) -> None:
        self._slots.clear()
        self._rule_active.clear()
        self._start_history.clear()
        self._next_event_id = 1
        self._recorded_events.clear()


__all__ = [
    "AllOf",
    "AnyOf",
    "BoundedEventBus",
    "GestureOrchestrator",
    "GesturePolicy",
    "GestureRuleExpr",
    "HasGesture",
    "NotGesture",
    "OrchestratedEvent",
    "OrchestratedState",
    "SequenceRule",
]
