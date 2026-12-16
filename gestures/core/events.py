"""Event system for gesture state management."""

from __future__ import annotations

import time
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Callable, Any, Dict, List

from gestures.core.logger import get_logger

_logger = get_logger(__name__)


class GestureState(Enum):
    """Lifecycle states of a detected gesture."""

    UNKNOWN = auto()
    STARTED = auto()  # Frame 1: Gesture begins
    ACTIVE = auto()  # Frame 2+: Gesture continues
    CHANGED = auto()  # Frame N: Switched directly to a different gesture
    ENDED = auto()  # Frame X: Gesture stops or hand disappears


@dataclass
class GestureEvent:
    """Payload delivered to event listeners."""

    track_id: int
    gesture_name: str
    state: GestureState
    timestamp: float = field(default_factory=time.time)
    data: Any = field(default=None)


class EventManager:
    """Manages subscriptions and triggers for gesture events.

    Allows dynamic applications to react to gesture lifecycles
    without checking state every frame.
    """

    def __init__(self):
        # (gesture_name, state) -> list of callbacks
        self._handlers: Dict[
            tuple[str, GestureState], List[Callable[[GestureEvent], None]]
        ] = {}

    def on(
        self,
        gesture_name: str,
        state: GestureState,
        callback: Callable[[GestureEvent], None],
    ) -> None:
        """Listen for a specific gesture and state."""
        key = (gesture_name, state)
        if key not in self._handlers:
            self._handlers[key] = []
        self._handlers[key].append(callback)

    def on_any(
        self, state: GestureState, callback: Callable[[GestureEvent], None]
    ) -> None:
        """Listen for a state transition across ANY gesture."""
        key = ("*", state)
        if key not in self._handlers:
            self._handlers[key] = []
        self._handlers[key].append(callback)

    def emit(self, event: GestureEvent) -> None:
        """Trigger all relevant listeners for this event."""
        # Trigger specific gesture listeners
        key = (event.gesture_name, event.state)
        for cb in self._handlers.get(key, []):
            try:
                cb(event)
            except Exception as e:
                _logger.error(f"Error in event handler for {key}: {e}")

        # Trigger global state listeners
        key_any = ("*", event.state)
        for cb in self._handlers.get(key_any, []):
            try:
                cb(event)
            except Exception as e:
                _logger.error(f"Error in global event handler for {key_any}: {e}")

    # Ergonomic alias
    fire = emit


class GestureEventTracker:
    """Tracks per-object gesture/expression/action state and emits lifecycle events."""

    def __init__(
        self,
        events: Any,
        *,
        active_states: dict[int, str] | None = None,
        ignore_unknown: bool = True,
        emit_started_on_change: bool = False,
    ) -> None:
        self.events = events
        self.active_states: dict[int, str] = (
            active_states if active_states is not None else {}
        )
        self.ignore_unknown = ignore_unknown
        self.emit_started_on_change = emit_started_on_change

    def update(
        self,
        track_id: int,
        name: str,
        *,
        data: Any = None,
        change_data: Any = None,
    ) -> GestureState | None:
        """Advance lifecycle state for ``track_id`` and emit corresponding events."""
        now = time.time()

        prev_name: str | None
        if self.ignore_unknown:
            prev_name = self.active_states.get(track_id, "UNKNOWN")
            emitted_state: GestureState | None = None

            if name != "UNKNOWN":
                if prev_name == "UNKNOWN":
                    emitted_state = GestureState.STARTED
                    self.events.emit(
                        GestureEvent(
                            track_id=track_id,
                            gesture_name=name,
                            state=GestureState.STARTED,
                            timestamp=now,
                            data=data,
                        )
                    )
                elif prev_name == name:
                    emitted_state = GestureState.ACTIVE
                    self.events.emit(
                        GestureEvent(
                            track_id=track_id,
                            gesture_name=name,
                            state=GestureState.ACTIVE,
                            timestamp=now,
                            data=data,
                        )
                    )
                else:
                    emitted_state = GestureState.CHANGED
                    if self.emit_started_on_change:
                        self.events.emit(
                            GestureEvent(
                                track_id=track_id,
                                gesture_name=prev_name,
                                state=GestureState.CHANGED,
                                timestamp=now,
                                data=change_data,
                            )
                        )
                        self.events.emit(
                            GestureEvent(
                                track_id=track_id,
                                gesture_name=name,
                                state=GestureState.STARTED,
                                timestamp=now,
                                data=data,
                            )
                        )
                    else:
                        self.events.emit(
                            GestureEvent(
                                track_id=track_id,
                                gesture_name=name,
                                state=GestureState.CHANGED,
                                timestamp=now,
                                data=data,
                            )
                        )
            elif prev_name != "UNKNOWN":
                emitted_state = GestureState.ENDED
                self.events.emit(
                    GestureEvent(
                        track_id=track_id,
                        gesture_name=prev_name,
                        state=GestureState.ENDED,
                        timestamp=now,
                        data=data,
                    )
                )

            self.active_states[track_id] = name
            return emitted_state

        prev_name = self.active_states.get(track_id)
        if prev_name is None:
            self.active_states[track_id] = name
            self.events.emit(
                GestureEvent(
                    track_id=track_id,
                    gesture_name=name,
                    state=GestureState.STARTED,
                    timestamp=now,
                    data=data,
                )
            )
            return GestureState.STARTED

        if prev_name != name:
            if self.emit_started_on_change:
                self.events.emit(
                    GestureEvent(
                        track_id=track_id,
                        gesture_name=prev_name,
                        state=GestureState.CHANGED,
                        timestamp=now,
                        data=change_data,
                    )
                )
                self.active_states[track_id] = name
                self.events.emit(
                    GestureEvent(
                        track_id=track_id,
                        gesture_name=name,
                        state=GestureState.STARTED,
                        timestamp=now,
                        data=data,
                    )
                )
            else:
                self.active_states[track_id] = name
                self.events.emit(
                    GestureEvent(
                        track_id=track_id,
                        gesture_name=name,
                        state=GestureState.CHANGED,
                        timestamp=now,
                        data=data,
                    )
                )
            return GestureState.CHANGED

        self.events.emit(
            GestureEvent(
                track_id=track_id,
                gesture_name=name,
                state=GestureState.ACTIVE,
                timestamp=now,
                data=data,
            )
        )
        return GestureState.ACTIVE

    def cleanup(self, active_track_ids: set[int]) -> None:
        """Emit ENDED events for track IDs no longer present."""
        now = time.time()
        for track_id in list(self.active_states.keys()):
            if track_id not in active_track_ids:
                prev_name = self.active_states.pop(track_id)
                if self.ignore_unknown and prev_name == "UNKNOWN":
                    continue
                self.events.emit(
                    GestureEvent(
                        track_id=track_id,
                        gesture_name=prev_name,
                        state=GestureState.ENDED,
                        timestamp=now,
                    )
                )

    def clear(self) -> None:
        """Clear all tracked active states without emitting events."""
        self.active_states.clear()


GestureLifecycleTracker = GestureEventTracker

__all__ = [
    "GestureState",
    "GestureEvent",
    "EventManager",
    "GestureEventTracker",
    "GestureLifecycleTracker",
]
