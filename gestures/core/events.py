"""Event system for gesture state management."""

from __future__ import annotations

import time
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Callable, Any, Dict, List


class GestureState(Enum):
    """Lifecycle states of a detected gesture."""
    UNKNOWN = auto()
    STARTED = auto()    # Frame 1: Gesture begins
    ACTIVE = auto()     # Frame 2+: Gesture continues
    CHANGED = auto()    # Frame N: Switched directly to a different gesture
    ENDED = auto()      # Frame X: Gesture stops or hand disappears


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
        self._handlers: Dict[tuple[str, GestureState], List[Callable[[GestureEvent], None]]] = {}

    def on(self, gesture_name: str, state: GestureState, callback: Callable[[GestureEvent], None]) -> None:
        """Listen for a specific gesture and state."""
        key = (gesture_name, state)
        if key not in self._handlers:
            self._handlers[key] = []
        self._handlers[key].append(callback)

    def on_any(self, state: GestureState, callback: Callable[[GestureEvent], None]) -> None:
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
                from gestures.core.logger import get_logger
                get_logger(__name__).error(f"Error in event handler for {key}: {e}")

        # Trigger global state listeners
        key_any = ("*", event.state)
        for cb in self._handlers.get(key_any, []):
            try:
                cb(event)
            except Exception as e:
                from gestures.core.logger import get_logger
                get_logger(__name__).error(f"Error in global event handler for {key_any}: {e}")

    # Ergonomic alias
    fire = emit
