"""Sliding window buffer of recent Frames for temporal gesture recognition."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gestures.core.frame import Frame


class FrameBuffer:
    """Maintains a sliding window of recent Frames for temporal analysis.
    
    Essential for dynamic gesture recognition (swipe, wave, sign language)
    where the classifier needs to look at a sequence of frames over time.
    
    Examples::
    
        buffer = FrameBuffer(max_size=60)  # ~2 seconds at 30fps
        
        # In your processing loop:
        buffer.push(frame)
        
        # Get last N frames for sequence classification
        recent = buffer.last(30)
        
        # Get the time span of the buffer
        duration = buffer.duration  # seconds
        
        # Check if buffer has enough data
        if buffer.is_ready(min_frames=15):
            classify_sequence(buffer.last(15))
    """
    
    def __init__(self, max_size: int = 60) -> None:
        """
        Args:
            max_size: Maximum number of frames to keep. Old frames are 
                      automatically dropped when the buffer is full.

        Raises:
            ValueError: If ``max_size`` is less than 1.
        """
        if max_size < 1:
            raise ValueError("max_size must be at least 1.")
        self.max_size = max_size
        self._buffer: deque[Frame] = deque(maxlen=max_size)
    
    def push(self, frame: Frame) -> None:
        """Add a new frame to the buffer."""
        self._buffer.append(frame)
    
    def last(self, n: int) -> list[Frame]:
        """Get the last N frames from oldest to newest.
        
        Returns fewer frames if the buffer doesn't have N frames yet.
        """
        if n < 0:
            raise ValueError("n must be non-negative.")
        if n == 0:
            return []
        frames = list(self._buffer)
        return frames[-n:] if n < len(frames) else frames
    
    def clear(self) -> None:
        """Empty the buffer."""
        self._buffer.clear()
    
    @property
    def latest(self) -> Frame | None:
        """The most recently added frame, or None if empty."""
        return self._buffer[-1] if self._buffer else None
    
    @property
    def oldest(self) -> Frame | None:
        """The oldest frame still in the buffer, or None if empty."""
        return self._buffer[0] if self._buffer else None
    
    @property
    def duration(self) -> float:
        """Time span (in seconds) between the oldest and newest frame."""
        if len(self._buffer) < 2:
            return 0.0
        return self._buffer[-1].timestamp - self._buffer[0].timestamp
    
    @property
    def avg_fps(self) -> float:
        """Average FPS calculated from the buffer's actual timestamps."""
        if len(self._buffer) < 2:
            return 0.0
        d = self.duration
        if d == 0:
            return 0.0
        return (len(self._buffer) - 1) / d
    
    def is_ready(self, min_frames: int = 1) -> bool:
        """Check if the buffer has accumulated enough frames."""
        return len(self._buffer) >= min_frames
    
    def __len__(self) -> int:
        return len(self._buffer)
    
    def __iter__(self):
        return iter(self._buffer)
    
    def __repr__(self) -> str:
        return f"FrameBuffer({len(self._buffer)}/{self.max_size} frames, {self.duration:.2f}s)"


__all__ = ["FrameBuffer"]
