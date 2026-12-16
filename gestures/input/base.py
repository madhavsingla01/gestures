"""Base class for all input sources (Camera, Video, Image, Streams, etc.)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
import numbers
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gestures.core.frame import Frame

_CLOSE_INIT_LOCK = threading.Lock()
_FALLBACK_CLOSE_LOCK = threading.RLock()


class BaseInput(ABC):
    """Abstract base class for input sources."""

    def __init__(self) -> None:
        self._closed = False
        self._close_lock = threading.RLock()

    def _get_close_lock(self) -> threading.RLock:
        lock = getattr(self, "_close_lock", None)
        if lock is None:
            with _CLOSE_INIT_LOCK:
                lock = getattr(self, "_close_lock", None)
                if lock is None:
                    lock = threading.RLock()
                    try:
                        self._close_lock = lock
                    except AttributeError:
                        return _FALLBACK_CLOSE_LOCK
        return lock

    @property
    def is_closed(self) -> bool:
        """Whether this input source has been closed."""
        return bool(getattr(self, "_closed", False))

    @abstractmethod
    def start(self) -> BaseInput:
        """Initialize and open the input source."""
        pass

    @abstractmethod
    def stop(self) -> None:
        """Release the input resources."""
        pass

    @abstractmethod
    def run(self, process_fn: Callable[[Any], Any] | None = None, **kwargs: Any) -> None:
        """Run the input loop, yielding or displaying frames."""
        pass

    def read_frame(self) -> Frame | None:
        """Read the next standardized :class:`Frame` without displaying a GUI window.

        Subclasses that support pull-based reading override this method.
        """
        return None

    def iter_frames(
        self,
        *,
        max_frames: int | None = None,
        auto_start: bool = True,
        auto_close: bool = False,
    ) -> Iterator[Frame]:
        """Yield frames from :meth:`read_frame` up to ``max_frames``."""
        limit: int | None = None
        if max_frames is not None:
            if (
                isinstance(max_frames, bool)
                or not isinstance(max_frames, numbers.Integral)
                or max_frames < 0
            ):
                raise ValueError("max_frames must be non-negative.")
            limit = int(max_frames)

        def _generate() -> Iterator[Frame]:
            if limit == 0:
                if auto_close:
                    self.close()
                return
            if auto_start:
                self.start()
            yielded = 0
            try:
                while limit is None or yielded < limit:
                    frame = self.read_frame()
                    if frame is None:
                        break
                    yield frame
                    yielded += 1
            finally:
                if auto_close:
                    self.close()

        return _generate()

    def close(self) -> None:
        """Idempotently release input resources."""
        with self._get_close_lock():
            if getattr(self, "_closed", False):
                return
            self._closed = True
            self.stop()

    def __enter__(self) -> BaseInput:
        return self

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None:
        _ = (_exc_type, _exc_value, _traceback)
        self.close()


__all__ = ["BaseInput"]
