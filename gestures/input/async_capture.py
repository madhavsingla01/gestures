"""Asynchronous threaded frame capture wrapper with configurable drop policies."""

from __future__ import annotations

from collections.abc import Callable
import threading
from typing import Any

import cv2

from gestures.core.frame import Frame
from gestures.core.logger import get_logger
from gestures.input.base import BaseInput
from gestures.input.policies import (
    BoundedFrameQueue,
    DropPolicy,
    _validate_int,
    _validate_timeout,
)

logger = get_logger(__name__)


class AsyncFrameCapture(BaseInput):
    """Wraps any :class:`BaseInput` with a background capture thread and bounded queue."""

    def __init__(
        self,
        source: BaseInput,
        *,
        max_queue_size: int = 8,
        drop_policy: DropPolicy | str = DropPolicy.DROP_OLDEST,
        read_timeout: float | None = 1.0,
        push_timeout: float | None = 0.05,
        auto_close_source: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(source, BaseInput):
            raise TypeError("source must be an instance of BaseInput.")
        validated_read_timeout = _validate_timeout(read_timeout, "read_timeout")
        if validated_read_timeout is not None and validated_read_timeout < 0:
            raise ValueError("read_timeout must be non-negative or None.")
        validated_push_timeout = _validate_timeout(push_timeout, "push_timeout")
        if validated_push_timeout is not None and validated_push_timeout < 0:
            raise ValueError("push_timeout must be non-negative or None.")

        self.source = source
        self.read_timeout = validated_read_timeout
        self.push_timeout = validated_push_timeout
        self.auto_close_source = bool(auto_close_source)
        self._queue = BoundedFrameQueue(
            max_size=max_queue_size,
            drop_policy=drop_policy,
        )
        self._queue.close()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._eof = False
        self._error: BaseException | None = None
        self._lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._display_active = False

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return bool(self._closed)

    @property
    def drop_policy(self) -> DropPolicy:
        with self._lock:
            return self._queue.drop_policy

    @property
    def max_queue_size(self) -> int:
        with self._lock:
            return self._queue.max_size

    @property
    def error(self) -> BaseException | None:
        with self._lock:
            return self._error

    @property
    def eof(self) -> bool:
        with self._lock:
            return self._eof

    @property
    def stats(self) -> dict[str, Any]:
        with self._lock:
            queue = self._queue
            eof = self._eof
            thread = self._thread
            has_error = self._error is not None
        data: dict[str, Any] = dict(queue.stats)
        data["eof"] = eof
        data["running"] = bool(thread is not None and thread.is_alive())
        data["has_error"] = has_error
        return data

    def _capture_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                frame = self.source.read_frame()
                if self._stop_event.is_set():
                    break
                if frame is None:
                    with self._lock:
                        self._eof = True
                    break
                self._queue.push(frame, timeout=self.push_timeout)
        except BaseException as exc:
            if not self._stop_event.is_set():
                with self._lock:
                    self._error = exc
                    self._eof = True
                logger.warning(f"AsyncFrameCapture producer exited with error: {exc}")
        finally:
            with self._lock:
                self._eof = True
                queue = self._queue
            queue.close()

    def start(self) -> AsyncFrameCapture:
        """Start the wrapped source and launch the background capture thread."""
        with self._lifecycle_lock:
            with self._lock:
                thread = self._thread
                closed = self._closed
            if thread is not None:
                if thread.is_alive():
                    if not closed:
                        return self
                    thread.join(timeout=0.1)
                    if thread.is_alive():
                        raise RuntimeError("Previous capture thread is still running.")
                with self._lock:
                    if self._thread is thread and not thread.is_alive():
                        self._thread = None

            with self._lock:
                self._closed = False
                self._eof = False
                self._error = None
                self._stop_event.clear()
                self._queue = BoundedFrameQueue(
                    max_size=self._queue.max_size,
                    drop_policy=self._queue.drop_policy,
                )

            source_started = False
            try:
                self.source.start()
                source_started = True
                new_thread = threading.Thread(
                    target=self._capture_loop,
                    name=f"AsyncFrameCapture-{type(self.source).__name__}",
                    daemon=True,
                )
                with self._lock:
                    self._thread = new_thread
                new_thread.start()
                return self
            except BaseException:
                with self._lock:
                    self._closed = True
                    self._stop_event.set()
                    self._queue.close()
                    self._thread = None
                if source_started and self.auto_close_source:
                    try:
                        self.source.close()
                    except Exception as exc:
                        logger.warning(
                            f"Error closing wrapped source after AsyncFrameCapture start failure: {exc}"
                        )
                raise

    def stop(self) -> None:
        """Signal the background thread to stop, wake blocked queues, and clean up."""
        with self._lifecycle_lock:
            with self._lock:
                self._closed = True
                self._stop_event.set()
                self._queue.close()
                thread = self._thread
                should_destroy = self._display_active
                self._display_active = False

            try:
                if self.auto_close_source:
                    try:
                        self.source.close()
                    except Exception as exc:
                        logger.warning(f"Error closing wrapped source in AsyncFrameCapture: {exc}")
                if thread is not None and thread is not threading.current_thread():
                    thread.join(timeout=2.0)
                with self._lock:
                    if self._thread is thread and (thread is None or not thread.is_alive()):
                        self._thread = None
            finally:
                if should_destroy:
                    cv2.destroyAllWindows()

    def read_frame(self, *, timeout: float | None = None) -> Frame | None:
        """Pop the next queued frame, waiting up to ``timeout`` (or ``self.read_timeout``)."""
        if timeout is not None:
            validated_timeout = _validate_timeout(timeout, "timeout")
            if validated_timeout is not None and validated_timeout < 0:
                raise ValueError("timeout must be non-negative or None.")
            effective_timeout: float | None = validated_timeout
        else:
            effective_timeout = self.read_timeout

        with self._lock:
            queue = self._queue
        frame = queue.pop(timeout=effective_timeout)
        if frame is None:
            with self._lock:
                err = self._error
            if err is not None:
                raise RuntimeError(f"Async capture failed: {err}") from err
        return frame

    def get_latest(self) -> Frame | None:
        """Return the newest buffered frame immediately, dropping older queued frames."""
        with self._lock:
            queue = self._queue
        frame = queue.get_latest()
        if frame is None:
            with self._lock:
                err = self._error
            if err is not None:
                raise RuntimeError(f"Async capture failed: {err}") from err
        return frame

    def run(
        self,
        process_fn: Callable[[Any], Any] | None = None,
        *,
        latest_only: bool = False,
        display: bool = False,
        max_frames: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Consume frames asynchronously and pass them into ``process_fn``."""
        _ = kwargs
        if max_frames is not None:
            max_frames = _validate_int(max_frames, "max_frames", min_value=0)
        self.start()
        count = 0
        try:
            if display:
                cv2.namedWindow("Async Capture Feed", cv2.WINDOW_NORMAL)
                with self._lock:
                    self._display_active = True
            while max_frames is None or count < max_frames:
                if self.is_closed:
                    break
                if latest_only:
                    frame = self.get_latest()
                    if frame is None:
                        with self._lock:
                            done = (
                                self._closed
                                or ((self._eof or self._queue.is_closed) and len(self._queue) == 0)
                            )
                        if done:
                            break
                        frame = self.read_frame()
                else:
                    frame = self.read_frame()

                if self.is_closed:
                    break

                if frame is None:
                    with self._lock:
                        done = (
                            self._closed
                            or ((self._eof or self._queue.is_closed) and len(self._queue) == 0)
                        )
                    if done:
                        break
                    if display:
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            break
                    elif self.read_timeout == 0:
                        self._stop_event.wait(0.001)
                    continue

                count += 1
                if process_fn is not None:
                    output = process_fn(frame)
                    img = output.image if isinstance(output, Frame) else output
                else:
                    img = frame.image

                if self.is_closed:
                    break

                if not display:
                    continue
                if (
                    img is not None
                    and getattr(img, "ndim", 0) >= 2
                    and getattr(img, "size", 0) > 0
                ):
                    cv2.imshow("Async Capture Feed", img)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
        finally:
            self.stop()


__all__ = ["AsyncFrameCapture"]
