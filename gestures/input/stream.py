"""Network video streams (RTSP, IP camera, HTTP/HTTPS) with automatic reconnection."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
import numbers
import os
import sys
import threading
import time
from typing import Any
from urllib.parse import quote, urlparse, urlunparse

import cv2

from gestures.core.exceptions import GesturesError
from gestures.core.frame import Frame
from gestures.core.logger import get_logger
from gestures.input.base import BaseInput
from gestures.input.policies import (
    FrameRateLimiter,
    ReconnectPolicy,
    StreamConfig,
    apply_capture_properties,
    coerce_reconnect_policy,
    normalize_frame_image,
)

logger = get_logger(__name__)

_FFMPEG_ENV_LOCK = threading.Lock()


def _redact_url(url: str) -> str:
    """Redact username/password credentials from a stream URL for safe logging/errors."""
    parsed = urlparse(url)
    if parsed.username is None and parsed.password is None:
        return url
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = parsed.port
    except ValueError:
        port = None
    host_port = f"{host}:{port}" if port is not None else host
    auth = "***:***" if parsed.password is not None else "***"
    return urlunparse(parsed._replace(netloc=f"{auth}@{host_port}"))


class StreamError(GesturesError):
    """Raised when a network camera or video stream fails to open or reconnect."""

    def __init__(self, url: str, reason: str = "Unable to open stream") -> None:
        message = f"Failed to open stream '{url}': {reason}"
        solution = (
            "1. Verify the stream URL, port, and credentials.\n"
            "   2. Confirm the camera/server is reachable on the network.\n"
            "   3. For RTSP streams behind firewalls, try transport='tcp'."
        )
        super().__init__(message, solution)
        self.url = url
        self.reason = reason


class NetworkStream(BaseInput):
    """Stream input source for RTSP, IP camera, and HTTP/HTTPS video URLs."""

    default_schemes: tuple[str, ...] = ("rtsp", "rtsps", "http", "https")
    default_source_name: str = "stream"

    url: str
    allowed_schemes: tuple[str, ...]
    username: str | None
    password: str | None
    headers: dict[str, str]
    transport: str | None
    width: int | None
    height: int | None
    fps: float
    enforce_resolution: bool
    enforce_fps: bool
    _default_flip: bool
    reconnect_policy: ReconnectPolicy
    source_name: str
    _capture_factory: Callable[[str], Any] | None
    _on_reconnect: Callable[[int, str], None] | None
    _on_disconnect: Callable[[Exception | None], None] | None
    _sleeper: Callable[[float], None]
    _rate_limiter: FrameRateLimiter
    cap: Any
    _frame_count: int
    reconnect_count: int
    _display_active: bool
    _lock: threading.RLock

    def __init__(
        self,
        url: str,
        *,
        width: int | None = None,
        height: int | None = None,
        fps: float = 30.0,
        enforce_resolution: bool = False,
        enforce_fps: bool = False,
        reconnect: ReconnectPolicy | bool | None = True,
        allowed_schemes: tuple[str, ...] | None = None,
        username: str | None = None,
        password: str | None = None,
        headers: Mapping[str, str] | None = None,
        transport: str | None = None,
        source_name: str | None = None,
        config: StreamConfig | None = None,
        capture_factory: Callable[[str], Any] | None = None,
        on_reconnect: Callable[[int, str], None] | None = None,
        on_disconnect: Callable[[Exception | None], None] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(url, str) or not url.strip():
            raise ValueError("Stream url must be a non-empty string.")
        default_flip = False
        if config is not None:
            width = config.width if config.width is not None else width
            height = config.height if config.height is not None else height
            fps = config.fps if config.fps is not None else fps
            enforce_resolution = config.enforce_resolution
            enforce_fps = config.enforce_fps
            default_flip = bool(config.flip)

        if width is not None and (
            isinstance(width, bool) or not isinstance(width, numbers.Integral) or width <= 0
        ):
            raise ValueError("width must be a positive integer.")
        if height is not None and (
            isinstance(height, bool)
            or not isinstance(height, numbers.Integral)
            or height <= 0
        ):
            raise ValueError("height must be a positive integer.")
        if (
            isinstance(fps, bool)
            or not isinstance(fps, numbers.Real)
            or not math.isfinite(float(fps))
            or float(fps) <= 0
            or float(fps) < sys.float_info.min
            or not math.isfinite(1.0 / float(fps))
        ):
            raise ValueError("fps must be a positive finite number.")

        raw_schemes = self.default_schemes if allowed_schemes is None else allowed_schemes
        schemes = tuple(s.lower() for s in raw_schemes)
        cleaned_url = url.strip()
        parsed = urlparse(cleaned_url)
        try:
            hostname = parsed.hostname
            _ = parsed.port
        except ValueError as exc:
            raise ValueError(
                f"Invalid stream URL {_redact_url(cleaned_url)!r}. Expected scheme in {schemes} with a valid host."
            ) from exc
        if parsed.scheme.lower() not in schemes or not hostname or not hostname.strip():
            raise ValueError(
                f"Invalid stream URL {_redact_url(cleaned_url)!r}. Expected scheme in {schemes} with a valid host."
            )

        validated_headers: dict[str, str] = {}
        if headers:
            for k, v in headers.items():
                if not isinstance(k, str) or not isinstance(v, str):
                    raise ValueError("headers keys and values must be strings.")
                if not k.strip() or any(ch in k for ch in ("\r", "\n", "\x00", ":", "|")):
                    raise ValueError(f"Invalid stream header name {k!r}.")
                if any(ch in v for ch in ("\r", "\n", "\x00", "|")):
                    raise ValueError(f"Invalid stream header value for {k!r}.")
                validated_headers[k] = v

        self.url = cleaned_url
        self.allowed_schemes = schemes
        self.username = username
        self.password = password
        self.headers = validated_headers
        self.transport = transport.lower() if transport else None
        if self.transport is not None and self.transport not in {"tcp", "udp"}:
            raise ValueError("transport must be 'tcp', 'udp', or None.")

        self.width = int(width) if width is not None else None
        self.height = int(height) if height is not None else None
        self.fps = float(fps)
        self.enforce_resolution = bool(enforce_resolution)
        self.enforce_fps = bool(enforce_fps)
        self._default_flip = default_flip
        self.reconnect_policy = coerce_reconnect_policy(reconnect)
        self.source_name = source_name or self.default_source_name
        self._capture_factory = capture_factory
        self._on_reconnect = on_reconnect
        self._on_disconnect = on_disconnect
        self._sleeper = sleeper if sleeper is not None else time.sleep
        self._rate_limiter = FrameRateLimiter(
            self.fps if self.enforce_fps else None,
            sleeper=self._sleeper,
        )
        self.cap: Any = None
        self._frame_count = 0
        self.reconnect_count = 0
        self._display_active = False
        self._lock = threading.RLock()

    @property
    def effective_url(self) -> str:
        """Return URL with optional credentials applied."""
        if not self.username and self.password is None:
            return self.url
        parsed = urlparse(self.url)
        if parsed.username is not None or parsed.password is not None:
            return self.url
        user_part = quote(self.username or "", safe="")
        auth = (
            f"{user_part}:{quote(self.password, safe='')}"
            if self.password is not None
            else user_part
        )
        netloc = f"{auth}@{parsed.netloc}"
        return urlunparse(parsed._replace(netloc=netloc))

    def _open_capture(self) -> Any:
        target = self.effective_url
        if self._capture_factory is not None:
            return self._capture_factory(target)
        options: list[str] = []
        if self.transport is not None:
            options.append(f"rtsp_transport;{self.transport}")
        if self.headers:
            header_blob = "".join(f"{k}: {v}\r\n" for k, v in self.headers.items())
            options.append(f"headers;{header_blob}")
        if not options:
            return cv2.VideoCapture(target)
        with _FFMPEG_ENV_LOCK:
            previous = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"{previous}|{'|'.join(options)}" if previous else "|".join(options)
            )
            try:
                return cv2.VideoCapture(target)
            finally:
                if previous is None:
                    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                else:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = previous

    def _open_capture_and_configure(self) -> Any:
        cap = self._open_capture()
        if cap is None or not cap.isOpened():
            if cap is not None:
                try:
                    cap.release()
                finally:
                    pass
            raise StreamError(_redact_url(self.url), "Capture handle failed to open")
        try:
            apply_capture_properties(
                cap,
                width=self.width,
                height=self.height,
                fps=self.fps,
            )
        except Exception:
            try:
                cap.release()
            finally:
                pass
            raise
        return cap

    def start(self) -> NetworkStream:
        """Open the network stream and apply configured properties."""
        with self._lock:
            old_cap = self.cap
            self.cap = None
            self._closed = False
            self._frame_count = 0
            self._rate_limiter.reset()

        if old_cap is not None:
            try:
                old_cap.release()
            finally:
                pass

        cap = self._open_capture_and_configure()
        with self._lock:
            if self._closed:
                try:
                    cap.release()
                finally:
                    pass
                return self
            prev_cap = self.cap
            self.cap = cap
        if prev_cap is not None:
            try:
                prev_cap.release()
            finally:
                pass
        return self

    def _reconnect(self, last_error: Exception | None = None) -> bool:
        with self._lock:
            if self._closed:
                return False
            stale_cap = self.cap
            self.cap = None
            enabled = self.reconnect_policy.enabled
            max_attempts = self.reconnect_policy.max_attempts
            on_disconnect = self._on_disconnect

        if stale_cap is not None:
            try:
                stale_cap.release()
            finally:
                pass

        if on_disconnect is not None:
            on_disconnect(last_error)

        with self._lock:
            if not enabled or self._closed:
                return False

        redacted = _redact_url(self.url)
        for attempt in range(1, max_attempts + 1):
            with self._lock:
                if self._closed:
                    return False
                delay = self.reconnect_policy.delay_for_attempt(attempt)

            if delay > 0:
                self._sleeper(delay)

            with self._lock:
                if self._closed:
                    return False

            try:
                cap = self._open_capture_and_configure()
            except Exception as exc:
                last_error = exc
                logger.warning(
                    f"Stream reconnect {attempt}/{max_attempts} "
                    f"failed for '{redacted}': {exc}"
                )
                continue

            with self._lock:
                if self._closed:
                    try:
                        cap.release()
                    finally:
                        pass
                    return False
                old_cap = self.cap
                self.cap = cap
                self._rate_limiter.reset()
                self.reconnect_count += 1
                on_reconnect = self._on_reconnect

            if old_cap is not None:
                try:
                    old_cap.release()
                finally:
                    pass

            logger.info(f"Reconnected stream '{redacted}' on attempt {attempt}.")
            if on_reconnect is not None:
                on_reconnect(attempt, self.url)
            return True

        return False

    def read_frame(self, *, flip: bool | None = None) -> Frame | None:
        """Read the next frame, automatically reconnecting on transient drops."""
        with self._lock:
            if self.cap is None or self._closed:
                return None
            enforce_fps = self.enforce_fps
            rate_limiter = self._rate_limiter

        if enforce_fps:
            rate_limiter.wait_if_needed()

        read_error: Exception | None = None
        with self._lock:
            if self.cap is None or self._closed:
                return None
            try:
                success, raw = self.cap.read()
            except Exception as exc:
                success, raw = False, None
                read_error = exc

        if not success or raw is None:
            if not self._reconnect(last_error=read_error):
                return None
            with self._lock:
                if self.cap is None or self._closed:
                    return None
                try:
                    success, raw = self.cap.read()
                except Exception:
                    success, raw = False, None
            if not success or raw is None:
                return None

        with self._lock:
            effective_flip = self._default_flip if flip is None else bool(flip)
            target_w = self.width if self.enforce_resolution else None
            target_h = self.height if self.enforce_resolution else None

        img = normalize_frame_image(
            raw,
            width=target_w,
            height=target_h,
            flip=effective_flip,
        )
        with self._lock:
            if self._closed:
                return None
            frame_id = self._frame_count
            self._frame_count += 1
            fps_val = self.fps
            source = self.source_name

        return Frame(
            image=img,
            frame_id=frame_id,
            fps=fps_val,
            source=source,
        )

    def stop(self) -> None:
        """Release the underlying network stream handle."""
        with self._lock:
            self._closed = True
            cap = self.cap
            self.cap = None
            should_destroy = self._display_active
            self._display_active = False
        try:
            if cap is not None:
                cap.release()
        finally:
            if should_destroy:
                cv2.destroyAllWindows()

    def run(
        self,
        process_fn: Callable[[Any], Any] | None = None,
        *,
        display: bool = True,
        max_frames: int | None = None,
        flip: bool | None = None,
        **kwargs: Any,
    ) -> None:
        """Stream frames continuously into ``process_fn`` with optional display."""
        _ = kwargs
        if max_frames is not None:
            if (
                isinstance(max_frames, bool)
                or not isinstance(max_frames, numbers.Integral)
                or max_frames < 0
            ):
                raise ValueError("max_frames must be a non-negative integer or None.")
            max_frames = int(max_frames)

        self.start()
        processed_count = 0
        try:
            if display:
                cv2.namedWindow("Vision Framework Feed", cv2.WINDOW_NORMAL)
                with self._lock:
                    self._display_active = True
            while max_frames is None or processed_count < max_frames:
                frame = self.read_frame(flip=flip)
                if frame is None:
                    break
                processed_count += 1
                if process_fn is not None:
                    output = process_fn(frame)
                    img = output.image if isinstance(output, Frame) else output
                else:
                    img = frame.image

                if not display:
                    continue
                if (
                    img is not None
                    and getattr(img, "ndim", 0) >= 2
                    and getattr(img, "size", 0) > 0
                ):
                    cv2.imshow("Vision Framework Feed", img)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
        finally:
            self.stop()


class RTSPStream(NetworkStream):
    """RTSP/RTSPS camera stream input source."""

    default_schemes = ("rtsp", "rtsps")
    default_source_name = "rtsp"

    def __init__(self, url: str, *, transport: str | None = "tcp", **kwargs: Any) -> None:
        super().__init__(
            url,
            allowed_schemes=("rtsp", "rtsps"),
            transport=transport,
            source_name=kwargs.pop("source_name", "rtsp"),
            **kwargs,
        )


class HTTPStream(NetworkStream):
    """HTTP/HTTPS video or MJPEG stream input source."""

    default_schemes = ("http", "https")
    default_source_name = "http"

    def __init__(self, url: str, **kwargs: Any) -> None:
        super().__init__(
            url,
            allowed_schemes=("http", "https"),
            source_name=kwargs.pop("source_name", "http"),
            **kwargs,
        )


class IPCamera(NetworkStream):
    """IP camera stream supporting RTSP/RTSPS and HTTP/HTTPS endpoints."""

    default_schemes = ("rtsp", "rtsps", "http", "https")
    default_source_name = "ip_camera"

    def __init__(self, url: str, **kwargs: Any) -> None:
        super().__init__(
            url,
            allowed_schemes=("rtsp", "rtsps", "http", "https"),
            source_name=kwargs.pop("source_name", "ip_camera"),
            **kwargs,
        )


__all__ = [
    "StreamError",
    "NetworkStream",
    "RTSPStream",
    "HTTPStream",
    "IPCamera",
]
