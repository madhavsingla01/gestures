"""Optional loopback REST integration, versioned event envelopes & safe opt-in ActionBridge."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any

from gestures.core.geometry import is_finite_number

INTEGRATION_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class VersionedEventEnvelope:
    """Validated transport envelope decoupling core events from external protocols."""

    event_type: str
    payload: Mapping[str, Any]
    timestamp: float = field(default_factory=time.time)
    schema_version: str = INTEGRATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.event_type or not self.event_type.strip():
            raise ValueError("event_type cannot be empty.")
        if not isinstance(self.payload, Mapping):
            raise ValueError("payload must be a mapping.")
        if not is_finite_number(self.timestamp):
            raise ValueError("timestamp must be finite.")
        if not str(self.schema_version).startswith("1."):
            raise ValueError(f"Unsupported envelope schema_version {self.schema_version!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_type": self.event_type,
            "timestamp": float(self.timestamp),
            "payload": dict(self.payload),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VersionedEventEnvelope:
        if not isinstance(data, Mapping):
            raise ValueError("Envelope JSON must be an object.")
        return cls(
            event_type=str(data.get("event_type", "")),
            payload=dict(data.get("payload") or {}),
            timestamp=float(data.get("timestamp", time.time())),
            schema_version=str(data.get("schema_version", INTEGRATION_SCHEMA_VERSION)),
        )

    @classmethod
    def from_json(cls, raw: str) -> VersionedEventEnvelope:
        return cls.from_dict(json.loads(raw))


def format_mqtt_message(envelope: VersionedEventEnvelope, *, topic_prefix: str = "gestures/events") -> dict[str, str]:
    """Build an MQTT publish descriptor (topic + JSON payload) without importing paho-mqtt."""
    topic = f"{topic_prefix.rstrip('/')}/{envelope.event_type.strip('/')}"
    return {"topic": topic, "payload": envelope.to_json()}


def format_ros2_message(envelope: VersionedEventEnvelope, *, frame_id: str = "camera_link") -> dict[str, Any]:
    """Build a ROS 2-style header + JSON message dict without importing rclpy."""
    return {
        "header": {"stamp": envelope.timestamp, "frame_id": frame_id},
        "schema_version": envelope.schema_version,
        "event_type": envelope.event_type,
        "data": dict(envelope.payload),
    }


def format_websocket_json(envelope: VersionedEventEnvelope) -> str:
    """Serialize an event envelope for WebSocket text frames without importing websockets."""
    return envelope.to_json()


class _ClientRateLimiter:
    def __init__(self, max_requests: int, window_seconds: float, *, max_clients: int = 1024) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(0.01, float(window_seconds))
        self.max_clients = max(1, int(max_clients))
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_ip: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            if len(self._hits) >= self.max_clients and client_ip not in self._hits:
                stale = [ip for ip, dq in self._hits.items() if not dq or dq[-1] < cutoff]
                for ip in stale:
                    del self._hits[ip]
                if len(self._hits) >= self.max_clients:
                    oldest_ip = min(self._hits, key=lambda ip: self._hits[ip][-1] if self._hits[ip] else -1.0)
                    del self._hits[oldest_ip]
            q = self._hits.setdefault(client_ip, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True


class LocalRESTService:
    """Opt-in loopback-default REST service with optional bearer auth & rate limiting."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        auth_token: str | None = None,
        max_events: int = 256,
        max_payload_bytes: int = 65_536,
        rate_limit_requests: int = 60,
        rate_limit_window_seconds: float = 10.0,
        socket_timeout_seconds: float = 5.0,
    ) -> None:
        if auth_token is not None and not str(auth_token).strip():
            raise ValueError("auth_token must be non-empty when provided (use None to disable auth).")
        if isinstance(max_payload_bytes, bool) or int(max_payload_bytes) <= 0:
            raise ValueError("max_payload_bytes must be a positive integer.")
        self.host = host
        self.port = int(port)
        self._auth_token = auth_token
        self.max_payload_bytes = int(max_payload_bytes)
        self.socket_timeout_seconds = max(0.1, float(socket_timeout_seconds))
        self._events: deque[dict[str, Any]] = deque(maxlen=max(1, int(max_events)))
        self._lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._limiter = _ClientRateLimiter(rate_limit_requests, rate_limit_window_seconds)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def bound_address(self) -> tuple[str, int] | None:
        if self._server is None:
            return None
        addr = self._server.server_address
        return (str(addr[0]), int(addr[1]))

    def push_event(self, envelope: VersionedEventEnvelope) -> None:
        with self._lock:
            self._events.append(envelope.to_dict())

    def _build_handler(self):
        service = self

        class _Handler(BaseHTTPRequestHandler):
            timeout = service.socket_timeout_seconds

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                _ = (format, args)

            def _send_json(self, status: int, body: Mapping[str, Any]) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _route_path(self) -> str:
                return self.path.split("?", 1)[0]

            def _authorize_and_limit(self, *, require_auth: bool = True) -> bool:
                client_ip = str(self.client_address[0])
                if not service._limiter.allow(client_ip):
                    self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "rate_limit_exceeded"})
                    return False
                if require_auth and service._auth_token is not None:
                    expected = f"Bearer {service._auth_token}"
                    got = str(self.headers.get("Authorization", ""))
                    if not hmac.compare_digest(got, expected):
                        self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                        return False
                return True

            def do_GET(self) -> None:  # noqa: N802
                route = self._route_path()
                if route == "/health":
                    if not self._authorize_and_limit(require_auth=False):
                        return
                    self._send_json(HTTPStatus.OK, {"status": "ok", "schema_version": INTEGRATION_SCHEMA_VERSION})
                    return
                if not self._authorize_and_limit():
                    return
                if route == "/events":
                    with service._lock:
                        items = list(service._events)
                    self._send_json(HTTPStatus.OK, {"events": items})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._authorize_and_limit():
                    return
                if self._route_path() != "/events":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
                    return
                if length < 0 or length > service.max_payload_bytes:
                    self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "payload_too_large"})
                    return
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                try:
                    env = VersionedEventEnvelope.from_json(raw)
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                service.push_event(env)
                self._send_json(HTTPStatus.ACCEPTED, {"accepted": True})

        return _Handler

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._server is not None:
                return
            self._server = ThreadingHTTPServer((self.host, self.port), self._build_handler())
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lifecycle_lock:
            server = self._server
            thread = self._thread
            self._server = None
            self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=2.0)

    def __enter__(self) -> LocalRESTService:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None:
        self.stop()


class ActionBridge:
    """Opt-in explicit gesture-to-command bridge with emergency-stop latch & dry-run mode."""

    def __init__(self, *, dry_run: bool = True, max_audit_log: int = 1024) -> None:
        self.dry_run = bool(dry_run)
        self._emergency_stopped = False
        self._bindings: dict[tuple[str, str], Callable[[Any], None]] = {}
        self._max_audit_log = max(1, int(max_audit_log))
        self._lock = threading.RLock()
        self.audit_log: list[dict[str, Any]] = []

    def _record(self, entry: dict[str, Any]) -> None:
        entry.setdefault("timestamp", time.time())
        self.audit_log.append(entry)
        if len(self.audit_log) > self._max_audit_log:
            del self.audit_log[: len(self.audit_log) - self._max_audit_log]

    def bind(self, gesture_id: str, state: str, action: Callable[[Any], None]) -> None:
        if not callable(action):
            raise TypeError("action must be callable.")
        with self._lock:
            self._bindings[(gesture_id, state)] = action

    def unbind(self, gesture_id: str, state: str) -> None:
        with self._lock:
            self._bindings.pop((gesture_id, state), None)

    def emergency_stop(self) -> None:
        """Immediately latch bridge stopped; blocks all subsequent command executions."""
        with self._lock:
            self._emergency_stopped = True

    def reset_emergency_stop(self) -> None:
        with self._lock:
            self._emergency_stopped = False

    @property
    def is_stopped(self) -> bool:
        with self._lock:
            return self._emergency_stopped

    def dispatch(self, gesture_id: str, state: str, event: Any = None) -> bool:
        """Execute mapped command only when unstopped, bound, and ``dry_run=False``."""
        with self._lock:
            if self._emergency_stopped:
                self._record({"gesture_id": gesture_id, "state": state, "executed": False, "reason": "emergency_stop"})
                return False
            action = self._bindings.get((gesture_id, state))
            if action is None:
                return False
            if self.dry_run:
                self._record({"gesture_id": gesture_id, "state": state, "executed": False, "reason": "dry_run"})
                return False
        try:
            action(event)
        except Exception as exc:
            with self._lock:
                self._record({"gesture_id": gesture_id, "state": state, "executed": False, "reason": f"error: {exc}"})
            return False
        with self._lock:
            self._record({"gesture_id": gesture_id, "state": state, "executed": True, "reason": "executed"})
        return True


__all__ = [
    "ActionBridge",
    "INTEGRATION_SCHEMA_VERSION",
    "LocalRESTService",
    "VersionedEventEnvelope",
    "format_mqtt_message",
    "format_ros2_message",
    "format_websocket_json",
]
