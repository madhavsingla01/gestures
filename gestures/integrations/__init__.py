"""Optional external integration boundaries (REST, protocol envelopes, safe ActionBridge)."""

from gestures.integrations.server import (
    ActionBridge,
    INTEGRATION_SCHEMA_VERSION,
    LocalRESTService,
    VersionedEventEnvelope,
    format_mqtt_message,
    format_ros2_message,
    format_websocket_json,
)

__all__ = [
    "ActionBridge",
    "INTEGRATION_SCHEMA_VERSION",
    "LocalRESTService",
    "VersionedEventEnvelope",
    "format_mqtt_message",
    "format_ros2_message",
    "format_websocket_json",
]
