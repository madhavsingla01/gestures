"""Built-in hand-gesture packs.

The short imports below are kept as the public convenience API::

    from gestures.packs import asl, numbers, static
    selected = static.pack + numbers.pack + asl.pack

Each object is also available from its canonical module under
``gestures.packs.hand``.
"""

from gestures.packs.base import GestureDefinition, GesturePack, UNKNOWN
from gestures.packs import face, interaction, pose
from gestures.packs.discovery import create_default_pack_registry, default_pack_registry
from gestures.packs.hand import dynamic, numbers, static
from gestures.packs.hand.alphabets import asl
from gestures.packs.hand.mudras import basic as mudras
from gestures.packs.manifest import PackConformanceReport, PackManifest, PackRegistry, validate_pack_conformance

__all__ = [
    "GestureDefinition",
    "GesturePack",
    "PackConformanceReport",
    "PackManifest",
    "PackRegistry",
    "UNKNOWN",
    "create_default_pack_registry",
    "default_pack_registry",
    "dynamic",
    "static",
    "numbers",
    "asl",
    "mudras",
    "interaction",
    "face",
    "pose",
    "validate_pack_conformance",
]
