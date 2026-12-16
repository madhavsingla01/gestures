"""Lazy metadata-first built-in gesture pack discovery registry."""

from __future__ import annotations

from gestures.packs.manifest import PackManifest, PackRegistry


def create_default_pack_registry() -> PackRegistry:
    """Build a :class:`PackRegistry` populated with manifests and lazy loaders."""
    registry = PackRegistry()

    def _load_static():
        from gestures.packs.hand.static import pack
        return pack

    def _load_numbers():
        from gestures.packs.hand.numbers import pack
        return pack

    def _load_asl():
        from gestures.packs.hand.alphabets.asl import pack
        return pack

    def _load_mudras():
        from gestures.packs.hand.mudras.basic import pack
        return pack

    def _load_two_hand():
        from gestures.packs.hand.two_hand import pack
        return pack

    def _load_dynamic():
        from gestures.packs.hand.dynamic import pack
        return pack

    def _load_interaction():
        from gestures.packs.interaction import pack
        return pack

    def _load_face():
        from gestures.packs.face.expressions import pack
        return pack

    def _load_pose():
        from gestures.packs.pose.actions import pack
        return pack

    registry.register(
        PackManifest(
            name="static",
            version="1.0.0",
            task="hand",
            required_landmarks=21,
            description="Static single-hand everyday gestures.",
        ),
        _load_static,
    )
    registry.register(
        PackManifest(
            name="numbers",
            version="1.0.0",
            task="hand",
            required_landmarks=21,
            description="Number signs 0–5 and extended digits.",
        ),
        _load_numbers,
    )
    registry.register(
        PackManifest(
            name="asl",
            version="1.0.0",
            task="hand",
            required_landmarks=21,
            limitations="Isolated static fingerspelling subset only; not full ASL grammar.",
            description="ASL isolated fingerspelling alphabet pack.",
        ),
        _load_asl,
    )
    registry.register(
        PackManifest(
            name="mudras",
            version="1.0.0",
            task="hand",
            required_landmarks=21,
            description="Basic traditional single-hand mudra definitions.",
        ),
        _load_mudras,
    )
    registry.register(
        PackManifest(
            name="two_hand",
            version="1.0.0",
            task="hand",
            required_landmarks=42,
            description="Two-hand interaction definitions.",
        ),
        _load_two_hand,
    )
    registry.register(
        PackManifest(
            name="dynamic",
            version="1.0.0",
            task="hand",
            required_landmarks=21,
            coordinate_space="feature_sequence",
            classifier_type="temporal_rule",
            description="Dynamic temporal hand gesture definitions.",
        ),
        _load_dynamic,
    )
    registry.register(
        PackManifest(
            name="interaction",
            version="1.0.0",
            task="interaction",
            required_landmarks=21,
            description="Pure UI selection, drag, and scroll gestures without OS side effects.",
        ),
        _load_interaction,
    )
    registry.register(
        PackManifest(
            name="face",
            version="1.0.0",
            task="face",
            required_landmarks=468,
            description="Facial expression definitions.",
        ),
        _load_face,
    )
    registry.register(
        PackManifest(
            name="pose",
            version="1.0.0",
            task="pose",
            required_landmarks=33,
            description="Body posture and action definitions.",
        ),
        _load_pose,
    )
    return registry


default_pack_registry = create_default_pack_registry()

__all__ = [
    "create_default_pack_registry",
    "default_pack_registry",
]
