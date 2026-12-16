"""Visualization, styling, and overlay drawing utilities."""

from __future__ import annotations

from typing import Any

__all__ = [
    "COLORS",
    "resolve_color",
    "DrawingStyle",
    "UIComponent",
    "TextComponent",
    "DynamicTextComponent",
    "OverlayManager",
    "BaseResultRenderer",
    "DiagnosticsRenderer",
    "OverlayVisibility",
    "draw_diagnostics_hud",
    "draw_gesture_overlays",
    "draw_tracking_overlays",
    "draw_world_landmarks_3d_projection",
    "export_annotated_image",
    "render_skeleton_svg",
    "HandRenderer",
    "FaceRenderer",
    "PoseRenderer",
    "HAND_CONNECTIONS",
    "POSE_CONNECTIONS",
    "draw_hand_results",
    "draw_face_results",
    "draw_pose_results",
    "prepare_canvas",
    "landmarks_to_pixels",
    "draw_connections",
    "draw_landmark_points",
    "draw_bboxes",
    "landmark_anchor",
    "draw_label",
    "resolve_style_color",
]


def __getattr__(name: str) -> Any:
    if name == "COLORS":
        from gestures.drawing.colors import COLORS
        return COLORS
    if name == "resolve_color":
        from gestures.drawing.colors import resolve_color
        return resolve_color
    if name == "DrawingStyle":
        from gestures.drawing.style import DrawingStyle
        return DrawingStyle
    if name == "UIComponent":
        from gestures.drawing.overlay_drawer import UIComponent
        return UIComponent
    if name == "TextComponent":
        from gestures.drawing.overlay_drawer import TextComponent
        return TextComponent
    if name == "DynamicTextComponent":
        from gestures.drawing.overlay_drawer import DynamicTextComponent
        return DynamicTextComponent
    if name == "OverlayManager":
        from gestures.drawing.overlay_drawer import OverlayManager
        return OverlayManager
    if name in {
        "DiagnosticsRenderer",
        "OverlayVisibility",
        "draw_diagnostics_hud",
        "draw_gesture_overlays",
        "draw_tracking_overlays",
        "draw_world_landmarks_3d_projection",
        "export_annotated_image",
        "render_skeleton_svg",
    }:
        import gestures.drawing.diagnostics as _diag
        return getattr(_diag, name)
    if name == "BaseResultRenderer":
        from gestures.drawing.common import BaseResultRenderer
        return BaseResultRenderer
    if name == "prepare_canvas":
        from gestures.drawing.common import prepare_canvas
        return prepare_canvas
    if name == "landmarks_to_pixels":
        from gestures.drawing.common import landmarks_to_pixels
        return landmarks_to_pixels
    if name == "draw_connections":
        from gestures.drawing.common import draw_connections
        return draw_connections
    if name == "draw_landmark_points":
        from gestures.drawing.common import draw_landmark_points
        return draw_landmark_points
    if name == "draw_bboxes":
        from gestures.drawing.common import draw_bboxes
        return draw_bboxes
    if name == "landmark_anchor":
        from gestures.drawing.common import landmark_anchor
        return landmark_anchor
    if name == "draw_label":
        from gestures.drawing.common import draw_label
        return draw_label
    if name == "resolve_style_color":
        from gestures.drawing.common import resolve_style_color
        return resolve_style_color
    if name == "HAND_CONNECTIONS":
        from gestures.drawing.hand_drawer import HAND_CONNECTIONS
        return HAND_CONNECTIONS
    if name == "HandRenderer":
        from gestures.drawing.hand_drawer import HandRenderer
        return HandRenderer
    if name == "draw_hand_results":
        from gestures.drawing.hand_drawer import draw_hand_results
        return draw_hand_results
    if name == "FaceRenderer":
        from gestures.drawing.face_drawer import FaceRenderer
        return FaceRenderer
    if name == "draw_face_results":
        from gestures.drawing.face_drawer import draw_face_results
        return draw_face_results
    if name == "POSE_CONNECTIONS":
        from gestures.drawing.pose_drawer import POSE_CONNECTIONS
        return POSE_CONNECTIONS
    if name == "PoseRenderer":
        from gestures.drawing.pose_drawer import PoseRenderer
        return PoseRenderer
    if name == "draw_pose_results":
        from gestures.drawing.pose_drawer import draw_pose_results
        return draw_pose_results
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
