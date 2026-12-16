"""Shared OpenCV drawing primitives and concrete ResultRenderer base."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import inspect
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from gestures.core.config import VisionConfig
from gestures.drawing.colors import resolve_color

if TYPE_CHECKING:
    from gestures.core.result import VisionResult
    from gestures.drawing.style import DrawingStyle


def prepare_canvas(image: np.ndarray, copy: bool = True) -> tuple[np.ndarray, int, int]:
    """Return the target canvas array along with ``(width, height)``."""
    output = np.copy(image) if copy else image
    height, width = output.shape[:2]
    return output, width, height


def landmarks_to_pixels(
    landmarks: Sequence[Any],
    width: int,
    height: int,
) -> list[tuple[int, int]]:
    """Convert normalized ``Landmark`` objects into integer pixel coordinates."""
    return [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]


def draw_connections(
    image: np.ndarray,
    points: Sequence[tuple[int, int]],
    connections: Sequence[tuple[int, int]],
    color_or_map: tuple[int, int, int] | Mapping[tuple[int, int], tuple[int, int, int]],
    thickness: int = 2,
    default_color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    """Draw skeleton line segments between indexed pixel points."""
    num_points = len(points)
    for i, j in connections:
        if 0 <= i < num_points and 0 <= j < num_points:
            if isinstance(color_or_map, Mapping):
                color = color_or_map.get((i, j), default_color)
            else:
                color = color_or_map
            cv2.line(image, points[i], points[j], color, thickness, cv2.LINE_AA)


def draw_landmark_points(
    image: np.ndarray,
    points: Sequence[tuple[int, int]],
    radius: int,
    color: tuple[int, int, int],
    border_color: tuple[int, int, int] | None = None,
    border_thickness: int = 1,
) -> None:
    """Draw filled landmark circles with an optional outline border."""
    for pt in points:
        cv2.circle(image, pt, radius, color, -1, cv2.LINE_AA)
        if border_color is not None:
            cv2.circle(image, pt, radius, border_color, border_thickness, cv2.LINE_AA)


def draw_bboxes(
    image: np.ndarray,
    bboxes: Sequence[Any],
    width: int,
    height: int,
    color: tuple[int, int, int],
    thickness: int = 2,
    padding: int = 0,
) -> None:
    """Draw normalized bounding boxes onto ``image``."""
    for bbox in bboxes:
        px_min = int(bbox.x_min * width) - padding
        py_min = int(bbox.y_min * height) - padding
        px_max = int(bbox.x_max * width) + padding
        py_max = int(bbox.y_max * height) + padding
        cv2.rectangle(image, (px_min, py_min), (px_max, py_max), color, thickness)


def landmark_anchor(
    landmarks: Sequence[Any],
    width: int,
    height: int,
    *,
    offset_x: int = 0,
    offset_y: int = 0,
    min_x: int | None = None,
    min_y: int | None = None,
) -> tuple[int, int] | None:
    """Compute a pixel anchor relative to the top-left extent of ``landmarks``."""
    if not landmarks:
        return None
    x_min = min(lm.x for lm in landmarks)
    y_min = min(lm.y for lm in landmarks)
    px = int(x_min * width) + offset_x
    py = int(y_min * height) + offset_y
    if min_x is not None:
        px = max(min_x, px)
    if min_y is not None:
        py = max(min_y, py)
    return px, py


def draw_label(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
    thickness: int,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
) -> None:
    """Render anti-aliased annotation text onto ``image``."""
    cv2.putText(image, text, origin, font, scale, color, thickness, cv2.LINE_AA)


def resolve_style_color(
    style: Any,
    attr: str,
    default: tuple[int, int, int],
    fallback_attr: str | None = None,
) -> tuple[int, int, int]:
    """Extract and resolve a BGR color from ``style`` with optional fallback."""
    if style is None:
        return default
    raw = getattr(style, attr, None)
    if raw is None and fallback_attr is not None:
        raw = getattr(style, fallback_attr, None)
    if raw is None:
        return default
    return resolve_color(raw)


class BaseResultRenderer:
    """Concrete :class:`~gestures.core.protocols.ResultRenderer` wrapping a drawer function."""

    def __init__(
        self,
        drawer: Callable[..., np.ndarray],
        config: VisionConfig | None = None,
        style: DrawingStyle | None = None,
    ) -> None:
        self.drawer = drawer
        self.config = config
        self.style = style

    def draw(
        self,
        image: np.ndarray,
        result: VisionResult,
        style: Any = None,
        copy: bool = True,
        *,
        config: VisionConfig | None = None,
    ) -> np.ndarray:
        """Render ``result`` onto ``image`` using the configured drawer."""
        active_config = config if config is not None else self.config
        if active_config is None:
            active_config = VisionConfig(
                landmark=True,
                connections=True,
                bbox=True,
                annotations=True,
            )
        active_style = style if style is not None else self.style
        return self.drawer(image, result, active_config, style=active_style, copy=copy)


def invoke_renderer(
    renderer: Any,
    image: np.ndarray,
    result: VisionResult,
    config: Any,
    *,
    style: Any,
    copy: bool,
    prefer_drawing_style: bool = False,
) -> np.ndarray:
    """Invoke a renderer object or drawer callable across supported signatures."""
    target = renderer.draw if callable(getattr(renderer, "draw", None)) else renderer
    style_names = ("drawing_style", "style") if prefer_drawing_style else ("style", "drawing_style")
    primary_style_kw, secondary_style_kw = style_names
    try:
        sig = inspect.signature(target)
        params = sig.parameters
    except (ValueError, TypeError):
        try:
            return target(image, result, style=style, copy=copy)
        except TypeError:
            try:
                return target(image, result, config, **{primary_style_kw: style, "copy": copy})
            except TypeError:
                try:
                    return target(image, result, config, copy=copy)
                except TypeError:
                    return target(image, result)

    param_list = list(params.values())
    has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in param_list)
    args: list[Any] = [image, result]
    kwargs: dict[str, Any] = {}

    handled_config = False
    handled_style = False
    handled_copy = False

    for param in param_list[2:]:
        if param.kind != inspect.Parameter.POSITIONAL_ONLY:
            break
        if param.name == "config":
            args.append(config)
            handled_config = True
        elif param.name in style_names:
            args.append(style)
            handled_style = True
        elif param.name == "copy":
            args.append(copy)
            handled_copy = True
        elif param.default is not inspect.Parameter.empty:
            args.append(param.default)
        else:
            break

    if not handled_config and "config" in params:
        cfg_param = params["config"]
        if cfg_param.kind == inspect.Parameter.KEYWORD_ONLY:
            kwargs["config"] = config
        elif len(args) == 2 and len(param_list) > 2 and param_list[2].name == "config":
            args.append(config)
        else:
            kwargs["config"] = config

    if not handled_style:
        if primary_style_kw in params:
            kwargs[primary_style_kw] = style
        elif secondary_style_kw in params:
            kwargs[secondary_style_kw] = style
        elif has_var_keyword:
            kwargs["style"] = style

    if not handled_copy:
        if "copy" in params or has_var_keyword:
            kwargs["copy"] = copy

    try:
        sig.bind(*args, **kwargs)
    except TypeError:
        try:
            return target(image, result, config, copy=copy)
        except TypeError:
            return target(image, result)

    return target(*args, **kwargs)


__all__ = [
    "BaseResultRenderer",
    "draw_bboxes",
    "draw_connections",
    "draw_label",
    "draw_landmark_points",
    "invoke_renderer",
    "landmark_anchor",
    "landmarks_to_pixels",
    "prepare_canvas",
    "resolve_style_color",
]
