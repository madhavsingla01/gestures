"""Shared geometry, vector math, coordinate transform, and skeleton primitives.

Coordinate Conventions
----------------------
* Image-normalized coordinates follow the MediaPipe landmark layout: ``x`` increases
  rightward in ``[0.0, 1.0]``, ``y`` increases downward in ``[0.0, 1.0]``, and ``z``
  represents relative depth (right-handed image space unless caller passes pixel
  or world coordinates explicitly).
* Pixel coordinates use top-left origin ``(0, 0)`` with ``width > 0, height > 0``.
* Angles returned by 2D/3D helpers are in **degrees**.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from types import MappingProxyType

from gestures.core.types import BBox, Landmark

Vec3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]


def is_finite_number(value: object) -> bool:
    """Return ``True`` when ``value`` is a finite real int/float (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def is_finite_landmark(landmark: Landmark | None) -> bool:
    """Return ``True`` when ``landmark`` exists and has finite ``(x, y, z)``."""
    if landmark is None:
        return False
    return (
        is_finite_number(landmark.x)
        and is_finite_number(landmark.y)
        and is_finite_number(landmark.z)
    )


def _require_finite_landmark(landmark: Landmark, name: str = "landmark") -> Landmark:
    if not is_finite_landmark(landmark):
        raise ValueError(f"{name} coordinates must be finite numbers.")
    return landmark


def filter_finite_landmarks(
    landmarks: Iterable[Landmark | None],
    *,
    fill: Landmark | None = None,
) -> list[Landmark]:
    """Filter or replace non-finite landmarks deterministically.

    When ``fill`` is ``None``, invalid/``None`` items are omitted. When ``fill`` is
    supplied, it must itself be finite and replaces any invalid entry.
    """
    if fill is not None:
        _require_finite_landmark(fill, "fill")
    result: list[Landmark] = []
    for lm in landmarks:
        if is_finite_landmark(lm):
            assert lm is not None
            result.append(lm)
        elif fill is not None:
            result.append(Landmark(fill.x, fill.y, fill.z))
    return result


def vector_from_landmarks(start: Landmark, end: Landmark) -> Vec3:
    """Return displacement vector ``end - start`` as ``(dx, dy, dz)``."""
    _require_finite_landmark(start, "start")
    _require_finite_landmark(end, "end")
    return (float(end.x - start.x), float(end.y - start.y), float(end.z - start.z))


def _coerce_vec3(v: Sequence[float] | Landmark, name: str = "vector") -> Vec3:
    if isinstance(v, Landmark):
        _require_finite_landmark(v, name)
        return (float(v.x), float(v.y), float(v.z))
    if len(v) == 2:
        x, y = v[0], v[1]
        if not (is_finite_number(x) and is_finite_number(y)):
            raise ValueError(f"{name} components must be finite.")
        return (float(x), float(y), 0.0)
    if len(v) == 3:
        x, y, z = v[0], v[1], v[2]
        if not (is_finite_number(x) and is_finite_number(y) and is_finite_number(z)):
            raise ValueError(f"{name} components must be finite.")
        return (float(x), float(y), float(z))
    raise ValueError(f"{name} must have 2 or 3 components, got {len(v)}.")


def vector_add(a: Sequence[float] | Landmark, b: Sequence[float] | Landmark) -> Vec3:
    """Return element-wise vector sum ``a + b``."""
    ax, ay, az = _coerce_vec3(a, "a")
    bx, by, bz = _coerce_vec3(b, "b")
    return (ax + bx, ay + by, az + bz)


def vector_sub(a: Sequence[float] | Landmark, b: Sequence[float] | Landmark) -> Vec3:
    """Return element-wise vector difference ``a - b``."""
    ax, ay, az = _coerce_vec3(a, "a")
    bx, by, bz = _coerce_vec3(b, "b")
    return (ax - bx, ay - by, az - bz)


def vector_scale(v: Sequence[float] | Landmark, scalar: float) -> Vec3:
    """Scale vector ``v`` by finite ``scalar``."""
    if not is_finite_number(scalar):
        raise ValueError("scalar must be finite.")
    s = float(scalar)
    vx, vy, vz = _coerce_vec3(v, "v")
    return (vx * s, vy * s, vz * s)


def vector_magnitude(v: Sequence[float] | Landmark, *, dims: int = 3) -> float:
    """Return 2D or 3D Euclidean magnitude of ``v``."""
    vx, vy, vz = _coerce_vec3(v, "v")
    if dims == 2:
        return math.hypot(vx, vy)
    if dims == 3:
        return math.hypot(vx, vy, vz)
    raise ValueError("dims must be 2 or 3.")


def vector_normalize(
    v: Sequence[float] | Landmark,
    *,
    dims: int = 3,
    eps: float = 1e-12,
) -> Vec3:
    """Return unit vector along ``v``, or ``(0.0, 0.0, 0.0)`` when magnitude <= ``eps``."""
    vx, vy, vz = _coerce_vec3(v, "v")
    mag = vector_magnitude((vx, vy, vz), dims=dims)
    if mag <= eps:
        return (0.0, 0.0, 0.0)
    if dims == 2:
        return (vx / mag, vy / mag, 0.0)
    return (vx / mag, vy / mag, vz / mag)


def dot_product(
    a: Sequence[float] | Landmark,
    b: Sequence[float] | Landmark,
    *,
    dims: int = 3,
) -> float:
    """Return 2D or 3D dot product ``a · b``."""
    ax, ay, az = _coerce_vec3(a, "a")
    bx, by, bz = _coerce_vec3(b, "b")
    if dims == 2:
        return ax * bx + ay * by
    if dims == 3:
        return ax * bx + ay * by + az * bz
    raise ValueError("dims must be 2 or 3.")


def cross_product(
    a: Sequence[float] | Landmark,
    b: Sequence[float] | Landmark,
) -> Vec3:
    """Return 3D cross product ``a × b``."""
    ax, ay, az = _coerce_vec3(a, "a")
    bx, by, bz = _coerce_vec3(b, "b")
    return (
        ay * bz - az * by,
        az * bx - ax * bz,
        ax * by - ay * bx,
    )


def vector_project(
    v: Sequence[float] | Landmark,
    onto: Sequence[float] | Landmark,
    *,
    dims: int = 3,
    eps: float = 1e-12,
) -> Vec3:
    """Project vector ``v`` onto ``onto``, returning ``(0.0, 0.0, 0.0)`` if ``onto`` is degenerate."""
    ax, ay, az = _coerce_vec3(v, "v")
    bx, by, bz = _coerce_vec3(onto, "onto")
    if dims == 2:
        denom = bx * bx + by * by
        if denom <= eps * eps:
            return (0.0, 0.0, 0.0)
        factor = (ax * bx + ay * by) / denom
        return (bx * factor, by * factor, 0.0)
    if dims == 3:
        denom = bx * bx + by * by + bz * bz
        if denom <= eps * eps:
            return (0.0, 0.0, 0.0)
        factor = (ax * bx + ay * by + az * bz) / denom
        return (bx * factor, by * factor, bz * factor)
    raise ValueError("dims must be 2 or 3.")


def calculate_bbox(landmarks: Iterable[Landmark]) -> BBox:
    """Return the normalized axis-aligned bounding box enclosing ``landmarks``.

    Returns ``BBox(0.0, 0.0, 0.0, 0.0)`` when ``landmarks`` is empty or contains
    no finite landmarks.
    """
    finite = [lm for lm in landmarks if is_finite_landmark(lm)]
    if not finite:
        return BBox(0.0, 0.0, 0.0, 0.0)

    first = finite[0]
    x_min = x_max = float(first.x)
    y_min = y_max = float(first.y)
    for point in finite[1:]:
        px = float(point.x)
        py = float(point.y)
        if px < x_min:
            x_min = px
        elif px > x_max:
            x_max = px
        if py < y_min:
            y_min = py
        elif py > y_max:
            y_max = py

    return BBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def bbox_iou(a: BBox, b: BBox) -> float:
    """Compute Intersection-over-Union (IoU) in ``[0.0, 1.0]`` for two boxes."""
    inter_x1 = max(float(a.x_min), float(b.x_min))
    inter_y1 = max(float(a.y_min), float(b.y_min))
    inter_x2 = min(float(a.x_max), float(b.x_max))
    inter_y2 = min(float(a.y_max), float(b.y_max))
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, float(a.x_max) - float(a.x_min)) * max(0.0, float(a.y_max) - float(a.y_min))
    area_b = max(0.0, float(b.x_max) - float(b.x_min)) * max(0.0, float(b.y_max) - float(b.y_min))
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def point_in_bbox(
    point: Landmark | tuple[float, float],
    bbox: BBox,
    *,
    inclusive: bool = True,
) -> bool:
    """Return ``True`` when a 2D point or landmark lies inside ``bbox``."""
    if isinstance(point, Landmark):
        if not (is_finite_number(point.x) and is_finite_number(point.y)):
            return False
        px, py = float(point.x), float(point.y)
    else:
        if not (is_finite_number(point[0]) and is_finite_number(point[1])):
            return False
        px, py = float(point[0]), float(point[1])

    if inclusive:
        return bbox.x_min <= px <= bbox.x_max and bbox.y_min <= py <= bbox.y_max
    return bbox.x_min < px < bbox.x_max and bbox.y_min < py < bbox.y_max


def bbox_to_roi(
    bbox: BBox,
    image_width: int,
    image_height: int,
    *,
    padding: float = 0.0,
) -> tuple[int, int, int, int]:
    """Convert normalized ``bbox`` into clamped pixel ``(x1, y1, x2, y2)`` ROI."""
    if isinstance(image_width, bool) or image_width <= 0:
        raise ValueError("image_width must be a positive integer.")
    if isinstance(image_height, bool) or image_height <= 0:
        raise ValueError("image_height must be a positive integer.")
    if not is_finite_number(padding) or padding < 0.0:
        raise ValueError("padding must be a finite non-negative number.")

    pad = float(padding)
    w = max(0.0, float(bbox.x_max) - float(bbox.x_min))
    h = max(0.0, float(bbox.y_max) - float(bbox.y_min))
    x1 = max(0, min(image_width, int(math.floor((float(bbox.x_min) - w * pad) * image_width))))
    y1 = max(0, min(image_height, int(math.floor((float(bbox.y_min) - h * pad) * image_height))))
    x2 = max(x1, min(image_width, int(math.ceil((float(bbox.x_max) + w * pad) * image_width))))
    y2 = max(y1, min(image_height, int(math.ceil((float(bbox.y_max) + h * pad) * image_height))))
    return (x1, y1, x2, y2)


def extract_landmarks(landmarks: Iterable[Landmark]) -> list[Vec3]:
    """Convert a collection of landmarks into ``(x, y, z)`` coordinate tuples."""
    return [(point.x, point.y, point.z) for point in landmarks]


def distance_2d(a: Landmark, b: Landmark) -> float:
    """Return 2D Euclidean distance between two landmarks (ignoring ``z``)."""
    return math.hypot(a.x - b.x, a.y - b.y)


def distance_3d(a: Landmark, b: Landmark) -> float:
    """Return 3D Euclidean distance between two landmarks."""
    return a.distance_to(b)


dist2d = distance_2d
dist3d = distance_3d


def angle_2d(a: Landmark, b: Landmark, c: Landmark) -> float:
    """Return the 2D angle (in degrees, ``[0.0, 180.0]``) at vertex ``b``.

    Returns ``0.0`` if either vector has near-zero length.
    """
    ba_x, ba_y = a.x - b.x, a.y - b.y
    bc_x, bc_y = c.x - b.x, c.y - b.y
    mag_ba = math.hypot(ba_x, ba_y)
    mag_bc = math.hypot(bc_x, bc_y)
    if mag_ba <= 1e-12 or mag_bc <= 1e-12:
        return 0.0
    ux, uy = ba_x / mag_ba, ba_y / mag_ba
    vx, vy = bc_x / mag_bc, bc_y / mag_bc
    dot = ux * vx + uy * vy
    cos_angle = max(-1.0, min(1.0, dot))
    return math.degrees(math.acos(cos_angle))


def signed_angle_2d(a: Landmark, b: Landmark, c: Landmark) -> float:
    """Return the signed 2D angle (in degrees, ``[-180.0, 180.0]``) from ``b->a`` to ``b->c``.

    Positive values indicate counter-clockwise rotation in standard ``(x, y)`` coordinates
    (and clockwise in screen space where ``y`` increases downward).
    """
    ba_x, ba_y = a.x - b.x, a.y - b.y
    bc_x, bc_y = c.x - b.x, c.y - b.y
    if math.hypot(ba_x, ba_y) <= 1e-12 or math.hypot(bc_x, bc_y) <= 1e-12:
        return 0.0
    dot = ba_x * bc_x + ba_y * bc_y
    det = ba_x * bc_y - ba_y * bc_x
    return math.degrees(math.atan2(det, dot))


def angular_difference(angle_a: float, angle_b: float) -> float:
    """Return shortest signed angular difference ``angle_b - angle_a`` wrapped to ``[-180, 180]``."""
    if not (is_finite_number(angle_a) and is_finite_number(angle_b)):
        raise ValueError("Angles must be finite numbers.")
    diff = (float(angle_b) - float(angle_a) + 180.0) % 360.0 - 180.0
    if diff == -180.0 and float(angle_b) > float(angle_a):
        return 180.0
    return diff


def angle_3d(a: Landmark, b: Landmark, c: Landmark) -> float:
    """Return the 3D angle (in degrees) at vertex ``b`` between ``b->a`` and ``b->c``.

    Returns ``0.0`` if either vector has near-zero length.
    """
    ba_x, ba_y, ba_z = a.x - b.x, a.y - b.y, a.z - b.z
    bc_x, bc_y, bc_z = c.x - b.x, c.y - b.y, c.z - b.z
    mag_ba = math.hypot(ba_x, ba_y, ba_z)
    mag_bc = math.hypot(bc_x, bc_y, bc_z)
    if mag_ba <= 1e-12 or mag_bc <= 1e-12:
        return 0.0
    ux, uy, uz = ba_x / mag_ba, ba_y / mag_ba, ba_z / mag_ba
    vx, vy, vz = bc_x / mag_bc, bc_y / mag_bc, bc_z / mag_bc
    dot = ux * vx + uy * vy + uz * vz
    cos_angle = max(-1.0, min(1.0, dot))
    return math.degrees(math.acos(cos_angle))


def normalized_to_pixel(point: Landmark, width: int, height: int) -> Landmark:
    """Convert normalized landmark ``[0..1]`` coordinates into pixel space (preserving ``z * width``)."""
    _require_finite_landmark(point, "point")
    if isinstance(width, bool) or width <= 0:
        raise ValueError("width must be a positive integer.")
    if isinstance(height, bool) or height <= 0:
        raise ValueError("height must be a positive integer.")
    return Landmark(
        x=float(point.x) * width,
        y=float(point.y) * height,
        z=float(point.z) * width,
    )


def pixel_to_normalized(point: Landmark, width: int, height: int) -> Landmark:
    """Convert pixel-space landmark coordinates back into normalized ``[0..1]`` space."""
    _require_finite_landmark(point, "point")
    if isinstance(width, bool) or width <= 0:
        raise ValueError("width must be a positive integer.")
    if isinstance(height, bool) or height <= 0:
        raise ValueError("height must be a positive integer.")
    return Landmark(
        x=float(point.x) / width,
        y=float(point.y) / height,
        z=float(point.z) / width,
    )


def translate_landmarks(
    landmarks: Sequence[Landmark],
    dx: float,
    dy: float,
    dz: float = 0.0,
) -> list[Landmark]:
    """Translate landmarks by ``(dx, dy, dz)``."""
    if not (is_finite_number(dx) and is_finite_number(dy) and is_finite_number(dz)):
        raise ValueError("Translation offsets must be finite.")
    return [
        Landmark(
            float(lm.x) + float(dx),
            float(lm.y) + float(dy),
            float(lm.z) + float(dz),
        )
        for lm in landmarks
    ]


def scale_landmarks(
    landmarks: Sequence[Landmark],
    sx: float,
    sy: float | None = None,
    sz: float | None = None,
    *,
    origin: Landmark | None = None,
) -> list[Landmark]:
    """Scale landmarks around ``origin`` (default ``(0, 0, 0)``)."""
    sy_val = sx if sy is None else sy
    sz_val = sx if sz is None else sz
    if not (is_finite_number(sx) and is_finite_number(sy_val) and is_finite_number(sz_val)):
        raise ValueError("Scale factors must be finite.")
    ox, oy, oz = (origin.x, origin.y, origin.z) if origin is not None else (0.0, 0.0, 0.0)
    return [
        Landmark(
            ox + (lm.x - ox) * float(sx),
            oy + (lm.y - oy) * float(sy_val),
            oz + (lm.z - oz) * float(sz_val),
        )
        for lm in landmarks
    ]


def rotate_landmarks_2d(
    landmarks: Sequence[Landmark],
    angle_degrees: float,
    *,
    origin: Landmark | None = None,
) -> list[Landmark]:
    """Rotate landmarks in the XY plane by ``angle_degrees`` around ``origin``."""
    if not is_finite_number(angle_degrees):
        raise ValueError("angle_degrees must be finite.")
    rad = math.radians(float(angle_degrees))
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    ox, oy = (origin.x, origin.y) if origin is not None else (0.0, 0.0)
    rotated: list[Landmark] = []
    for lm in landmarks:
        dx = lm.x - ox
        dy = lm.y - oy
        rotated.append(
            Landmark(
                x=ox + dx * cos_a - dy * sin_a,
                y=oy + dx * sin_a + dy * cos_a,
                z=lm.z,
            )
        )
    return rotated


def normalize_landmarks(
    landmarks: Sequence[Landmark],
    *,
    anchor_index: int = 0,
    mode: str = "anchor",
    scale_pair: tuple[int, int] | None = None,
    reference_scale: float | None = None,
    eps: float = 1e-6,
) -> list[Landmark]:
    """Normalize landmarks by anchor/centroid translation and scale invariance.

    Modes:
    * ``"anchor"``: translate ``landmarks[anchor_index]`` to origin, then scale by
      ``reference_scale``, distance between ``scale_pair``, or max landmark norm.
    * ``"centroid"``: translate arithmetic mean to origin, then scale similarly.
    * ``"bbox"``: map bounding box into ``[0.0, 1.0]`` using max bounding dimension.
    """
    if not landmarks:
        return []
    for i, lm in enumerate(landmarks):
        _require_finite_landmark(lm, f"landmarks[{i}]")

    if reference_scale is not None:
        if not is_finite_number(reference_scale) or reference_scale <= 0.0:
            raise ValueError("reference_scale must be finite and positive.")

    norm_mode = mode.strip().lower()
    if norm_mode == "bbox":
        box = calculate_bbox(landmarks)
        span = max(box.x_max - box.x_min, box.y_max - box.y_min)
        denom = span if span > eps else 1.0
        return [
            Landmark(
                x=(lm.x - box.x_min) / denom,
                y=(lm.y - box.y_min) / denom,
                z=lm.z / denom,
            )
            for lm in landmarks
        ]

    if norm_mode == "centroid":
        n = float(len(landmarks))
        origin = Landmark(
            sum(lm.x for lm in landmarks) / n,
            sum(lm.y for lm in landmarks) / n,
            sum(lm.z for lm in landmarks) / n,
        )
    elif norm_mode == "anchor":
        if not (-len(landmarks) <= anchor_index < len(landmarks)):
            raise IndexError(f"anchor_index {anchor_index} out of range for {len(landmarks)} landmarks.")
        origin = landmarks[anchor_index]
    else:
        raise ValueError(f"Unsupported normalize_landmarks mode '{mode}'. Expected 'anchor', 'centroid', or 'bbox'.")

    shifted = translate_landmarks(landmarks, -origin.x, -origin.y, -origin.z)
    if reference_scale is not None:
        denom = float(reference_scale)
    elif scale_pair is not None:
        i0, i1 = scale_pair
        denom = distance_3d(landmarks[i0], landmarks[i1])
        if denom <= eps:
            denom = 1.0
    else:
        max_norm = max(vector_magnitude(lm) for lm in shifted)
        denom = max_norm if max_norm > eps else 1.0

    return scale_landmarks(shifted, 1.0 / denom)


def quaternion_from_axis_angle(axis: Sequence[float], angle_degrees: float) -> Quaternion:
    """Create unit quaternion ``(w, x, y, z)`` from axis vector and rotation angle in degrees."""
    if not is_finite_number(angle_degrees):
        raise ValueError("angle_degrees must be finite.")
    ux, uy, uz = vector_normalize(axis, dims=3)
    if ux == 0.0 and uy == 0.0 and uz == 0.0:
        return (1.0, 0.0, 0.0, 0.0)
    half = math.radians(float(angle_degrees)) * 0.5
    sin_h = math.sin(half)
    return (math.cos(half), ux * sin_h, uy * sin_h, uz * sin_h)


def rotate_vector_quaternion(v: Sequence[float] | Landmark, quat: Quaternion) -> Vec3:
    """Rotate 3D vector ``v`` using unit quaternion ``(w, x, y, z)``."""
    vx, vy, vz = _coerce_vec3(v, "v")
    w, qx, qy, qz = quat
    if not (is_finite_number(w) and is_finite_number(qx) and is_finite_number(qy) and is_finite_number(qz)):
        raise ValueError("Quaternion components must be finite.")
    q_norm = math.sqrt(w * w + qx * qx + qy * qy + qz * qz)
    if q_norm <= 1e-12:
        return (vx, vy, vz)
    w, qx, qy, qz = w / q_norm, qx / q_norm, qy / q_norm, qz / q_norm
    uv = cross_product((qx, qy, qz), (vx, vy, vz))
    uuv = cross_product((qx, qy, qz), uv)
    return (
        vx + 2.0 * (w * uv[0] + uuv[0]),
        vy + 2.0 * (w * uv[1] + uuv[1]),
        vz + 2.0 * (w * uv[2] + uuv[2]),
    )


def linear_interpolate_landmark(a: Landmark, b: Landmark, alpha: float) -> Landmark:
    """Linearly interpolate between finite landmarks ``a`` and ``b`` at ``alpha`` in ``[0, 1]``."""
    _require_finite_landmark(a, "a")
    _require_finite_landmark(b, "b")
    if not is_finite_number(alpha):
        raise ValueError("alpha must be finite.")
    t = float(alpha)
    return Landmark(
        x=a.x + (b.x - a.x) * t,
        y=a.y + (b.y - a.y) * t,
        z=a.z + (b.z - a.z) * t,
    )


def interpolate_missing_landmarks(
    sequence: Sequence[Sequence[Landmark] | None],
) -> list[list[Landmark] | None]:
    """Linearly fill interior ``None``/empty landmark gaps in a tracked sequence."""
    result: list[list[Landmark] | None] = [
        list(frame) if frame else None for frame in sequence
    ]
    n = len(result)
    valid_indices = [idx for idx, frame in enumerate(result) if frame is not None]
    if len(valid_indices) < 2:
        return result

    for prev_i, next_i in zip(valid_indices, valid_indices[1:]):
        gap = next_i - prev_i
        if gap <= 1:
            continue
        prev_frame = result[prev_i]
        next_frame = result[next_i]
        assert prev_frame is not None and next_frame is not None
        if len(prev_frame) != len(next_frame):
            continue
        for step in range(1, gap):
            alpha = step / float(gap)
            result[prev_i + step] = [
                linear_interpolate_landmark(a, b, alpha)
                for a, b in zip(prev_frame, next_frame)
            ]
    return result


def compute_velocity(prev: Landmark, curr: Landmark, dt: float) -> Vec3:
    """Return 3D velocity ``(vx, vy, vz)`` between ``prev`` and ``curr`` over ``dt > 0`` seconds."""
    if not is_finite_number(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive.")
    dx, dy, dz = vector_from_landmarks(prev, curr)
    inv_dt = 1.0 / float(dt)
    return (dx * inv_dt, dy * inv_dt, dz * inv_dt)


def compute_acceleration(
    v_prev: Sequence[float] | Landmark,
    v_curr: Sequence[float] | Landmark,
    dt: float,
) -> Vec3:
    """Return 3D acceleration ``(v_curr - v_prev) / dt`` for ``dt > 0``."""
    if not is_finite_number(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive.")
    dv = vector_sub(v_curr, v_prev)
    inv_dt = 1.0 / float(dt)
    return (dv[0] * inv_dt, dv[1] * inv_dt, dv[2] * inv_dt)


def compute_angular_velocity(prev_angle: float, curr_angle: float, dt: float) -> float:
    """Return shortest-arc angular velocity (degrees/second) for ``dt > 0``."""
    if not is_finite_number(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive.")
    return angular_difference(prev_angle, curr_angle) / float(dt)


@dataclass(frozen=True, slots=True)
class SkeletonTopology:
    """Configurable graph representation of joints, bone edges, chains, and anatomical groups."""

    name: str
    joints: Mapping[str, int]
    edges: tuple[tuple[int, int], ...]
    chains: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    groups: Mapping[str, tuple[int, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "joints", MappingProxyType(dict(self.joints)))
        object.__setattr__(self, "edges", tuple((int(a), int(b)) for a, b in self.edges))
        object.__setattr__(
            self,
            "chains",
            MappingProxyType({k: tuple(int(i) for i in v) for k, v in self.chains.items()}),
        )
        object.__setattr__(
            self,
            "groups",
            MappingProxyType({k: tuple(int(i) for i in v) for k, v in self.groups.items()}),
        )

    def edge_vectors(self, landmarks: Sequence[Landmark]) -> list[Vec3]:
        """Compute displacement vectors for each edge that lies in bounds."""
        vectors: list[Vec3] = []
        n = len(landmarks)
        for start_idx, end_idx in self.edges:
            if 0 <= start_idx < n and 0 <= end_idx < n:
                vectors.append(vector_from_landmarks(landmarks[start_idx], landmarks[end_idx]))
        return vectors

    def chain_angles(self, landmarks: Sequence[Landmark], chain_name: str) -> list[float]:
        """Compute interior 2D angles along a named landmark chain."""
        indices = self.chains.get(chain_name)
        if not indices or len(indices) < 3:
            return []
        n = len(landmarks)
        angles: list[float] = []
        for a, b, c in zip(indices, indices[1:], indices[2:]):
            if 0 <= a < n and 0 <= b < n and 0 <= c < n:
                angles.append(angle_2d(landmarks[a], landmarks[b], landmarks[c]))
        return angles


HAND_TOPOLOGY = SkeletonTopology(
    name="mediapipe_hand_21",
    joints={
        "wrist": 0,
        "thumb_cmc": 1,
        "thumb_mcp": 2,
        "thumb_ip": 3,
        "thumb_tip": 4,
        "index_mcp": 5,
        "index_pip": 6,
        "index_dip": 7,
        "index_tip": 8,
        "middle_mcp": 9,
        "middle_pip": 10,
        "middle_dip": 11,
        "middle_tip": 12,
        "ring_mcp": 13,
        "ring_pip": 14,
        "ring_dip": 15,
        "ring_tip": 16,
        "pinky_mcp": 17,
        "pinky_pip": 18,
        "pinky_dip": 19,
        "pinky_tip": 20,
    },
    edges=(
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17),
    ),
    chains={
        "thumb": (0, 1, 2, 3, 4),
        "index": (0, 5, 6, 7, 8),
        "middle": (0, 9, 10, 11, 12),
        "ring": (0, 13, 14, 15, 16),
        "pinky": (0, 17, 18, 19, 20),
    },
    groups={
        "palm": (0, 1, 5, 9, 13, 17),
        "tips": (4, 8, 12, 16, 20),
    },
)


POSE_TOPOLOGY = SkeletonTopology(
    name="mediapipe_pose_33",
    joints={
        "nose": 0,
        "left_shoulder": 11,
        "right_shoulder": 12,
        "left_elbow": 13,
        "right_elbow": 14,
        "left_wrist": 15,
        "right_wrist": 16,
        "left_hip": 23,
        "right_hip": 24,
        "left_knee": 25,
        "right_knee": 26,
        "left_ankle": 27,
        "right_ankle": 28,
    },
    edges=(
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28),
    ),
    chains={
        "left_arm": (11, 13, 15),
        "right_arm": (12, 14, 16),
        "left_leg": (23, 25, 27),
        "right_leg": (24, 26, 28),
    },
    groups={
        "torso": (11, 12, 23, 24),
        "arms": (11, 13, 15, 12, 14, 16),
        "legs": (23, 25, 27, 24, 26, 28),
    },
)


class BaseLandmarks(list[Landmark]):
    """Base list container for 3D landmarks with bounds-safe indexed lookup."""

    def _get_landmark(self, index: int) -> Landmark:
        """Return landmark at ``index``, or ``Landmark(0.0, 0.0, 0.0)`` if out of range."""
        if 0 <= index < len(self):
            return self[index]
        return Landmark(0.0, 0.0, 0.0)

    def to_tuples(self) -> list[Vec3]:
        """Return landmarks as ``(x, y, z)`` tuples."""
        return extract_landmarks(self)

    def bbox(self) -> BBox:
        """Return the axis-aligned bounding box enclosing these landmarks."""
        return calculate_bbox(self)


__all__ = [
    "BaseLandmarks",
    "HAND_TOPOLOGY",
    "POSE_TOPOLOGY",
    "Quaternion",
    "SkeletonTopology",
    "Vec3",
    "angle_2d",
    "angle_3d",
    "angular_difference",
    "bbox_iou",
    "bbox_to_roi",
    "calculate_bbox",
    "compute_acceleration",
    "compute_angular_velocity",
    "compute_velocity",
    "cross_product",
    "dist2d",
    "dist3d",
    "distance_2d",
    "distance_3d",
    "dot_product",
    "extract_landmarks",
    "filter_finite_landmarks",
    "interpolate_missing_landmarks",
    "is_finite_landmark",
    "is_finite_number",
    "linear_interpolate_landmark",
    "normalize_landmarks",
    "normalized_to_pixel",
    "pixel_to_normalized",
    "point_in_bbox",
    "quaternion_from_axis_angle",
    "rotate_landmarks_2d",
    "rotate_vector_quaternion",
    "scale_landmarks",
    "signed_angle_2d",
    "translate_landmarks",
    "vector_add",
    "vector_from_landmarks",
    "vector_magnitude",
    "vector_normalize",
    "vector_project",
    "vector_scale",
    "vector_sub",
]
