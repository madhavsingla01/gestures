"""Per-track exponential and One Euro temporal signal smoothing filters."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math

from gestures.core.geometry import is_finite_landmark, is_finite_number
from gestures.core.types import Landmark


def _smoothing_alpha(dt: float, cutoff: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class ExponentialFilter:
    """Simple stateful exponential moving-average filter for scalar signals."""

    def __init__(self, alpha: float = 0.5) -> None:
        if not is_finite_number(alpha) or not (0.0 < float(alpha) <= 1.0):
            raise ValueError("alpha must be finite and within (0.0, 1.0].")
        self.alpha = float(alpha)
        self._value: float | None = None

    @property
    def initialized(self) -> bool:
        """Whether at least one sample has been filtered."""
        return self._value is not None

    def filter(self, value: float, timestamp: float | None = None) -> float:
        """Filter one scalar sample; ignores ``timestamp`` after validating finiteness."""
        if not is_finite_number(value):
            raise ValueError("value must be a finite number.")
        if timestamp is not None and not is_finite_number(timestamp):
            raise ValueError("timestamp must be finite when supplied.")
        x = float(value)
        if self._value is None:
            self._value = x
        else:
            self._value = self.alpha * x + (1.0 - self.alpha) * self._value
        return self._value

    def reset(self) -> None:
        """Clear filter state."""
        self._value = None


class OneEuroFilter:
    """Speed-adaptive low-pass filter (Casiez et al., 2012) for jitter-free tracking."""

    def __init__(
        self,
        *,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ) -> None:
        if not is_finite_number(min_cutoff) or float(min_cutoff) <= 0.0:
            raise ValueError("min_cutoff must be finite and positive.")
        if not is_finite_number(beta) or float(beta) < 0.0:
            raise ValueError("beta must be finite and non-negative.")
        if not is_finite_number(d_cutoff) or float(d_cutoff) <= 0.0:
            raise ValueError("d_cutoff must be finite and positive.")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def filter(self, value: float, timestamp: float) -> float:
        """Filter ``value`` at monotonic ``timestamp`` (seconds)."""
        if not is_finite_number(value):
            raise ValueError("value must be a finite number.")
        if not is_finite_number(timestamp):
            raise ValueError("timestamp must be a finite number.")

        x = float(value)
        t = float(timestamp)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x

        dt = t - self._t_prev
        if dt <= 0.0:
            return self._x_prev

        dx = (x - self._x_prev) / dt
        a_d = _smoothing_alpha(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_alpha(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat

    def reset(self) -> None:
        """Reset all stored filter state."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


class PerTrackLandmarkFilter:
    """Maintain isolated 3D landmark filters independently per ``track_id``."""

    def __init__(
        self,
        filter_factory: Callable[[], ExponentialFilter | OneEuroFilter] | None = None,
    ) -> None:
        self._factory = filter_factory or (lambda: OneEuroFilter())
        self._tracks: dict[int, list[tuple[ExponentialFilter | OneEuroFilter, ExponentialFilter | OneEuroFilter, ExponentialFilter | OneEuroFilter]]] = {}

    def update(
        self,
        track_id: int,
        landmarks: Sequence[Landmark],
        *,
        timestamp: float,
    ) -> list[Landmark]:
        """Smooth ``landmarks`` for ``track_id`` at ``timestamp``."""
        if not is_finite_number(timestamp):
            raise ValueError("timestamp must be finite.")
        if not landmarks:
            return []

        per_joint = self._tracks.get(track_id)
        if per_joint is None or len(per_joint) != len(landmarks):
            per_joint = [
                (self._factory(), self._factory(), self._factory())
                for _ in range(len(landmarks))
            ]
            self._tracks[track_id] = per_joint

        smoothed: list[Landmark] = []
        for idx, (lm, (fx, fy, fz)) in enumerate(zip(landmarks, per_joint)):
            if not is_finite_landmark(lm):
                raise ValueError(f"landmarks[{idx}] coordinates must be finite.")
            smoothed.append(
                Landmark(
                    x=fx.filter(lm.x, timestamp),
                    y=fy.filter(lm.y, timestamp),
                    z=fz.filter(lm.z, timestamp),
                )
            )
        return smoothed

    def active_tracks(self) -> tuple[int, ...]:
        """Return currently tracked IDs holding filter state."""
        return tuple(self._tracks.keys())

    def drop_track(self, track_id: int) -> None:
        """Remove filter state belonging to ``track_id``."""
        self._tracks.pop(track_id, None)

    def reset(self) -> None:
        """Drop state for all tracks."""
        self._tracks.clear()


__all__ = [
    "ExponentialFilter",
    "OneEuroFilter",
    "PerTrackLandmarkFilter",
]
