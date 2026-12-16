"""Frame stream recording and deterministic replay utilities."""

from __future__ import annotations

from collections.abc import Callable
import json
import math
import numbers
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

from gestures.core.frame import Frame
from gestures.core.logger import get_logger
from gestures.input.base import BaseInput
from gestures.input.policies import _validate_finite_float, _validate_int

logger = get_logger(__name__)

_VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})


def _sanitize_fps(value: Any, fallback: float) -> float:
    if (
        not isinstance(value, bool)
        and isinstance(value, numbers.Real)
        and math.isfinite(float(value))
        and float(value) > 0.0
    ):
        return float(value)
    return fallback


def _validate_finite_timestamp(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError("frame.timestamp must be a finite real number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("frame.timestamp must be a finite number.")
    return result


class FrameRecorder:
    """Records :class:`Frame` streams to disk with metadata for deterministic replay."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        format: str = "auto",
        fps: float = 30.0,
        codec: str = "mp4v",
        image_format: str = "npy",
    ) -> None:
        try:
            path_str = os.fspath(output_path)
        except TypeError as exc:
            raise ValueError("output_path must be a non-empty string or PathLike.") from exc
        if not isinstance(path_str, str) or not path_str.strip():
            raise ValueError("output_path must be a non-empty string or PathLike.")

        fps_val = _validate_finite_float(fps, "fps", min_value=0.0, strict_positive=True)
        if fps_val < sys.float_info.min or not math.isfinite(1.0 / fps_val):
            raise ValueError(
                "fps must be a normal positive float with a finite reciprocal (1.0 / fps)."
            )

        if not isinstance(format, str):
            raise ValueError("format must be a string.")
        normalized_fmt = format.strip().lower()
        if normalized_fmt not in {"auto", "directory", "frames", "npz", "video"}:
            raise ValueError(
                f"Unsupported recording format {format!r}. "
                "Expected 'auto', 'directory', 'npz', or 'video'."
            )

        if not isinstance(image_format, str):
            raise ValueError("image_format must be a string.")
        img_fmt = image_format.strip().lower().lstrip(".")
        if img_fmt not in {"npy", "png"}:
            raise ValueError("image_format must be 'npy' or 'png'.")

        if not isinstance(codec, str):
            raise ValueError("codec must be a string.")

        self.output_path = Path(path_str)
        self.fps = fps_val
        self.codec = codec
        self.image_format = img_fmt
        if normalized_fmt == "auto":
            suffix = self.output_path.suffix.lower()
            if suffix == ".npz" and not self.output_path.is_dir():
                self.format = "npz"
            elif suffix in _VIDEO_EXTENSIONS and not self.output_path.is_dir():
                self.format = "video"
            elif suffix == "" or self.output_path.is_dir():
                self.format = "directory"
            else:
                raise ValueError(
                    f"Cannot infer recording format from path extension {self.output_path.suffix!r}."
                )
        elif normalized_fmt == "frames":
            self.format = "directory"
        else:
            self.format = normalized_fmt

        if self.format == "video" and (len(self.codec) != 4 or not self.codec.isascii()):
            raise ValueError(
                "codec must be a 4-character ASCII FourCC string for video format."
            )

        self._lock = threading.RLock()
        self._manifest: list[dict[str, Any]] = []
        self._npz_frames: list[np.ndarray] = []
        self._writer: Any = None
        self._video_size: tuple[int, int] | None = None
        self._closed = False
        self._frame_count = 0

        if self.format == "directory":
            self.output_path.mkdir(parents=True, exist_ok=True)
        elif self.format in {"npz", "video"}:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def frame_count(self) -> int:
        with self._lock:
            return self._frame_count

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def write(self, frame_or_image: Frame | np.ndarray) -> Frame:
        """Record a single :class:`Frame` or raw image array."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot write to a closed FrameRecorder.")

            if isinstance(frame_or_image, Frame):
                frame = frame_or_image
            else:
                if frame_or_image is None:
                    raise ValueError("Cannot record a None image.")
                arr = np.asarray(frame_or_image)
                frame = Frame.from_image(
                    arr,
                    source="recorded",
                    frame_id=self._frame_count,
                    fps=self.fps,
                )

            if frame.image is None:
                raise ValueError("Cannot record a Frame with image=None.")
            raw_img = np.asarray(frame.image)
            if (
                raw_img.ndim < 2
                or raw_img.size == 0
                or raw_img.shape[0] <= 0
                or raw_img.shape[1] <= 0
            ):
                raise ValueError("Cannot record an empty or <2D image array.")

            h, w = int(raw_img.shape[0]), int(raw_img.shape[1])
            entry_ts = _validate_finite_timestamp(frame.timestamp)
            entry_fps = _sanitize_fps(frame.fps, self.fps)
            record_idx = self._frame_count
            entry: dict[str, Any] = {
                "index": record_idx,
                "frame_id": int(frame.frame_id),
                "timestamp": entry_ts,
                "width": w,
                "height": h,
                "fps": entry_fps,
                "source": str(frame.source),
            }

            if self.format == "directory":
                if self.image_format == "png":
                    if raw_img.ndim not in (2, 3):
                        raise ValueError("PNG recording requires a 2D or 3D image array.")
                    if raw_img.ndim == 3 and raw_img.shape[2] not in (1, 3, 4):
                        raise ValueError("PNG recording requires 1, 3, or 4 channels.")
                    if raw_img.dtype not in (np.uint8, np.uint16):
                        raise ValueError("PNG recording requires uint8 or uint16 dtype.")
                filename = f"frame_{record_idx:06d}.{self.image_format}"
                target = self.output_path / filename
                if self.image_format == "npy":
                    np.save(target, raw_img)
                else:
                    if not cv2.imwrite(str(target), raw_img):
                        raise OSError(f"Failed to write frame image to {target}")
                entry["filename"] = filename
            elif self.format == "npz":
                self._npz_frames.append(raw_img.copy())
            else:
                if raw_img.dtype != np.uint8:
                    raise ValueError("Video recording requires uint8 image dtype.")
                if raw_img.ndim == 2:
                    video_img = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2BGR)
                elif raw_img.ndim == 3:
                    channels = raw_img.shape[2]
                    if channels == 3:
                        video_img = raw_img
                    elif channels == 1:
                        video_img = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2BGR)
                    elif channels == 4:
                        video_img = cv2.cvtColor(raw_img, cv2.COLOR_BGRA2BGR)
                    else:
                        raise ValueError(
                            f"Video recording requires 1, 3, or 4 channels, got {channels}."
                        )
                else:
                    raise ValueError("Video recording requires a 2D or 3D image array.")

                if self._video_size is None:
                    fourcc = cv2.VideoWriter_fourcc(*self.codec)  # type: ignore[attr-defined]
                    writer = cv2.VideoWriter(
                        str(self.output_path),
                        fourcc,
                        entry_fps,
                        (w, h),
                    )
                    if writer is None or not writer.isOpened():
                        if writer is not None:
                            try:
                                writer.release()
                            except Exception:
                                pass
                        self._writer = None
                        raise OSError(f"Failed to open VideoWriter for {self.output_path}")
                    self._writer = writer
                    self._video_size = (w, h)
                elif (w, h) != self._video_size:
                    raise ValueError(
                        f"Video frame dimensions {(w, h)} do not match initial dimensions {self._video_size}."
                    )
                self._writer.write(video_img)

            self._manifest.append(entry)
            self._frame_count += 1
            return frame

    def close(self) -> Path:
        """Flush metadata/archives and release writer handles idempotently."""
        with self._lock:
            if self._closed:
                return self.output_path

            if self.format == "directory":
                manifest_path = self.output_path / "manifest.json"
                manifest_path.write_text(
                    json.dumps({"format": "directory", "frames": self._manifest}, indent=2),
                    encoding="utf-8",
                )
            elif self.format == "npz":
                payload: dict[str, Any] = {
                    "manifest_json": np.array(
                        json.dumps({"format": "npz", "frames": self._manifest})
                    )
                }
                for idx, arr in enumerate(self._npz_frames):
                    payload[f"frame_{idx:06d}"] = arr
                np.savez_compressed(self.output_path, **payload)
                self._npz_frames.clear()
            else:
                if self._writer is not None:
                    try:
                        self._writer.release()
                    finally:
                        self._writer = None
                meta_path = Path(f"{self.output_path}.meta.json")
                meta_path.write_text(
                    json.dumps({"format": "video", "frames": self._manifest}, indent=2),
                    encoding="utf-8",
                )

            self._closed = True
            return self.output_path

    def __enter__(self) -> FrameRecorder:
        return self

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None:
        _ = (_exc_type, _exc_value, _traceback)
        self.close()


class FrameReplay(BaseInput):
    """Replays recorded frame archives or annotated videos with original metadata."""

    def __init__(
        self,
        input_path: str | Path,
        *,
        realtime: bool = False,
        speed: float = 1.0,
        loop: bool = False,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__()
        try:
            path_str = os.fspath(input_path)
        except TypeError as exc:
            raise ValueError("input_path must be a non-empty string or PathLike.") from exc
        if not isinstance(path_str, str) or not path_str.strip():
            raise ValueError("input_path must be a non-empty string or PathLike.")

        speed_val = _validate_finite_float(speed, "speed", min_value=0.0, strict_positive=True)
        if speed_val < sys.float_info.min or not math.isfinite(1.0 / speed_val):
            raise ValueError(
                "speed must be a normal positive float with a finite reciprocal (1.0 / speed)."
            )

        self.input_path = Path(path_str)
        self.realtime = bool(realtime)
        self.speed = speed_val
        self.loop = bool(loop)
        self._sleeper = sleeper if sleeper is not None else time.sleep
        self._mode: str = "directory"
        self._manifest: list[dict[str, Any]] = []
        self._npz_archive: Any = None
        self._video_cap: Any = None
        self._video_fps: float = 30.0
        self._index = 0
        self._prev_ts: float | None = None
        self._started = False
        self._lock = threading.RLock()
        self._display_active = False

    def start(self) -> FrameReplay:
        """Open the recording archive or video and load frame metadata."""
        self.stop()
        with self._lock:
            self._closed = False
            self._index = 0
            self._prev_ts = None
            self._video_fps = 30.0

            if self.input_path.is_dir():
                manifest_path = self.input_path / "manifest.json"
                if not manifest_path.is_file():
                    raise FileNotFoundError(f"Recording manifest not found: {manifest_path}")
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                self._manifest = list(data.get("frames", []))
                self._mode = "directory"
            elif self.input_path.is_file() and self.input_path.suffix.lower() == ".npz":
                archive = np.load(self.input_path, allow_pickle=False)
                try:
                    data = json.loads(str(archive["manifest_json"].item()))
                    self._manifest = list(data.get("frames", []))
                except Exception:
                    archive.close()
                    raise
                self._npz_archive = archive
                self._mode = "npz"
            elif self.input_path.is_file():
                meta_path = Path(f"{self.input_path}.meta.json")
                cap = cv2.VideoCapture(str(self.input_path))
                if not cap.isOpened():
                    cap.release()
                    if meta_path.is_file():
                        data = json.loads(meta_path.read_text(encoding="utf-8"))
                        frames_meta = list(data.get("frames", []))
                        if data.get("format") == "video" and frames_meta == []:
                            self._video_cap = None
                            self._manifest = []
                            self._mode = "video"
                            self._started = True
                            return self
                    raise FileNotFoundError(f"Failed to open recorded video: {self.input_path}")
                try:
                    self._video_fps = _sanitize_fps(cap.get(cv2.CAP_PROP_FPS), 30.0)
                    if meta_path.is_file():
                        data = json.loads(meta_path.read_text(encoding="utf-8"))
                        self._manifest = list(data.get("frames", []))
                    else:
                        self._manifest = []
                except Exception:
                    cap.release()
                    raise
                self._video_cap = cap
                self._mode = "video"
            else:
                meta_path = Path(f"{self.input_path}.meta.json")
                if meta_path.is_file():
                    data = json.loads(meta_path.read_text(encoding="utf-8"))
                    frames_meta = list(data.get("frames", []))
                    if data.get("format") == "video" and frames_meta == []:
                        self._video_cap = None
                        self._manifest = []
                        self._mode = "video"
                        self._started = True
                        return self
                raise FileNotFoundError(f"Recording not found: {self.input_path}")

            self._started = True
            return self

    def stop(self) -> None:
        """Close open video/archive resources."""
        with self._lock:
            self._closed = True
            self._started = False
            npz_archive = self._npz_archive
            self._npz_archive = None
            video_cap = self._video_cap
            self._video_cap = None
            should_destroy = self._display_active
            self._display_active = False

        try:
            if npz_archive is not None:
                try:
                    npz_archive.close()
                except Exception:
                    pass
            if video_cap is not None:
                video_cap.release()
        finally:
            if should_destroy:
                cv2.destroyAllWindows()

    def _compute_sleep_delta(
        self, ts: float, *, wrapped: bool = False, fps: float = 30.0
    ) -> float:
        if (
            isinstance(ts, bool)
            or not isinstance(ts, numbers.Real)
            or not math.isfinite(float(ts))
        ):
            return 0.0
        ts_val = float(ts)
        delta = 0.0
        if self.realtime and self._prev_ts is not None:
            if wrapped:
                safe_fps = _sanitize_fps(fps, 30.0)
                delta = (1.0 / safe_fps) / self.speed
            else:
                raw_delta = ts_val - self._prev_ts
                if math.isfinite(raw_delta):
                    delta = raw_delta / self.speed
        self._prev_ts = ts_val
        if not math.isfinite(delta) or delta <= 0.0:
            return 0.0
        return delta

    def _maybe_wait_realtime(
        self, ts: float, *, wrapped: bool = False, fps: float = 30.0
    ) -> None:
        delta = self._compute_sleep_delta(ts, wrapped=wrapped, fps=fps)
        if delta > 0:
            self._sleeper(delta)

    def read_frame(self) -> Frame | None:
        """Read the next recorded :class:`Frame` with preserved metadata."""
        sleep_delta = 0.0
        frame: Frame | None = None

        with self._lock:
            if not self._started or self._closed:
                return None

            if self._mode in {"directory", "npz"}:
                if not self._manifest:
                    return None
                wrapped = False
                if self._index >= len(self._manifest):
                    if not self.loop:
                        return None
                    self._index = 0
                    wrapped = True

                entry = self._manifest[self._index]
                idx = self._index
                self._index += 1

                if self._mode == "directory":
                    file_path = self.input_path / entry["filename"]
                    if file_path.suffix.lower() == ".npy":
                        img = np.load(file_path, allow_pickle=False)
                    else:
                        img = cv2.imread(str(file_path))
                        if img is None:
                            raise OSError(f"Failed to read recorded image: {file_path}")
                else:
                    if self._npz_archive is None:
                        return None
                    img = self._npz_archive[f"frame_{idx:06d}"]

                fps_val = _sanitize_fps(entry.get("fps", 30.0), 30.0)
                if "timestamp" in entry:
                    raw_ts = entry["timestamp"]
                    ts = (
                        float(raw_ts)
                        if not isinstance(raw_ts, bool) and isinstance(raw_ts, numbers.Real)
                        else (float(idx) / fps_val)
                    )
                    sleep_delta = self._compute_sleep_delta(
                        raw_ts, wrapped=wrapped, fps=fps_val
                    )
                else:
                    ts = float(idx) / fps_val
                    sleep_delta = self._compute_sleep_delta(
                        ts, wrapped=wrapped, fps=fps_val
                    )
                frame = Frame(
                    image=img,
                    frame_id=int(entry.get("frame_id", idx)),
                    timestamp=ts,
                    width=int(entry.get("width", img.shape[1])),
                    height=int(entry.get("height", img.shape[0])),
                    fps=fps_val,
                    source=str(entry.get("source", "replay")),
                )
            else:
                if self._video_cap is None:
                    return None
                wrapped = False
                success, raw = self._video_cap.read()
                if not success or raw is None:
                    if self.loop and self._index > 0:
                        self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self._index = 0
                        wrapped = True
                        success, raw = self._video_cap.read()
                        if not success or raw is None:
                            return None
                    else:
                        return None

                idx = self._index
                self._index += 1
                meta = self._manifest[idx] if idx < len(self._manifest) else {}
                fps_val = _sanitize_fps(meta.get("fps", self._video_fps), self._video_fps)
                if "timestamp" in meta:
                    raw_ts = meta["timestamp"]
                    ts = (
                        float(raw_ts)
                        if not isinstance(raw_ts, bool) and isinstance(raw_ts, numbers.Real)
                        else (float(idx) / fps_val)
                    )
                    sleep_delta = self._compute_sleep_delta(
                        raw_ts, wrapped=wrapped, fps=fps_val
                    )
                else:
                    ts = float(idx) / fps_val
                    sleep_delta = self._compute_sleep_delta(
                        ts, wrapped=wrapped, fps=fps_val
                    )
                frame = Frame(
                    image=raw,
                    frame_id=int(meta.get("frame_id", idx)),
                    timestamp=ts,
                    width=int(meta.get("width", raw.shape[1])),
                    height=int(meta.get("height", raw.shape[0])),
                    fps=fps_val,
                    source=str(meta.get("source", "replay")),
                )

        if sleep_delta > 0:
            self._sleeper(sleep_delta)
            with self._lock:
                if self._closed or not self._started:
                    return None

        return frame

    def run(
        self,
        process_fn: Callable[[Any], Any] | None = None,
        *,
        display: bool = False,
        max_frames: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Replay recorded frames into ``process_fn`` with optional display."""
        _ = kwargs
        if max_frames is not None:
            max_frames = _validate_int(max_frames, "max_frames", min_value=0)
        self.start()
        count = 0
        try:
            if display:
                cv2.namedWindow("Replay Feed", cv2.WINDOW_NORMAL)
                with self._lock:
                    self._display_active = True
            while max_frames is None or count < max_frames:
                frame = self.read_frame()
                if frame is None:
                    break
                count += 1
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
                    cv2.imshow("Replay Feed", img)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
        finally:
            self.stop()


__all__ = ["FrameRecorder", "FrameReplay"]
