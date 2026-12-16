"""Batch input sources for image directories and multiple video files."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
import glob
import math
import numbers
import os
from pathlib import Path
import sys
import threading
from typing import Any

import cv2

from gestures.core.frame import Frame
from gestures.core.logger import get_logger
from gestures.input.base import BaseInput
from gestures.input.policies import (
    _validate_finite_float,
    _validate_int,
    normalize_frame_image,
)
from gestures.input.video import Video

logger = get_logger(__name__)

DEFAULT_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
DEFAULT_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def _validate_non_negative_fps(value: Any, name: str) -> float:
    result = _validate_finite_float(value, name, min_value=0.0)
    if result > 0.0 and (result < sys.float_info.min or not math.isfinite(1.0 / result)):
        raise ValueError(
            f"{name} must be 0 or a normal positive float with a finite reciprocal (1.0 / {name})."
        )
    return result


def _validate_path_str(value: Any, name: str) -> str:
    try:
        path_str = os.fspath(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be a string or PathLike.") from exc
    if not isinstance(path_str, str):
        raise TypeError(f"{name} must be a string or PathLike[str].")
    if not path_str.strip():
        raise ValueError(f"{name} must be a non-empty path.")
    return path_str


class ImageDirectory(BaseInput):
    """Input source that streams or batch-processes images from a directory."""

    def __init__(
        self,
        directory: str | Path,
        *,
        recursive: bool = False,
        extensions: Sequence[str] = DEFAULT_IMAGE_EXTENSIONS,
        sort: bool = True,
        width: int | None = None,
        height: int | None = None,
        fps: float = 0.0,
        loop: bool = False,
        on_error: str = "skip",
    ) -> None:
        super().__init__()
        dir_str = _validate_path_str(directory, "directory")
        self.width = _validate_int(width, "width", min_value=1) if width is not None else None
        self.height = _validate_int(height, "height", min_value=1) if height is not None else None
        self.fps = _validate_non_negative_fps(fps, "fps")
        if on_error not in {"skip", "raise"}:
            raise ValueError("on_error must be 'skip' or 'raise'.")

        self.directory = Path(dir_str)
        self.recursive = bool(recursive)
        self.extensions = tuple(
            ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            for ext in extensions
        )
        self.sort = bool(sort)
        self.loop = bool(loop)
        self.on_error = on_error
        self.files: list[Path] = []
        self._index = 0
        self._frame_count = 0
        self._started = False
        self._saw_frame_in_pass = False
        self._display_active = False
        self._lock = threading.RLock()

    def _scan_files(self) -> list[Path]:
        if not self.directory.is_dir():
            raise FileNotFoundError(f"Image directory not found: {self.directory}")
        iterator = self.directory.rglob("*") if self.recursive else self.directory.iterdir()
        matched = [
            path
            for path in iterator
            if path.is_file() and path.suffix.lower() in self.extensions
        ]
        if self.sort:
            matched.sort()
        return matched

    def start(self) -> ImageDirectory:
        """Scan the target directory and reset iteration index."""
        with self._lock:
            self._closed = False
            self.files = self._scan_files()
            self._index = 0
            self._frame_count = 0
            self._saw_frame_in_pass = False
            self._started = True
            return self

    def stop(self) -> None:
        """Stop directory playback and close display windows if opened by run()."""
        with self._lock:
            self._closed = True
            self._started = False
            should_destroy = self._display_active
            self._display_active = False
        if should_destroy:
            cv2.destroyAllWindows()

    @property
    def current_path(self) -> Path | None:
        with self._lock:
            if 0 <= self._index - 1 < len(self.files):
                return self.files[self._index - 1]
            return None

    def read_frame(self) -> Frame | None:
        """Read the next valid image as a :class:`Frame`."""
        with self._lock:
            if not self._started or self._closed or not self.files:
                return None

            attempts = 0
            total_files = len(self.files)
            while True:
                if self._index >= total_files:
                    if self.loop and self._saw_frame_in_pass:
                        self._index = 0
                        self._saw_frame_in_pass = False
                    else:
                        return None

                path = self.files[self._index]
                self._index += 1
                raw = cv2.imread(str(path))
                if (
                    raw is None
                    or getattr(raw, "ndim", 0) < 2
                    or getattr(raw, "size", 0) == 0
                    or raw.shape[0] <= 0
                    or raw.shape[1] <= 0
                ):
                    if self.on_error == "raise":
                        raise OSError(f"Failed to decode image file: {path}")
                    logger.warning(f"Skipping unreadable image: {path}")
                    attempts += 1
                    if attempts >= total_files:
                        return None
                    if self._index >= total_files and not self.loop:
                        return None
                    continue

                img = normalize_frame_image(raw, width=self.width, height=self.height)
                self._saw_frame_in_pass = True
                frame = Frame(
                    image=img,
                    frame_id=self._frame_count,
                    fps=self.fps,
                    source=f"image_dir:{path.name}",
                )
                self._frame_count += 1
                return frame

    def process_all(
        self,
        process_fn: Callable[[Frame], Any] | None = None,
        *,
        max_frames: int | None = None,
    ) -> list[Any]:
        """Synchronously process all directory images without GUI display."""
        if max_frames is not None:
            _validate_int(max_frames, "max_frames", min_value=0)
        self.start()
        results: list[Any] = []
        try:
            for frame in self.iter_frames(max_frames=max_frames, auto_start=False):
                results.append(process_fn(frame) if process_fn is not None else frame)
        finally:
            self.stop()
        return results

    def run(
        self,
        process_fn: Callable[[Any], Any] | None = None,
        *,
        display: bool = False,
        max_frames: int | None = None,
        wait_ms: int = 1,
        **kwargs: Any,
    ) -> None:
        """Run through the directory, forwarding each :class:`Frame` to ``process_fn``."""
        _ = kwargs
        validated_max_frames = (
            _validate_int(max_frames, "max_frames", min_value=0)
            if max_frames is not None
            else None
        )
        clamped_wait_ms = min(2**31 - 1, _validate_int(wait_ms, "wait_ms", min_value=0))
        self.start()
        processed = 0
        try:
            if display:
                cv2.namedWindow("Image Directory Feed", cv2.WINDOW_NORMAL)
                with self._lock:
                    self._display_active = True
            while validated_max_frames is None or processed < validated_max_frames:
                frame = self.read_frame()
                if frame is None:
                    break
                processed += 1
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
                    cv2.imshow("Image Directory Feed", img)
                if (cv2.waitKey(clamped_wait_ms) & 0xFF) == ord("q"):
                    break
        finally:
            self.stop()


@dataclass(frozen=True, slots=True)
class VideoBatchItemResult:
    """Summary of processing one video file within :class:`BatchVideoProcessor`."""

    filepath: Path
    frames_processed: int
    outputs: list[Any]
    output_path: Path | None = None
    error: str | None = None


class BatchVideoProcessor(BaseInput):
    """Processes multiple video files from a directory, glob, or path sequence."""

    def __init__(
        self,
        sources: str | Path | Sequence[str | Path],
        *,
        recursive: bool = False,
        extensions: Sequence[str] = DEFAULT_VIDEO_EXTENSIONS,
        max_fps: float = 30.0,
        width: int | None = None,
        height: int | None = None,
        frame_step: int = 1,
        max_frames_per_video: int | None = None,
        enforce_fps: bool = False,
        on_error: str = "raise",
        video_factory: Callable[..., BaseInput] | None = None,
    ) -> None:
        super().__init__()
        if isinstance(sources, (str, os.PathLike)):
            _validate_path_str(sources, "sources")
        elif isinstance(sources, Sequence) and not isinstance(sources, (bytes, bytearray)):
            if len(sources) == 0:
                raise ValueError("sources must not be empty.")
            for item in sources:
                _validate_path_str(item, "sources item")
        else:
            raise TypeError("sources must be a non-empty path or sequence of paths.")

        self.width = _validate_int(width, "width", min_value=1) if width is not None else None
        self.height = _validate_int(height, "height", min_value=1) if height is not None else None
        self.max_fps = _validate_non_negative_fps(max_fps, "max_fps")
        self.frame_step = _validate_int(frame_step, "frame_step", min_value=1)
        self.max_frames_per_video = (
            _validate_int(max_frames_per_video, "max_frames_per_video", min_value=0)
            if max_frames_per_video is not None
            else None
        )
        if on_error not in {"skip", "raise"}:
            raise ValueError("on_error must be 'skip' or 'raise'.")

        self._raw_sources = sources
        self.recursive = bool(recursive)
        self.extensions = tuple(
            ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            for ext in extensions
        )
        self.enforce_fps = bool(enforce_fps)
        self.on_error = on_error
        self._video_factory = video_factory
        self.files: list[Path] = []
        self._file_index = 0
        self._current_video: BaseInput | None = None
        self._current_video_frames = 0
        self._current_video_frames_seen = 0
        self._global_frame_id = 0
        self._started = False
        self._display_active = False
        self._lock = threading.RLock()

    def _resolve_files(self) -> list[Path]:
        if isinstance(self._raw_sources, (str, os.PathLike)):
            raw_str = os.fspath(self._raw_sources)
            path = Path(raw_str)
            if path.is_dir():
                iterator = path.rglob("*") if self.recursive else path.iterdir()
                matched = sorted(
                    p for p in iterator if p.is_file() and p.suffix.lower() in self.extensions
                )
                return matched
            if glob.has_magic(raw_str):
                return [
                    Path(p)
                    for p in sorted(glob.glob(raw_str, recursive=self.recursive))
                    if Path(p).is_file()
                ]
            return [path]
        return [Path(os.fspath(p)) for p in self._raw_sources]

    def _make_video(self, path: Path) -> BaseInput:
        if self._video_factory is not None:
            return self._video_factory(
                str(path),
                max_fps=self.max_fps,
                width=self.width,
                height=self.height,
                enforce_fps=self.enforce_fps,
            )
        return Video(
            str(path),
            loop=False,
            max_fps=self.max_fps,
            width=self.width,
            height=self.height,
            enforce_fps=self.enforce_fps,
        )

    def start(self) -> BatchVideoProcessor:
        """Resolve all video paths and prepare batch iteration."""
        with self._lock:
            self.stop()
            self._closed = False
            self.files = self._resolve_files()
            self._file_index = 0
            self._global_frame_id = 0
            self._current_video = None
            self._current_video_frames = 0
            self._current_video_frames_seen = 0
            self._started = True
            return self

    def stop(self) -> None:
        """Close the currently open video source if any."""
        with self._lock:
            self._closed = True
            self._started = False
            vid = self._current_video
            self._current_video = None
            should_destroy = self._display_active
            self._display_active = False
        try:
            if vid is not None:
                vid.close()
        finally:
            if should_destroy:
                cv2.destroyAllWindows()

    def _open_next_video(self) -> bool:
        if self._current_video is not None:
            try:
                self._current_video.close()
            finally:
                self._current_video = None

        while self._file_index < len(self.files):
            path = self.files[self._file_index]
            self._file_index += 1
            video: BaseInput | None = None
            try:
                video = self._make_video(path)
                video.start()
                self._current_video = video
                self._current_video_frames = 0
                self._current_video_frames_seen = 0
                return True
            except Exception as exc:
                if video is not None:
                    try:
                        video.close()
                    except Exception:
                        pass
                if self.on_error == "raise":
                    raise
                logger.warning(f"Skipping unreadable video '{path}': {exc}")
        return False

    def read_frame(self) -> Frame | None:
        """Read the next frame across the queued batch of videos."""
        with self._lock:
            if not self._started or self._closed or self.max_frames_per_video == 0:
                return None

            while True:
                if self._current_video is None:
                    if not self._open_next_video():
                        return None

                if (
                    self.max_frames_per_video is not None
                    and self._current_video_frames >= self.max_frames_per_video
                ):
                    if not self._open_next_video():
                        return None
                    continue

                assert self._current_video is not None
                try:
                    raw_frame = self._current_video.read_frame()
                except Exception as exc:
                    current_path = self.files[self._file_index - 1]
                    try:
                        self._current_video.close()
                    finally:
                        self._current_video = None
                    if self.on_error == "raise":
                        raise
                    logger.warning(f"Error reading video '{current_path}': {exc}")
                    continue

                if raw_frame is None:
                    if not self._open_next_video():
                        return None
                    continue

                # Honor frame_step by skipping intermediate frames within the active video.
                step_idx = self._current_video_frames_seen
                self._current_video_frames_seen += 1
                if step_idx % self.frame_step != 0:
                    continue

                self._current_video_frames += 1
                current_path = self.files[self._file_index - 1]
                frame = Frame(
                    image=raw_frame.image,
                    frame_id=self._global_frame_id,
                    timestamp=raw_frame.timestamp,
                    width=raw_frame.width,
                    height=raw_frame.height,
                    fps=raw_frame.fps,
                    source=f"video_batch:{current_path.name}",
                )
                self._global_frame_id += 1
                return frame

    def iter_videos(self) -> Iterator[tuple[Path, BaseInput]]:
        """Yield ``(path, opened_video)`` pairs cleanly, closing each after consumption."""
        self.start()
        with self._lock:
            files = list(self.files)
        try:
            for path in files:
                with self._lock:
                    if self._closed:
                        break
                video: BaseInput | None = None
                try:
                    video = self._make_video(path)
                    video.start()
                except Exception as exc:
                    if video is not None:
                        try:
                            video.close()
                        except Exception:
                            pass
                    if self.on_error == "raise":
                        raise
                    logger.warning(f"Skipping unreadable video '{path}': {exc}")
                    continue
                try:
                    yield path, video
                finally:
                    video.close()
        finally:
            self.stop()

    def process_all(
        self,
        process_fn: Callable[[Frame], Any] | None = None,
        *,
        output_dir: str | Path | None = None,
        save_annotated: bool = False,
    ) -> list[VideoBatchItemResult]:
        """Process every video file in the batch and return per-video summaries."""
        out_root = Path(output_dir) if output_dir is not None else None
        if out_root is not None and save_annotated:
            out_root.mkdir(parents=True, exist_ok=True)

        used_out_paths: set[Path] = set()
        results: list[VideoBatchItemResult] = []
        self.start()
        with self._lock:
            files = list(self.files)
        try:
            for path in files:
                with self._lock:
                    if self._closed:
                        break
                if self.max_frames_per_video == 0:
                    results.append(
                        VideoBatchItemResult(
                            filepath=path,
                            frames_processed=0,
                            outputs=[],
                            output_path=None,
                        )
                    )
                    continue

                video: BaseInput | None = None
                outputs: list[Any] = []
                writer: Any = None
                out_path: Path | None = None
                frames_seen = 0
                frames_processed = 0
                try:
                    video = self._make_video(path)
                    video.start()
                    while (
                        self.max_frames_per_video is None
                        or frames_processed < self.max_frames_per_video
                    ):
                        with self._lock:
                            if self._closed:
                                break
                        frame = video.read_frame()
                        if frame is None:
                            break
                        idx = frames_seen
                        frames_seen += 1
                        if idx % self.frame_step != 0:
                            continue

                        result = process_fn(frame) if process_fn is not None else frame
                        outputs.append(result)
                        frames_processed += 1

                        if save_annotated and out_root is not None:
                            img = result.image if isinstance(result, Frame) else result
                            if (
                                img is not None
                                and getattr(img, "ndim", 0) >= 2
                                and getattr(img, "size", 0) > 0
                            ):
                                if writer is None:
                                    h, w = img.shape[:2]
                                    candidate = out_root / f"{path.stem}_processed.mp4"
                                    suffix_idx = 1
                                    while candidate in used_out_paths:
                                        candidate = (
                                            out_root
                                            / f"{path.stem}_{suffix_idx}_processed.mp4"
                                        )
                                        suffix_idx += 1

                                    raw_fps = getattr(frame, "fps", 0.0)
                                    if (
                                        not isinstance(raw_fps, bool)
                                        and isinstance(raw_fps, numbers.Real)
                                        and math.isfinite(float(raw_fps))
                                        and float(raw_fps) > 0.0
                                    ):
                                        writer_fps = float(raw_fps)
                                    elif self.max_fps > 0.0:
                                        writer_fps = self.max_fps
                                    else:
                                        writer_fps = 30.0

                                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
                                    candidate_writer = cv2.VideoWriter(
                                        str(candidate), fourcc, writer_fps, (w, h)
                                    )
                                    if candidate_writer is None or not candidate_writer.isOpened():
                                        if candidate_writer is not None:
                                            candidate_writer.release()
                                        raise OSError(
                                            f"Failed to open VideoWriter for: {candidate}"
                                        )
                                    writer = candidate_writer
                                    out_path = candidate
                                    used_out_paths.add(candidate)
                                writer.write(img)

                    results.append(
                        VideoBatchItemResult(
                            filepath=path,
                            frames_processed=frames_processed,
                            outputs=outputs,
                            output_path=out_path,
                        )
                    )
                except Exception as exc:
                    if self.on_error == "raise":
                        raise
                    results.append(
                        VideoBatchItemResult(
                            filepath=path,
                            frames_processed=frames_processed,
                            outputs=outputs,
                            output_path=out_path,
                            error=str(exc),
                        )
                    )
                finally:
                    if writer is not None:
                        writer.release()
                    if video is not None:
                        video.close()
        finally:
            self.stop()
        return results

    def run(
        self,
        process_fn: Callable[[Any], Any] | None = None,
        *,
        display: bool = False,
        max_frames: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Iterate through all frames across all videos in the batch."""
        _ = kwargs
        validated_max_frames = (
            _validate_int(max_frames, "max_frames", min_value=0)
            if max_frames is not None
            else None
        )
        self.start()
        count = 0
        try:
            if display:
                cv2.namedWindow("Batch Video Feed", cv2.WINDOW_NORMAL)
                with self._lock:
                    self._display_active = True
            while validated_max_frames is None or count < validated_max_frames:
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
                    cv2.imshow("Batch Video Feed", img)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
        finally:
            self.stop()


__all__ = [
    "DEFAULT_IMAGE_EXTENSIONS",
    "DEFAULT_VIDEO_EXTENSIONS",
    "ImageDirectory",
    "VideoBatchItemResult",
    "BatchVideoProcessor",
]
