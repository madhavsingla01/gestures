"""Webcam input source with resolution/FPS configuration and optional reconnection."""

from __future__ import annotations

import math
import numbers
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from gestures.core.frame import Frame
from gestures.core.logger import get_logger
from gestures.input.base import BaseInput
from gestures.input.policies import (
    FrameRateLimiter,
    ReconnectPolicy,
    StreamConfig,
    apply_capture_properties,
    coerce_reconnect_policy,
    normalize_frame_image,
)

logger = get_logger(__name__)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _validate_positive_fps(value: Any, name: str = "fps") -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a positive finite number.")
    result = float(value)
    if (
        not math.isfinite(result)
        or result <= 0
        or result < sys.float_info.min
        or not math.isfinite(1.0 / result)
    ):
        raise ValueError(f"{name} must be a positive finite number.")
    return result


def _next_unique_path(prefix: str, ext: str) -> str:
    ts = int(time.time())
    candidate = f"{prefix}_{ts}.{ext}"
    if not Path(candidate).exists():
        return candidate
    idx = 1
    while True:
        candidate = f"{prefix}_{ts}_{idx}.{ext}"
        if not Path(candidate).exists():
            return candidate
        idx += 1


class Camera(BaseInput):
    """Live webcam input source supporting resolution/FPS config and auto-reconnect."""

    def __init__(
        self,
        camera_id: int | str | None = "auto",
        width: int = 640,
        height: int = 480,
        fps: float = 30,
        *,
        enforce_resolution: bool = False,
        enforce_fps: bool = False,
        reconnect: ReconnectPolicy | bool | None = None,
        config: StreamConfig | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__()
        default_flip = False
        if config is not None:
            width = config.width if config.width is not None else width
            height = config.height if config.height is not None else height
            fps = config.fps if config.fps is not None else fps
            enforce_resolution = config.enforce_resolution
            enforce_fps = config.enforce_fps
            default_flip = bool(config.flip)

        self.camera_id = camera_id
        self.width = _validate_positive_int(width, "width")
        self.height = _validate_positive_int(height, "height")
        self.fps = _validate_positive_fps(fps, "fps")
        self.enforce_resolution = bool(enforce_resolution)
        self.enforce_fps = bool(enforce_fps)
        self._default_flip = default_flip
        self.reconnect_policy = coerce_reconnect_policy(reconnect)
        self._sleeper = sleeper if sleeper is not None else time.sleep
        self._rate_limiter = FrameRateLimiter(
            self.fps if self.enforce_fps else None,
            sleeper=self._sleeper,
        )
        self.cap: Any = None
        self._frame_count = 0
        self.reconnect_count = 0
        self._display_active = False
        self._lock = threading.RLock()

    def configure(
        self,
        *,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        enforce_resolution: bool | None = None,
        enforce_fps: bool | None = None,
    ) -> Camera:
        """Update resolution and/or FPS settings, applying them immediately if active."""
        with self._lock:
            new_width = (
                _validate_positive_int(width, "width")
                if width is not None
                else self.width
            )
            new_height = (
                _validate_positive_int(height, "height")
                if height is not None
                else self.height
            )
            new_fps = (
                _validate_positive_fps(fps, "fps")
                if fps is not None
                else self.fps
            )
            new_enforce_resolution = (
                bool(enforce_resolution)
                if enforce_resolution is not None
                else self.enforce_resolution
            )
            new_enforce_fps = (
                bool(enforce_fps)
                if enforce_fps is not None
                else self.enforce_fps
            )
            new_rate_limiter = FrameRateLimiter(
                new_fps if new_enforce_fps else None,
                sleeper=self._sleeper,
            )

            self.width = new_width
            self.height = new_height
            self.fps = new_fps
            self.enforce_resolution = new_enforce_resolution
            self.enforce_fps = new_enforce_fps
            self._rate_limiter = new_rate_limiter

            if self.cap is not None and self.cap.isOpened():
                apply_capture_properties(
                    self.cap,
                    width=self.width,
                    height=self.height,
                    fps=self.fps,
                )
            return self

    def _open_capture_locked(self, *, reset_count: bool) -> None:
        if self.cap is not None:
            old_cap = self.cap
            self.cap = None
            try:
                old_cap.release()
            finally:
                pass
        if reset_count:
            self._frame_count = 0
        self._rate_limiter.reset()
        if self.camera_id == "auto" or self.camera_id is None:
            logger.info("Auto-detecting available camera...")
            self._auto_detect_camera()
        else:
            self.cap = cv2.VideoCapture(self.camera_id)

        if self.cap is None or not self.cap.isOpened():
            if self.cap is not None:
                bad_cap = self.cap
                self.cap = None
                try:
                    bad_cap.release()
                finally:
                    pass
            from gestures.core.exceptions import CameraError

            raise CameraError("auto" if self.camera_id is None else self.camera_id)

        try:
            apply_capture_properties(
                self.cap,
                width=self.width,
                height=self.height,
                fps=self.fps,
            )
        except Exception:
            if self.cap is not None:
                bad_cap = self.cap
                self.cap = None
                try:
                    bad_cap.release()
                finally:
                    pass
            raise

    def start(self) -> Camera:
        """Initializes and opens the camera capture."""
        with self._lock:
            self._closed = False
            self._open_capture_locked(reset_count=True)
            return self

    def _auto_detect_camera(self) -> None:
        """Internal helper to find the first working camera."""
        for i in range(5):
            cap = cv2.VideoCapture(i)
            try:
                if cap.isOpened():
                    success, _ = cap.read()
                    if success:
                        logger.info(f"Auto-detected working camera at ID: {i}")
                        self.camera_id = i
                        self.cap = cap
                        return
            finally:
                if self.cap is not cap:
                    cap.release()

        logger.warning("Standard camera indices failed. Trying DirectShow...")
        cap = cv2.VideoCapture(cv2.CAP_DSHOW)
        try:
            if cap.isOpened():
                success, _ = cap.read()
                if success:
                    logger.info("Auto-detected working camera using DirectShow backend.")
                    self.camera_id = cv2.CAP_DSHOW
                    self.cap = cap
                    return
        finally:
            if self.cap is not cap:
                cap.release()

        self.cap = None

    def _attempt_reconnect(self) -> bool:
        """Try reopening the camera according to :attr:`reconnect_policy`."""
        with self._lock:
            if not self.reconnect_policy.enabled or self._closed:
                return False
            saved_count = self._frame_count
            max_attempts = self.reconnect_policy.max_attempts

        for attempt in range(1, max_attempts + 1):
            with self._lock:
                if self._closed:
                    return False
                delay = self.reconnect_policy.delay_for_attempt(attempt)
            if delay > 0:
                self._sleeper(delay)
            with self._lock:
                if self._closed:
                    return False
                try:
                    self._open_capture_locked(reset_count=False)
                    self._frame_count = saved_count
                    self.reconnect_count += 1
                    cam_id = self.camera_id
                    logger.info(
                        f"Reconnected camera {cam_id} on attempt {attempt}."
                    )
                    return True
                except Exception as exc:
                    cam_id = self.camera_id
                    logger.warning(
                        f"Reconnect attempt {attempt}/{max_attempts} "
                        f"failed for camera {cam_id}: {exc}"
                    )
        return False

    def _grab_raw_frame(self) -> np.ndarray | None:
        with self._lock:
            if self.cap is None or self._closed:
                return None
            enforce_fps = self.enforce_fps
            rate_limiter = self._rate_limiter

        if enforce_fps:
            rate_limiter.wait_if_needed()

        with self._lock:
            if self.cap is None or self._closed:
                return None
            try:
                success, raw = self.cap.read()
            except Exception:
                success, raw = False, None

        if not success or raw is None:
            if not self._attempt_reconnect():
                return None
            with self._lock:
                if self.cap is None or self._closed:
                    return None
                try:
                    success, raw = self.cap.read()
                except Exception:
                    success, raw = False, None
            if not success or raw is None:
                return None

        return raw

    def read_frame(self, *, flip: bool | None = None) -> Frame | None:
        """Read a single :class:`Frame` from the camera, reconnecting if configured."""
        raw = self._grab_raw_frame()
        if raw is None:
            return None

        with self._lock:
            effective_flip = self._default_flip if flip is None else bool(flip)
            target_w = self.width if self.enforce_resolution else None
            target_h = self.height if self.enforce_resolution else None

        processed_img = normalize_frame_image(
            raw,
            width=target_w,
            height=target_h,
            flip=effective_flip,
        )
        with self._lock:
            if self._closed:
                return None
            frame_id = self._frame_count
            self._frame_count += 1
            fps_val = float(self.fps)
            cam_id = self.camera_id

        return Frame(
            image=processed_img,
            frame_id=frame_id,
            fps=fps_val,
            source=f"camera:{cam_id}" if isinstance(cam_id, int) else "camera",
        )

    def stop(self) -> None:
        """Releases the camera resources."""
        should_destroy = False
        with self._lock:
            self._closed = True
            cap = self.cap
            self.cap = None
            if self._display_active:
                self._display_active = False
                should_destroy = True
        try:
            if cap is not None:
                cap.release()
        finally:
            if should_destroy:
                cv2.destroyAllWindows()

    def run(
        self,
        process_fn: Callable[[Any], Any] | None = None,
        flip: bool | None = None,
        show_fps: bool = False,
        *,
        display: bool = True,
        max_frames: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Run the camera capture loop, optionally displaying a GUI window."""
        _ = kwargs
        if max_frames is not None:
            if (
                isinstance(max_frames, bool)
                or not isinstance(max_frames, numbers.Integral)
                or max_frames < 0
            ):
                raise ValueError("max_frames must be a non-negative integer or None.")
            max_frames = int(max_frames)

        self.start()
        with self._lock:
            effective_flip = self._default_flip if flip is None else bool(flip)
            cam_id = self.camera_id
            start_w = self.width
            start_h = self.height
            start_fps = self.fps
        logger.info(
            f"Camera started (ID: {cam_id}, Resolution: {start_w}x{start_h} @ {start_fps}fps)"
        )
        if display:
            logger.info(" - Press 'q' to quit.")
            logger.info(" - Press 's' to save a screenshot.")
            logger.info(" - Press 'r' to toggle video recording.")
            logger.info(" - Press 'SPACE' to pause/unpause.")
            logger.info(" - Press '=' (plus) / '-' to resize the display.")

        prev_time = time.time()
        is_paused = False
        is_recording = False
        video_writer = None
        scale_factor = 1.0
        last_frame = None
        frame_count = 0

        try:
            if display:
                cv2.namedWindow("Vision Framework Feed", cv2.WINDOW_NORMAL)
                with self._lock:
                    self._display_active = True
            while max_frames is None or frame_count < max_frames:
                with self._lock:
                    if self._closed:
                        break
                    target_w = self.width if self.enforce_resolution else None
                    target_h = self.height if self.enforce_resolution else None
                    current_fps = float(self.fps)

                if not is_paused:
                    raw = self._grab_raw_frame()
                    if raw is None:
                        with self._lock:
                            closed = self._closed
                        if not closed:
                            logger.warning(
                                "Failed to grab frame. Is the camera disconnected?"
                            )
                        break

                    raw = normalize_frame_image(
                        raw,
                        width=target_w,
                        height=target_h,
                        flip=effective_flip,
                    )

                    frame_obj = Frame(
                        image=raw,
                        frame_id=frame_count,
                        fps=current_fps,
                        source="camera",
                    )
                    frame_count += 1

                    if process_fn:
                        frame = process_fn(frame_obj)
                    else:
                        frame = raw

                    img_to_display = frame.image if isinstance(frame, Frame) else frame
                    has_displayable_img = (
                        img_to_display is not None
                        and getattr(img_to_display, "ndim", 0) >= 2
                        and getattr(img_to_display, "size", 0) > 0
                    )

                    if show_fps and has_displayable_img:
                        current_time = time.time()
                        fps_val = (
                            1 / (current_time - prev_time)
                            if current_time - prev_time > 0
                            else 0
                        )
                        prev_time = current_time
                        img_to_display = img_to_display.copy()
                        cv2.putText(
                            img_to_display,
                            f"FPS: {int(fps_val)}",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 0),
                            2,
                        )

                    if has_displayable_img:
                        last_frame = img_to_display.copy()
                    frame = img_to_display
                else:
                    frame = last_frame.copy() if last_frame is not None else None
                    if frame is not None:
                        cv2.putText(
                            frame,
                            "PAUSED",
                            (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 0, 255),
                            2,
                        )

                has_valid_frame = (
                    frame is not None
                    and getattr(frame, "ndim", 0) >= 2
                    and getattr(frame, "size", 0) > 0
                )

                if is_recording and has_valid_frame:
                    if video_writer is None:
                        h, w = frame.shape[:2]
                        filename = _next_unique_path("recording", "mp4")
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
                        writer = cv2.VideoWriter(
                            filename, fourcc, current_fps, (w, h)
                        )
                        if writer is None or not writer.isOpened():
                            if writer is not None:
                                writer.release()
                            is_recording = False
                            logger.warning(
                                f"Failed to open video writer for recording: {filename}"
                            )
                        else:
                            video_writer = writer
                            logger.info(f"Started recording: {filename}")

                    if video_writer is not None:
                        video_writer.write(frame)
                        frame = frame.copy()
                        cv2.circle(
                            frame, (frame.shape[1] - 30, 30), 10, (0, 0, 255), -1
                        )

                if not display:
                    continue

                if has_valid_frame:
                    if scale_factor != 1.0:
                        display_frame = cv2.resize(
                            frame, (0, 0), fx=scale_factor, fy=scale_factor
                        )
                    else:
                        display_frame = frame

                    cv2.imshow("Vision Framework Feed", display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s") and has_valid_frame:
                    filename = _next_unique_path("screenshot", "png")
                    cv2.imwrite(filename, frame)
                    logger.info(f"Screenshot saved as {filename}")
                elif key == ord(" "):
                    is_paused = not is_paused
                    if not is_paused:
                        prev_time = time.time()
                elif key == ord("r"):
                    is_recording = not is_recording
                    if not is_recording and video_writer is not None:
                        video_writer.release()
                        video_writer = None
                        logger.info("Recording saved and stopped.")
                elif key == ord("="):
                    scale_factor = round(scale_factor + 0.1, 1)
                    logger.debug(f"Display scale: {scale_factor}x")
                elif key == ord("-"):
                    scale_factor = max(0.1, round(scale_factor - 0.1, 1))
                    logger.debug(f"Display scale: {scale_factor}x")
        finally:
            if video_writer is not None:
                video_writer.release()
            self.stop()


__all__ = ["Camera"]
