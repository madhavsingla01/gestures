import cv2
import time
from gestures.core.logger import get_logger
from gestures.core.frame import Frame
from gestures.input.base import BaseInput

logger = get_logger(__name__)


class Camera(BaseInput):
    def __init__(self, camera_id="auto", width=640, height=480, fps=30):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None

    def start(self):
        """Initializes and opens the camera capture."""
        if self.camera_id == "auto" or self.camera_id is None:
            logger.info("Auto-detecting available camera...")
            self._auto_detect_camera()
        else:
            self.cap = cv2.VideoCapture(self.camera_id)

        if self.cap is None or not self.cap.isOpened():
            if self.cap is not None:
                self.cap.release()
            self.cap = None
            from gestures.core.exceptions import CameraError
            raise CameraError(self.camera_id)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        return self

    def _auto_detect_camera(self):
        """Internal helper to find the first working camera."""
        # Try standard indices first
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

        # If standard indices fail, try DirectShow (Windows specific fix)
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

    def stop(self):
        """Releases the camera resources."""
        if self.cap is not None:
            try:
                self.cap.release()
            finally:
                self.cap = None
        cv2.destroyAllWindows()

    def run(self, process_fn=None, flip=False, show_fps=False):
        """
        Runs the main camera loop. Handles reading frames, showing the window, and quitting.

        Args:
            process_fn (callable): A function that takes a frame and returns a frame to display.
                                   If None, the raw frame is displayed.
            flip (bool): Whether to flip the frame horizontally for a mirror effect.
            show_fps (bool): Whether to overlay the frames per second on the video.
        """
        self.start()
        logger.info(f"Camera started (ID: {self.camera_id}, Resolution: {self.width}x{self.height} @ {self.fps}fps)")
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
            cv2.namedWindow("Vision Framework Feed", cv2.WINDOW_NORMAL)
            while True:
                if not is_paused:
                    success, raw = self.cap.read()
                    if not success:
                        logger.warning("Failed to grab frame. Is the camera disconnected?")
                        break

                    if flip:
                        raw = cv2.flip(raw, 1)

                    # Wrap in a Frame object with metadata
                    frame_obj = Frame(
                        image=raw,
                        frame_id=frame_count,
                        fps=float(self.fps),
                        source="camera",
                    )
                    frame_count += 1

                    # If a processing function is provided
                    if process_fn:
                        frame = process_fn(frame_obj)
                    else:
                        frame = raw

                    # Unpack image array if a Frame object was returned
                    img_to_display = frame.image if isinstance(frame, Frame) else frame

                    # Calculate and display FPS
                    if show_fps:
                        current_time = time.time()
                        fps = (
                            1 / (current_time - prev_time)
                            if current_time - prev_time > 0
                            else 0
                        )
                        prev_time = current_time
                        cv2.putText(
                            img_to_display,
                            f"FPS: {int(fps)}",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 0),
                            2,
                        )

                    last_frame = img_to_display.copy()
                    frame = img_to_display
                else:
                    # When paused, use the last captured frame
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

                if frame is None:
                    continue

                # Handle Video Recording
                if is_recording:
                    if video_writer is None:
                        h, w = frame.shape[:2]
                        filename = f"recording_{int(time.time())}.mp4"
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Using mp4v codec
                        video_writer = cv2.VideoWriter(
                            filename, fourcc, self.fps, (w, h)
                        )
                        logger.info(f"Started recording: {filename}")

                    video_writer.write(frame)
                    # Draw a red recording indicator dot in the top right
                    cv2.circle(frame, (frame.shape[1] - 30, 30), 10, (0, 0, 255), -1)

                # Handle Dynamic Resizing
                if scale_factor != 1.0:
                    display_frame = cv2.resize(
                        frame, (0, 0), fx=scale_factor, fy=scale_factor
                    )
                else:
                    display_frame = frame

                cv2.imshow("Vision Framework Feed", display_frame)

                # Key press handling
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s") and frame is not None:
                    filename = f"screenshot_{int(time.time())}.png"
                    cv2.imwrite(filename, frame)
                    logger.info(f"Screenshot saved as {filename}")
                elif key == ord(" "):  # SPACEBAR to pause
                    is_paused = not is_paused
                    if not is_paused:
                        prev_time = time.time()  # Reset FPS timer when unpausing
                elif key == ord("r"):
                    is_recording = not is_recording
                    if not is_recording and video_writer is not None:
                        video_writer.release()
                        video_writer = None
                        logger.info("Recording saved and stopped.")
                elif key == ord("="):  # Equals / Plus key to zoom in
                    scale_factor = round(scale_factor + 0.1, 1)
                    logger.debug(f"Display scale: {scale_factor}x")
                elif key == ord("-"):  # Minus key to zoom out
                    scale_factor = max(0.1, round(scale_factor - 0.1, 1))
                    logger.debug(f"Display scale: {scale_factor}x")
        finally:
            if video_writer is not None:
                video_writer.release()
            self.stop()
