import cv2
import time
from typing import Callable, Any
import numpy as np

from gestures.core.logger import get_logger
from gestures.input.base import BaseInput

logger = get_logger(__name__)


class Video(BaseInput):
    """Input source for pre-recorded video files."""
    
    def __init__(self, filepath: str, loop: bool = False, max_fps: int = 30):
        self.filepath = filepath
        self.loop = loop
        self.max_fps = max_fps
        self.cap = None
        self._delay = 1.0 / max_fps if max_fps > 0 else 0

    def start(self) -> 'Video':
        self.cap = cv2.VideoCapture(self.filepath)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            raise FileNotFoundError(f"Failed to open video file: {self.filepath}")
        return self

    def stop(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            finally:
                self.cap = None
        cv2.destroyAllWindows()

    def run(self, process_fn: Callable[[Any], Any] | None = None, **kwargs: Any) -> None:
        from gestures.core.frame import Frame

        self.start()
        is_paused = False
        frame_count = 0
        
        try:
            logger.info(f"Playing video: {self.filepath}")
            cv2.namedWindow("Vision Framework Feed", cv2.WINDOW_NORMAL)
            while True:
                if not is_paused:
                    success, raw = self.cap.read()
                    
                    if not success:
                        if self.loop:
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        else:
                            logger.info("Video playback finished.")
                            break

                    frame_obj = Frame(
                        image=raw,
                        frame_id=frame_count,
                        fps=float(self.max_fps),
                        source="video",
                    )
                    frame_count += 1

                    if process_fn:
                        processed = process_fn(frame_obj)
                        frame = processed.image if isinstance(processed, Frame) else processed
                    else:
                        frame = raw

                cv2.imshow("Vision Framework Feed", frame)

                key = cv2.waitKey(int(self._delay * 1000) if not is_paused else 100) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):
                    is_paused = not is_paused
        finally:
            self.stop()
