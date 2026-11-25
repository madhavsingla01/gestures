import cv2
from typing import Callable, Any
import numpy as np

from gestures.core.logger import get_logger
from gestures.input.base import BaseInput

logger = get_logger(__name__)


class Image(BaseInput):
    """Input source for a single static image."""
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.frame = None

    def start(self) -> 'Image':
        self.frame = cv2.imread(self.filepath)
        if self.frame is None:
            raise FileNotFoundError(f"Failed to load image: {self.filepath}")
        return self

    def stop(self) -> None:
        cv2.destroyAllWindows()

    def run(self, process_fn: Callable[[Any], Any] | None = None, **kwargs: Any) -> None:
        from gestures.core.frame import Frame

        self.start()
        logger.info(f"Displaying image: {self.filepath}")
        
        frame_obj = Frame(image=self.frame.copy(), source="image")
        if process_fn:
            processed = process_fn(frame_obj)
            display_frame = processed.image if isinstance(processed, Frame) else processed
        else:
            display_frame = self.frame.copy()
            
        cv2.namedWindow("Vision Framework Feed", cv2.WINDOW_NORMAL)
        cv2.imshow("Vision Framework Feed", display_frame)
        
        logger.info("Press any key to exit.")
        cv2.waitKey(0)
        self.stop()
