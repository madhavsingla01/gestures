"""Input sources, stream synchronization, recording/replay, and capture utilities."""

from gestures.input.async_capture import AsyncFrameCapture
from gestures.input.base import BaseInput
from gestures.input.batch import (
    DEFAULT_IMAGE_EXTENSIONS,
    DEFAULT_VIDEO_EXTENSIONS,
    BatchVideoProcessor,
    ImageDirectory,
    VideoBatchItemResult,
)
from gestures.input.camera import Camera
from gestures.input.image import Image
from gestures.input.multi import (
    MultiCamera,
    SyncedFrameBundle,
    TimestampSynchronizer,
    synchronize_frames,
)
from gestures.input.policies import (
    BoundedFrameQueue,
    DropPolicy,
    FrameRateLimiter,
    ReconnectPolicy,
    StreamConfig,
)
from gestures.input.recording import FrameRecorder, FrameReplay
from gestures.input.screen import ScreenCapture, ScreenCaptureError
from gestures.input.stream import (
    HTTPStream,
    IPCamera,
    NetworkStream,
    RTSPStream,
    StreamError,
)
from gestures.input.synthetic import SyntheticInput
from gestures.input.video import Video

__all__ = [
    "BaseInput",
    "Camera",
    "Video",
    "Image",
    "DropPolicy",
    "StreamConfig",
    "ReconnectPolicy",
    "BoundedFrameQueue",
    "FrameRateLimiter",
    "StreamError",
    "NetworkStream",
    "RTSPStream",
    "HTTPStream",
    "IPCamera",
    "SyncedFrameBundle",
    "TimestampSynchronizer",
    "synchronize_frames",
    "MultiCamera",
    "ScreenCaptureError",
    "ScreenCapture",
    "DEFAULT_IMAGE_EXTENSIONS",
    "DEFAULT_VIDEO_EXTENSIONS",
    "ImageDirectory",
    "VideoBatchItemResult",
    "BatchVideoProcessor",
    "AsyncFrameCapture",
    "FrameRecorder",
    "FrameReplay",
    "SyntheticInput",
]
