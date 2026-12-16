"""Gestures — A universal computer vision gesture recognition library."""

import os

# Suppress noisy TensorFlow / MediaPipe C++ warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
# Suppress Google Logging (used by MediaPipe)
os.environ["GLOG_minloglevel"] = "2"
# Suppress OpenCV MSMF backend warnings on Windows
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_VIDEOIO_DEBUG"] = "0"

from gestures.core.config import VisionConfig
from gestures.core.result import VisionResult
from gestures.core.base_model import BaseVisionModel, Model
from gestures.core.backend import (
    BackendCapabilities,
    BackendInfo,
    BackendProtocol,
    BackendRegistry,
    BaseBackend,
    BaseONNXBackend,
    BaseOpenVINOBackend,
    BasePyTorchBackend,
    BaseRemoteBackend,
    BaseTFLiteBackend,
    CustomBackend,
    ModelSpec,
    PlaceholderBackend,
    create_default_backend_registry,
)
from gestures.core.custom_model import CustomModel, CustomVisionModel
from gestures.core.capabilities import ModelCapabilities
from gestures.core.types import Landmark, BBox
from gestures.core.frame import Frame
from gestures.core.frame_buffer import FrameBuffer
from gestures.core.tracker import Tracker
from gestures.core.events import GestureState, GestureEvent, EventManager
from gestures.core.enums import BackendType, HandGesture, FaceExpression, PoseAction
from gestures.core.exceptions import (
    BackendError,
    GesturesError,
    ModelLoadError,
    DetectionError,
    UnsupportedBackendError,
)
from gestures.core.logger import get_logger, enable_file_logging
from gestures.models import (
    FACE_LANDMARKER,
    HAND_LANDMARKER,
    POSE_LANDMARKER,
    MediaPipeBackend,
    ModelAsset,
    ModelLoader,
    get_model_loader,
    get_model_path,
)

from gestures.hand.hand_model import HandModel
from gestures.hand.hand_landmarks import HandLandmarks
from gestures.face.face_model import FaceModel
from gestures.face.face_landmarks import FaceLandmarks
from gestures.face.face_gestures import (
    classify_face_expression,
    is_blink,
    is_neutral,
    is_sad,
    is_smile,
    is_surprise,
    is_wink_left,
    is_wink_right,
)
from gestures.face.face_utils import estimate_head_pose
from gestures.pose import PoseModel, PoseLandmarks, classify_pose_action
from gestures.pipeline.pipeline import VisionPipeline
from gestures.vision import Vision
from gestures.registry import ModelRegistry, backend_registry, model_registry
from gestures.input import (
    AsyncFrameCapture,
    BaseInput,
    BatchVideoProcessor,
    BoundedFrameQueue,
    Camera,
    DropPolicy,
    FrameRateLimiter,
    FrameRecorder,
    FrameReplay,
    HTTPStream,
    IPCamera,
    Image,
    ImageDirectory,
    MultiCamera,
    NetworkStream,
    RTSPStream,
    ReconnectPolicy,
    ScreenCapture,
    ScreenCaptureError,
    StreamConfig,
    StreamError,
    SyncedFrameBundle,
    SyntheticInput,
    TimestampSynchronizer,
    Video,
    VideoBatchItemResult,
)

from gestures.packs.base import GesturePack, GestureDefinition

from gestures.drawing.overlay_drawer import (
    OverlayManager,
    TextComponent,
    DynamicTextComponent,
    UIComponent,
)
from gestures.drawing.style import DrawingStyle

from gestures.gesture.feature_extractor import FeatureExtractor, Features
from gestures.gesture.classifier import (
    ClassificationResult,
    BaseGestureClassifier,
    RuleBasedClassifier,
    MLGestureClassifier,
    SequenceGestureClassifier,
    flatten_features,
)
from gestures.temporal import (
    BaseTemporalClassifier,
    FeatureFrame,
    RuleBasedTemporalClassifier,
    TemporalBuffer,
    TemporalGestureEngine,
    swipe_left,
    swipe_right,
    wave,
)
from gestures.core.processors import (
    BasePostprocessor,
    BasePreprocessor,
    CallablePostprocessor,
    CallablePreprocessor,
)
from gestures.preprocessing import (
    CLAHEEnhancer,
    GammaCorrector,
    ImageEnhancer,
    LightingAndNoiseReducer,
    LightingEnhancer,
    NoiseReducer,
    adjust_gamma,
    apply_clahe,
    auto_contrast,
    auto_gamma,
    reduce_noise_bilateral,
    reduce_noise_gaussian,
    reduce_noise_median,
)

__version__ = "0.1.0"

__all__ = [
    # Core
    "VisionConfig",
    "VisionResult",
    "BaseVisionModel",
    "Model",
    "CustomModel",
    "CustomVisionModel",
    "ModelCapabilities",
    "BackendCapabilities",
    "BackendInfo",
    "BackendProtocol",
    "BaseBackend",
    "BaseONNXBackend",
    "BasePyTorchBackend",
    "BaseTFLiteBackend",
    "BaseOpenVINOBackend",
    "BaseRemoteBackend",
    "CustomBackend",
    "PlaceholderBackend",
    "MediaPipeBackend",
    "BackendRegistry",
    "ModelSpec",
    "create_default_backend_registry",
    "Landmark",
    "BBox",
    "Frame",
    "FrameBuffer",
    "Tracker",
    "GestureState",
    "GestureEvent",
    "EventManager",
    # Enums
    "BackendType",
    "HandGesture",
    "FaceExpression",
    "PoseAction",
    # Exceptions
    "GesturesError",
    "ModelLoadError",
    "DetectionError",
    "BackendError",
    "UnsupportedBackendError",
    # Models
    "HandModel",
    "HandLandmarks",
    "FaceModel",
    "FaceLandmarks",
    "PoseModel",
    "PoseLandmarks",
    "HAND_LANDMARKER",
    "FACE_LANDMARKER",
    "POSE_LANDMARKER",
    "classify_face_expression",
    "classify_pose_action",
    "is_smile",
    "is_surprise",
    "is_sad",
    "is_blink",
    "is_wink_left",
    "is_wink_right",
    "is_neutral",
    "estimate_head_pose",
    # Pipeline & Input
    "BaseInput",
    "VisionPipeline",
    "Vision",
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
    "MultiCamera",
    "ScreenCaptureError",
    "ScreenCapture",
    "ImageDirectory",
    "VideoBatchItemResult",
    "BatchVideoProcessor",
    "AsyncFrameCapture",
    "FrameRecorder",
    "FrameReplay",
    "SyntheticInput",
    # Packs
    "GesturePack",
    "GestureDefinition",
    # UI Components
    "UIComponent",
    "OverlayManager",
    "TextComponent",
    "DynamicTextComponent",
    "DrawingStyle",
    # Feature Extraction & Classification
    "FeatureExtractor",
    "Features",
    "ClassificationResult",
    "BaseGestureClassifier",
    "RuleBasedClassifier",
    "MLGestureClassifier",
    "SequenceGestureClassifier",
    "flatten_features",
    # Temporal gestures
    "BaseTemporalClassifier",
    "FeatureFrame",
    "RuleBasedTemporalClassifier",
    "TemporalBuffer",
    "TemporalGestureEngine",
    "swipe_left",
    "swipe_right",
    "wave",
    # Model creation and assets
    "ModelRegistry",
    "model_registry",
    "backend_registry",
    "ModelAsset",
    "ModelLoader",
    "get_model_loader",
    # Processing hooks
    "BasePreprocessor",
    "BasePostprocessor",
    "CallablePreprocessor",
    "CallablePostprocessor",
    # Lighting and Noise Reduction Preprocessing
    "apply_clahe",
    "adjust_gamma",
    "auto_gamma",
    "auto_contrast",
    "CLAHEEnhancer",
    "GammaCorrector",
    "LightingEnhancer",
    "reduce_noise_bilateral",
    "reduce_noise_gaussian",
    "reduce_noise_median",
    "NoiseReducer",
    "ImageEnhancer",
    "LightingAndNoiseReducer",
    # Utilities
    "get_model_path",
    "get_logger",
    "enable_file_logging",
]
