from enum import Enum, auto

class HandGesture(Enum):
    UNKNOWN = auto()
    # ── Basic finger gestures ────────────────────────────────────
    THUMBS_UP = auto()
    THUMBS_DOWN = auto()
    OPEN_HAND = auto()       # Hi / Stop — all fingers extended
    CLOSED_FIST = auto()     # Protest / Power
    PEACE_SIGN = auto()      # Victory — index + middle
    POINTING = auto()        # Pointing up — index only

    # ── Combo finger gestures ────────────────────────────────────
    LOVE_YOU = auto()        # ILY sign — thumb + index + pinky
    ROCK_ON = auto()         # Devil horns — index + pinky
    CALL_ME = auto()         # Shaka / hang loose — thumb + pinky
    OK_SIGN = auto()         # 👌 thumb tip touches index tip, others extended
    PINCH = auto()           # Thumb tip + index tip close, others closed
    MIDDLE_FINGER = auto()   # Only middle finger extended
    THREE = auto()           # Index + middle + ring (no thumb/pinky)
    FOUR = auto()            # Index + middle + ring + pinky (no thumb)

    # ── Directional pointing ─────────────────────────────────────
    POINTING_UP = auto()     # Index extended, tip above PIP
    POINTING_DOWN = auto()   # Index extended, tip below PIP
    POINTING_LEFT = auto()   # Index extended, tip left of PIP
    POINTING_RIGHT = auto()  # Index extended, tip right of PIP

class FaceExpression(Enum):
    UNKNOWN = auto()
    NEUTRAL = auto()
    SMILE = auto()
    SAD = auto()
    SURPRISE = auto()
    BLINK = auto()
    WINK_LEFT = auto()
    WINK_RIGHT = auto()

class PoseAction(Enum):
    UNKNOWN = auto()
    STANDING = auto()
    SITTING = auto()
    SQUAT = auto()
    HANDS_UP = auto()
    T_POSE = auto()
    ARMS_CROSSED = auto()
    LEFT_ARM_UP = auto()
    RIGHT_ARM_UP = auto()
    TREE_POSE = auto()
    WARRIOR_POSE = auto()


class BackendType(str, Enum):
    """Supported and extensible inference backend identifiers."""

    MEDIAPIPE = "mediapipe"
    CUSTOM = "custom"
    ONNX = "onnx"
    PYTORCH = "pytorch"
    TFLITE = "tflite"
    OPENVINO = "openvino"
    REMOTE = "remote"


__all__ = ["HandGesture", "FaceExpression", "PoseAction", "BackendType"]
