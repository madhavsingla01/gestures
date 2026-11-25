"""Feature extraction from raw landmarks for gesture recognition."""

import math
import time
from dataclasses import dataclass, field
from collections import deque
from gestures.core.types import Landmark

@dataclass
class Features:
    """A comprehensive snapshot of spatial and temporal features for a gesture."""
    distances: dict[str, float] = field(default_factory=dict)
    angles: dict[str, float] = field(default_factory=dict)
    ratios: dict[str, float] = field(default_factory=dict)
    relative_coords: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    positions: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    velocities: dict[str, float] = field(default_factory=dict)

def _angle_at(a: Landmark, b: Landmark, c: Landmark) -> float:
    """Angle at point b formed by segments b→a and b→c, in degrees."""
    ba_x, ba_y = a.x - b.x, a.y - b.y
    bc_x, bc_y = c.x - b.x, c.y - b.y
    dot = ba_x * bc_x + ba_y * bc_y
    mag = math.hypot(ba_x, ba_y) * math.hypot(bc_x, bc_y)
    if mag == 0:
        return 0.0
    cos_angle = max(-1.0, min(1.0, dot / mag))
    return math.degrees(math.acos(cos_angle))

class FeatureExtractor:
    """
    Transforms raw Landmarks into high-level mathematical Features (spatial + temporal).
    
    Maintains a rolling history of landmarks to automatically compute temporal 
    features like velocity, which are required for Dynamic Gestures (swipes, waves).
    """
    
    def __init__(self, history_size: int = 5):
        self.history = deque(maxlen=history_size)
        self._last_time: float | None = None

    def extract(self, landmarks, timestamp: float | None = None) -> Features:
        """
        Extracts spatial features (distances, angles, ratios) and temporal 
        features (velocities) based on the history buffer.
        
        Args:
            landmarks: The current frame's landmarks.
            timestamp: Optional capture timestamp for deterministic velocity.
        """
        now = time.time() if timestamp is None else float(timestamp)
        dt = (now - self._last_time) if self._last_time is not None else 1.0
        dt = max(dt, 1e-6)  # prevent division by zero
        self._last_time = now
        
        feats = Features()
        
        try:
            # Absolute positions are intentionally limited to anchor points.
            # They support tracked, temporal rules such as swipes and waves.
            feats.positions["wrist"] = (landmarks.wrist.x, landmarks.wrist.y, landmarks.wrist.z)

            # --- 1. SPATIAL: DISTANCES ---
            feats.distances["thumb_to_index"] = landmarks.thumb_tip.distance_to(landmarks.index_tip)
            feats.distances["thumb_to_middle"] = landmarks.thumb_tip.distance_to(landmarks.middle_tip)
            feats.distances["thumb_to_ring"] = landmarks.thumb_tip.distance_to(landmarks.ring_tip)
            feats.distances["thumb_to_pinky"] = landmarks.thumb_tip.distance_to(landmarks.pinky_tip)
            feats.distances["index_to_middle"] = landmarks.index_tip.distance_to(landmarks.middle_tip)
            feats.distances["wrist_to_index"] = landmarks.wrist.distance_to(landmarks.index_tip)
            feats.distances["wrist_to_middle"] = landmarks.wrist.distance_to(landmarks.middle_tip)
            feats.distances["wrist_to_pinky"] = landmarks.wrist.distance_to(landmarks.pinky_tip)
            
            # --- 2. SPATIAL: ANGLES ---
            feats.angles["index_bend"] = _angle_at(landmarks.index_mcp, landmarks.index_pip, landmarks.index_tip)
            feats.angles["middle_bend"] = _angle_at(landmarks.middle_mcp, landmarks.middle_pip, landmarks.middle_tip)
            feats.angles["ring_bend"] = _angle_at(landmarks.ring_mcp, landmarks.ring_pip, landmarks.ring_tip)
            feats.angles["pinky_bend"] = _angle_at(landmarks.pinky_mcp, landmarks.pinky_pip, landmarks.pinky_tip)
            feats.angles["thumb_bend"] = _angle_at(landmarks.thumb_mcp, landmarks.thumb_ip, landmarks.thumb_tip)
            
            # --- 3. SPATIAL: RATIOS ---
            feats.ratios["index_stretch"] = feats.distances["wrist_to_index"] / (landmarks.wrist.distance_to(landmarks.index_mcp) + 1e-6)
            feats.ratios["middle_stretch"] = feats.distances["wrist_to_middle"] / (landmarks.wrist.distance_to(landmarks.middle_mcp) + 1e-6)
            
            # --- 4. SPATIAL: RELATIVE COORDINATES (zeroed around wrist) ---
            feats.relative_coords["index_tip"] = (
                landmarks.index_tip.x - landmarks.wrist.x,
                landmarks.index_tip.y - landmarks.wrist.y,
                landmarks.index_tip.z - landmarks.wrist.z,
            )
            feats.relative_coords["thumb_tip"] = (
                landmarks.thumb_tip.x - landmarks.wrist.x,
                landmarks.thumb_tip.y - landmarks.wrist.y,
                landmarks.thumb_tip.z - landmarks.wrist.z,
            )
        except AttributeError:
            pass  # Fallback if not using HandLandmarks
            
        # --- 5. TEMPORAL: VELOCITIES ---
        if len(self.history) > 0:
            prev_landmarks = self.history[-1]
            try:
                feats.velocities["wrist_speed"] = landmarks.wrist.distance_to(prev_landmarks.wrist) / dt
                feats.velocities["wrist_velocity_x"] = (landmarks.wrist.x - prev_landmarks.wrist.x) / dt
                feats.velocities["wrist_velocity_y"] = (landmarks.wrist.y - prev_landmarks.wrist.y) / dt
                feats.velocities["wrist_velocity_z"] = (landmarks.wrist.z - prev_landmarks.wrist.z) / dt
                feats.velocities["index_speed"] = landmarks.index_tip.distance_to(prev_landmarks.index_tip) / dt
                feats.velocities["thumb_speed"] = landmarks.thumb_tip.distance_to(prev_landmarks.thumb_tip) / dt
            except AttributeError:
                pass
        else:
            feats.velocities["wrist_speed"] = 0.0
            feats.velocities["wrist_velocity_x"] = 0.0
            feats.velocities["wrist_velocity_y"] = 0.0
            feats.velocities["wrist_velocity_z"] = 0.0
            feats.velocities["index_speed"] = 0.0
            feats.velocities["thumb_speed"] = 0.0
            
        # Save to history for the next frame
        self.history.append(landmarks)
        
        return feats
