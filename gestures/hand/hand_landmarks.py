"""Landmark extraction and processing."""

from __future__ import annotations

from collections.abc import Iterable

from gestures.core.geometry import BaseLandmarks, extract_landmarks as _extract_landmarks
from gestures.core.types import Landmark


class HandLandmarks(BaseLandmarks):
    """A list of 21 3D landmarks for a single hand with convenient property accessors."""
    
    @property
    def wrist(self) -> Landmark: return self[0]
    
    @property
    def thumb_cmc(self) -> Landmark: return self[1]
    
    @property
    def thumb_mcp(self) -> Landmark: return self[2]
    
    @property
    def thumb_ip(self) -> Landmark: return self[3]
    
    @property
    def thumb_tip(self) -> Landmark: return self[4]
    
    @property
    def index_mcp(self) -> Landmark: return self[5]
    
    @property
    def index_pip(self) -> Landmark: return self[6]
    
    @property
    def index_dip(self) -> Landmark: return self[7]
    
    @property
    def index_tip(self) -> Landmark: return self[8]
    
    @property
    def middle_mcp(self) -> Landmark: return self[9]
    
    @property
    def middle_pip(self) -> Landmark: return self[10]
    
    @property
    def middle_dip(self) -> Landmark: return self[11]
    
    @property
    def middle_tip(self) -> Landmark: return self[12]
    
    @property
    def ring_mcp(self) -> Landmark: return self[13]
    
    @property
    def ring_pip(self) -> Landmark: return self[14]
    
    @property
    def ring_dip(self) -> Landmark: return self[15]
    
    @property
    def ring_tip(self) -> Landmark: return self[16]
    
    @property
    def pinky_mcp(self) -> Landmark: return self[17]
    
    @property
    def pinky_pip(self) -> Landmark: return self[18]
    
    @property
    def pinky_dip(self) -> Landmark: return self[19]
    
    @property
    def pinky_tip(self) -> Landmark: return self[20]

def extract_landmarks(hand_landmarks: Iterable[Landmark]) -> list[tuple[float, float, float]]:
    """
    Extracts a list of (x,y,z) tuples from a single hand's landmarks.
    """
    return _extract_landmarks(hand_landmarks)


__all__ = ["HandLandmarks", "extract_landmarks"]
