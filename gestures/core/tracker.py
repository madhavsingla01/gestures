"""Object tracker for maintaining identity across frames."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Dict, Tuple


class Tracker:
    """Assigns consistent IDs to objects across frames using spatial distance.
    
    This enables dynamic, multi-hand gestures by ensuring that "Hand 1" in Frame A
    is still recognized as "Hand 1" in Frame B, even if the user moves it around.
    
    Uses Euclidean distance (centroid tracking).
    """

    def __init__(self, max_distance: float = 0.3, max_disappeared: int = 15):
        """
        Args:
            max_distance: Maximum distance (normalized 0.0-1.0) an object can move
                          between frames and still be considered the same object.
            max_disappeared: Number of frames to wait before completely deleting
                             an object from tracking history after it disappears.
        """
        self.max_distance = max_distance
        self.max_disappeared = max_disappeared
        self.next_id = 1
        
        # ID -> (x, y, z)
        self.objects: Dict[int, Tuple[float, float, float]] = {}  
        # ID -> consecutive frames unseen
        self.disappeared: Dict[int, int] = {} 

    def update(self, current_centroids: Sequence[tuple[float, float, float]]) -> list[int]:
        """
        Takes a list of new centroids and returns their assigned track_ids.
        
        Args:
            current_centroids: List of (x, y, z) for each detected object.
        Returns:
            List of track_ids matching the order of current_centroids.
        """
        if len(current_centroids) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] >= self.max_disappeared:
                    del self.objects[obj_id]
                    del self.disappeared[obj_id]
            return []

        if len(self.objects) == 0:
            # First frame or all objects lost — register all new objects
            assigned_ids = []
            for centroid in current_centroids:
                self.objects[self.next_id] = centroid
                self.disappeared[self.next_id] = 0
                assigned_ids.append(self.next_id)
                self.next_id += 1
            return assigned_ids

        # We have both old and new objects. Match them.
        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        # Compute distance matrix
        assigned_ids = [-1] * len(current_centroids)
        used_old = set()
        used_new = set()

        # Simple greedy matching
        for new_idx, new_c in enumerate(current_centroids):
            best_dist = float('inf')
            best_old_idx = -1

            for old_idx, old_c in enumerate(object_centroids):
                if old_idx in used_old:
                    continue
                # Euclidean distance
                dist = math.sqrt((new_c[0] - old_c[0])**2 + (new_c[1] - old_c[1])**2 + (new_c[2] - old_c[2])**2)
                if dist < best_dist:
                    best_dist = dist
                    best_old_idx = old_idx

            if best_old_idx != -1 and best_dist <= self.max_distance:
                # Match found
                obj_id = object_ids[best_old_idx]
                assigned_ids[new_idx] = obj_id
                self.objects[obj_id] = new_c
                self.disappeared[obj_id] = 0
                used_old.add(best_old_idx)
                used_new.add(new_idx)

        # Register completely new objects
        for new_idx in range(len(current_centroids)):
            if new_idx not in used_new:
                assigned_ids[new_idx] = self.next_id
                self.objects[self.next_id] = current_centroids[new_idx]
                self.disappeared[self.next_id] = 0
                self.next_id += 1

        # Deregister old objects that were not matched
        for old_idx, obj_id in enumerate(object_ids):
            if old_idx not in used_old:
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] >= self.max_disappeared:
                    del self.objects[obj_id]
                    del self.disappeared[obj_id]

        return assigned_ids

    def reset(self) -> None:
        """Clear all tracked objects and reset ID assignment."""
        self.objects.clear()
        self.disappeared.clear()
        self.next_id = 1


__all__ = ["Tracker"]
