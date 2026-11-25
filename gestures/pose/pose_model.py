"""Pose landmark and action recognition model with normalized, backend-agnostic output."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence, TYPE_CHECKING

from gestures.core.base_model import BaseVisionModel
from gestures.core.capabilities import BBoxCapability, DrawingCapability, LandmarkCapability
from gestures.core.enums import PoseAction
from gestures.core.events import EventManager, GestureEvent, GestureState
from gestures.core.result import VisionResult
from gestures.core.tracker import Tracker
from gestures.core.types import Landmark
from gestures.drawing.pose_drawer import draw_pose_results
from gestures.pose.pose_detector import MediaPipePoseDetector
from gestures.pose.pose_gestures import classify_pose_action
from gestures.pose.pose_landmarks import PoseLandmarks
from gestures.pose.pose_utils import calculate_bbox

if TYPE_CHECKING:
    import numpy as np


class ActionCapability:
    """Capability mixin for pose action and posture recognition."""

    def get_action(self, result: VisionResult) -> list[PoseAction]:
        raise NotImplementedError


class PoseModel(BaseVisionModel, LandmarkCapability, BBoxCapability, ActionCapability, DrawingCapability):
    """Detect full-body landmarks and classify actions from MediaPipe PoseLandmarker.

    All outputs are normalized into library-owned dataclasses (:class:`PoseLandmarks`,
    :class:`BBox`, :class:`PoseAction`).
    """

    task_name = "pose"
    backend_name = "mediapipe"
    supports_landmarks = True
    supports_tracking = True
    supports_gestures = True
    supports_multi_object = True
    supports_annotation = True

    def __init__(
        self,
        config,
        model_path: str | Path | None = None,
        enabled_actions: Sequence[PoseAction] | None = None,
        drawing_style: Any = None,
        **kwargs: Any,
    ) -> None:
        if model_path is None:
            from gestures.models import get_model_loader
            model_path = get_model_loader().resolve("pose")
        super().__init__(model_path=model_path, config=config, **kwargs)
        self.enabled_actions = list(enabled_actions) if enabled_actions is not None else None
        self.drawing_style = drawing_style
        self.events = EventManager()
        self._active_actions: dict[int, str] = {}  # track_id -> action_name
        self.tracker = Tracker(max_distance=0.4, max_disappeared=15) if self.config.tracking else None

    def load_model(self) -> None:
        self.detector = MediaPipePoseDetector(
            self.model_path,
            num_poses=self.kwargs.get("num_poses", self.config.max_objects),
            min_detection_confidence=self.kwargs.get("min_detection_confidence", self.config.confidence),
            min_presence_confidence=self.kwargs.get("min_presence_confidence", 0.5),
            min_tracking_confidence=self.kwargs.get("min_tracking_confidence", 0.5),
        )

    def detect(self, image, mp_image: Any = None) -> VisionResult:
        result = VisionResult()
        if mp_image is not None:
            try:
                raw_result = self.detector.detect(image, mp_image=mp_image)
            except TypeError:
                raw_result = self.detector.detect(image)
        else:
            raw_result = self.detector.detect(image)


        if not raw_result.pose_landmarks:
            if self.tracker is not None:
                self.tracker.update([])
            self._cleanup_actions(set())
            return result

        result.detected = True
        result.landmarks = [
            PoseLandmarks(Landmark(point.x, point.y, point.z) for point in pose)
            for pose in raw_result.pose_landmarks
        ]
        if self.tracker is not None:
            centroids = [
                (
                    sum(point.x for point in pose) / len(pose),
                    sum(point.y for point in pose) / len(pose),
                    sum(point.z for point in pose) / len(pose),
                )
                for pose in result.landmarks
            ]
            result.track_ids = self.tracker.update(centroids)
        return result

    def get_landmarks(self, result: VisionResult) -> list[PoseLandmarks] | None:
        return result.landmarks

    def get_bbox(self, result: VisionResult):
        if not result.detected or not result.landmarks:
            return None
        return [calculate_bbox(pose) for pose in result.landmarks]

    def get_action(self, result: VisionResult) -> list[PoseAction]:
        """Classifies pose actions and dispatches state transition events."""
        if not result.detected or not result.landmarks:
            self._cleanup_actions(set())
            return []

        active_track_ids: set[int] = set()
        actions: list[PoseAction] = []

        for index, pose_landmarks in enumerate(result.landmarks):
            track_id = (
                result.track_ids[index]
                if result.track_ids and index < len(result.track_ids)
                else index
            )
            active_track_ids.add(track_id)

            action = classify_pose_action(pose_landmarks, enabled_actions=self.enabled_actions)
            actions.append(action)

            # Fire events through EventManager
            action_name = action.name
            prev_action = self._active_actions.get(track_id)

            if prev_action is None:
                self._active_actions[track_id] = action_name
                self.events.emit(
                    GestureEvent(
                        gesture_name=action_name,
                        state=GestureState.STARTED,
                        track_id=track_id,
                        timestamp=time.time(),
                        data={"action": action},
                    )
                )
            elif prev_action != action_name:
                self.events.emit(
                    GestureEvent(
                        gesture_name=prev_action,
                        state=GestureState.CHANGED,
                        track_id=track_id,
                        timestamp=time.time(),
                        data={"action": action, "previous": prev_action},
                    )
                )
                self.events.emit(
                    GestureEvent(
                        gesture_name=action_name,
                        state=GestureState.STARTED,
                        track_id=track_id,
                        timestamp=time.time(),
                        data={"action": action, "previous": prev_action},
                    )
                )
                self._active_actions[track_id] = action_name
            else:
                self.events.emit(
                    GestureEvent(
                        gesture_name=action_name,
                        state=GestureState.ACTIVE,
                        track_id=track_id,
                        timestamp=time.time(),
                        data={"action": action},
                    )
                )

        self._cleanup_actions(active_track_ids)
        return actions

    # Alias so BaseVisionModel.process() connects automatically when config.gesture=True
    def get_gesture(self, result: VisionResult) -> list[PoseAction]:
        return self.get_action(result)

    def _cleanup_actions(self, active_track_ids: set[int]) -> None:
        """Emit ENDED events for tracked bodies that disappeared."""
        disappeared = set(self._active_actions.keys()) - active_track_ids
        for track_id in disappeared:
            action_name = self._active_actions.pop(track_id)
            self.events.emit(
                GestureEvent(
                    gesture_name=action_name,
                    state=GestureState.ENDED,
                    track_id=track_id,
                    timestamp=time.time(),
                )
            )

    def draw(self, image: np.ndarray, result: VisionResult, copy: bool = True) -> np.ndarray:
        return draw_pose_results(image, result, self.config, copy=copy)
