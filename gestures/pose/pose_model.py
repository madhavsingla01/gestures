"""Pose landmark and action recognition model with normalized, backend-agnostic output."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TYPE_CHECKING

from gestures.core.base_model import BaseVisionModel
from gestures.core.capabilities import (
    ActionCapability,
    BBoxCapability,
    DrawingCapability,
    LandmarkCapability,
)
from gestures.core.enums import PoseAction
from gestures.core.events import EventManager, GestureEventTracker
from gestures.core.exceptions import ModelLoadError
from gestures.core.logger import get_logger
from gestures.core.result import VisionResult
from gestures.core.tracker import Tracker
from gestures.core.types import Landmark
from gestures.drawing.common import invoke_renderer
from gestures.drawing.pose_drawer import draw_pose_results
from gestures.pose.pose_detector import MediaPipePoseDetector
from gestures.pose.pose_gestures import classify_pose_action
from gestures.pose.pose_landmarks import PoseLandmarks, extract_landmarks
from gestures.pose.pose_utils import calculate_bbox

if TYPE_CHECKING:
    import numpy as np
    from gestures.core.protocols import (
        DetectorProtocol,
        EventBusProtocol,
        RendererProtocol,
        TrackerProtocol,
    )

logger = get_logger(__name__)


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
    supports_temporal = False
    supports_multi_object = True
    supports_annotation = True

    def __init__(
        self,
        config,
        model_path: str | Path | None = None,
        enabled_actions: Sequence[PoseAction] | None = None,
        drawing_style: Any = None,
        *,
        detector: DetectorProtocol | None = None,
        tracker: TrackerProtocol | None = None,
        events: EventBusProtocol | None = None,
        renderer: RendererProtocol | Callable[..., np.ndarray] | None = None,
        event_tracker: GestureEventTracker | None = None,
        **kwargs: Any,
    ) -> None:
        if model_path is None:
            from gestures.models import get_model_loader
            model_path = get_model_loader().resolve("pose")
        self._injected_detector = detector
        super().__init__(model_path=model_path, config=config, **kwargs)
        self.enabled_actions = list(enabled_actions) if enabled_actions is not None else None
        self.drawing_style = drawing_style
        self.renderer = renderer
        self.events = events if events is not None else EventManager()
        self._active_actions: dict[int, str] = {}  # track_id -> action_name
        self._custom_event_tracker = event_tracker is not None
        self._event_tracker = (
            event_tracker
            if event_tracker is not None
            else GestureEventTracker(
                self.events,
                active_states=self._active_actions,
                ignore_unknown=False,
                emit_started_on_change=True,
            )
        )
        self.tracker = (
            tracker
            if tracker is not None
            else (Tracker(max_distance=0.4, max_disappeared=15) if getattr(self.config, "tracking", False) else None)
        )

    def load_model(self) -> None:
        if getattr(self, "_injected_detector", None) is not None:
            self.detector = self._injected_detector
            return
        model_path = getattr(self, "model_path", None)
        if model_path is None:
            raise ModelLoadError(model_path="", reason="Pose model_path is required when no detector is injected.")
        config = getattr(self, "config", None)
        kwargs = getattr(self, "kwargs", {})
        logger.info(f"Loading PoseModel from {model_path}")
        try:
            self.detector = MediaPipePoseDetector(
                model_path,
                num_poses=kwargs.get("num_poses", getattr(config, "max_objects", 1)),
                min_detection_confidence=kwargs.get("min_detection_confidence", getattr(config, "confidence", 0.5)),
                min_presence_confidence=kwargs.get("min_presence_confidence", 0.5),
                min_tracking_confidence=kwargs.get("min_tracking_confidence", 0.5),
            )
            logger.debug("PoseModel loaded successfully.")
        except ModelLoadError:
            raise
        except Exception as error:
            logger.error(f"Failed to load PoseModel: {error}")
            raise ModelLoadError(model_path=str(model_path), reason=str(error)) from error

    def detect(self, image, mp_image: Any = None) -> VisionResult:
        result = VisionResult()
        detector = getattr(self, "detector", None)
        if detector is None:
            return result
        if mp_image is not None:
            try:
                raw_result = detector.detect(image, mp_image=mp_image)
            except TypeError:
                raw_result = detector.detect(image)
        else:
            raw_result = detector.detect(image)

        tracker = getattr(self, "tracker", None)

        if not raw_result.pose_landmarks:
            if tracker is not None:
                tracker.update([])
            return result

        result.detected = True
        result.landmarks = [
            PoseLandmarks(Landmark(point.x, point.y, point.z) for point in pose)
            for pose in raw_result.pose_landmarks
        ]
        if tracker is not None:
            centroids = [
                (
                    (
                        sum(point.x for point in pose) / len(pose),
                        sum(point.y for point in pose) / len(pose),
                        sum(point.z for point in pose) / len(pose),
                    )
                    if pose
                    else (0.0, 0.0, 0.0)
                )
                for pose in result.landmarks
            ]
            result.track_ids = tracker.update(centroids)
        return result

    def get_landmarks(self, result: VisionResult) -> list[list[tuple[float, float, float]]] | None:
        if not result.detected or not result.landmarks:
            return None
        return [extract_landmarks(pose) for pose in result.landmarks]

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
        event_tracker = self._get_event_tracker()

        for index, pose_landmarks in enumerate(result.landmarks):
            track_id = (
                result.track_ids[index]
                if result.track_ids and index < len(result.track_ids)
                else index
            )
            active_track_ids.add(track_id)

            action = classify_pose_action(
                pose_landmarks,
                enabled_actions=getattr(self, "enabled_actions", None),
            )
            actions.append(action)

            action_name = action.name
            prev_action = event_tracker.active_states.get(track_id)
            if prev_action is not None and prev_action != action_name:
                data = {"action": action, "previous": prev_action}
                change_data = {"action": action, "previous": prev_action}
            else:
                data = {"action": action}
                change_data = None
            event_tracker.update(track_id, action_name, data=data, change_data=change_data)

        self._cleanup_actions(active_track_ids)
        return actions

    # Alias so BaseVisionModel.process() connects automatically when config.gesture=True
    def get_gesture(self, result: VisionResult) -> list[PoseAction]:
        return self.get_action(result)

    def _get_event_tracker(self) -> GestureEventTracker:
        events = getattr(self, "events", None)
        if events is None:
            events = EventManager()
            self.events = events
        active_actions = getattr(self, "_active_actions", None)
        if active_actions is None:
            active_actions = {}
            self._active_actions = active_actions
        tracker = getattr(self, "_event_tracker", None)
        if tracker is None:
            tracker = GestureEventTracker(
                events,
                active_states=active_actions,
                ignore_unknown=False,
                emit_started_on_change=True,
            )
            self._event_tracker = tracker
        elif not getattr(self, "_custom_event_tracker", False):
            tracker.events = events
            tracker.active_states = active_actions
        return tracker

    def _cleanup_actions(self, active_track_ids: set[int]) -> None:
        """Emit ENDED events for tracked bodies that disappeared."""
        self._get_event_tracker().cleanup(active_track_ids)

    def _on_close(self) -> None:
        tracker = getattr(self, "_event_tracker", None)
        clear_fn = getattr(tracker, "clear", None)
        if callable(clear_fn):
            clear_fn()

    def draw(self, image: np.ndarray, result: VisionResult, copy: bool = True) -> np.ndarray:
        config = getattr(self, "config", None)
        if config is None:
            from gestures.core.config import VisionConfig
            config = VisionConfig()
        style = getattr(self, "drawing_style", None)
        renderer = getattr(self, "renderer", None) or draw_pose_results
        return invoke_renderer(renderer, image, result, config, style=style, copy=copy)


__all__ = ["PoseModel"]
