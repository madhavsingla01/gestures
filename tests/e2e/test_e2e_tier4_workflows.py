"""Tier 4 E2E tests: Realistic Multi-Feature Application Workflows (6 tests)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from gestures import (
    DynamicTextComponent,
    FaceExpression,
    FaceModel,
    Frame,
    GestureState,
    HandLandmarks,
    HandModel,
    ImageEnhancer,
    OverlayManager,
    PoseAction,
    PoseModel,
    RuleBasedTemporalClassifier,
    TextComponent,
    Vision,
    VisionConfig,
    VisionPipeline,
    estimate_head_pose,
    swipe_right,
    wave,
)
from gestures.packs import numbers, static
from gestures.packs.hand.two_hand import are_two_hands_prayer
from tests.e2e.helpers import (
    FakeVideoCapture,
    make_bgr_frame,
    make_face_points,
    make_hand_points,
    make_low_contrast_noisy_frame,
    make_pose_points,
    mp_face_payload,
    mp_hand_payload,
    mp_pose_payload,
)


def test_workflow_interactive_hand_presenter_pipeline_like_main_py(
    fake_mediapipe_tasks,
    headless_cv2,
):
    """T4-01: Interactive presenter stream over Camera + VisionPipeline + static+numbers + OverlayManager."""
    thumbs_up = make_hand_points((True, False, False, False, False), thumb_up=True)
    peace = make_hand_points((False, True, True, False, False))
    fake_mediapipe_tasks.set_hand_sequence(
        [
            mp_hand_payload([]),
            mp_hand_payload([thumbs_up]),
            mp_hand_payload([thumbs_up]),
            mp_hand_payload([peace]),
            mp_hand_payload([]),
        ]
    )

    cam_frames = [make_bgr_frame(240, 180, value=30) for _ in range(5)]
    headless_cv2.set_capture_factory(lambda src: FakeVideoCapture(cam_frames, opened=True, source=src))
    headless_cv2.set_wait_keys([1, 1, 1, 1, ord("q")])

    class _PresenterState:
        def __init__(self, total_slides: int = 5, start_slide: int = 2) -> None:
            self.total_slides = total_slides
            self.current_slide = start_slide

        def next_slide(self) -> None:
            if self.current_slide < self.total_slides:
                self.current_slide += 1

        def prev_slide(self) -> None:
            if self.current_slide > 1:
                self.current_slide -= 1

    controller = _PresenterState(total_slides=5, start_slide=2)
    lifecycle_log: list[tuple[GestureState, str]] = []

    cfg = VisionConfig(landmark=True, connections=True, bbox=True, gesture=True, annotations=True, tracking=True)
    with HandModel(config=cfg, gesture_pack=static.pack + numbers.pack) as hand_model:
        hand_model.events.on("PEACE_SIGN", GestureState.STARTED, lambda _e: controller.next_slide())
        hand_model.events.on("PEACE_SIGN", GestureState.CHANGED, lambda _e: controller.next_slide())
        hand_model.events.on("THUMBS_UP", GestureState.STARTED, lambda _e: controller.prev_slide())
        for state in (GestureState.STARTED, GestureState.ACTIVE, GestureState.CHANGED, GestureState.ENDED):
            hand_model.events.on_any(state, lambda e, s=state: lifecycle_log.append((s, e.gesture_name)))

        pipeline = VisionPipeline({"hand": hand_model})
        overlay = OverlayManager()
        overlay.add(TextComponent("PRESENTER", x=10, y=30, color="cyan"))
        overlay.add(DynamicTextComponent(lambda: f"Slide {controller.current_slide}", x=10, y=65, color="green"))

        from gestures import Camera

        Camera(camera_id=0, width=240, height=180).run(
            process_fn=lambda frame: overlay.draw(pipeline.process_frame(frame))
        )

    assert controller.current_slide == 2  # 2 -> 1 (THUMBS_UP) -> 2 (PEACE_SIGN)
    states = [st for st, _ in lifecycle_log]
    assert states[0] == GestureState.STARTED
    assert states[1] == GestureState.ACTIVE
    assert GestureState.CHANGED in states
    assert lifecycle_log[-1] == (GestureState.ENDED, "PEACE_SIGN")
    assert len(headless_cv2.imshow_frames) == 5
    assert headless_cv2.captures[0].released is True


def test_workflow_drowsiness_and_attention_facial_monitoring_video(
    fake_mediapipe_tasks,
    headless_cv2,
):
    """T4-02: Dark/noisy Video stream -> preprocessing -> FaceModel expressions/head-pose -> draw & cleanup."""
    neutral_face = make_face_points(ear=0.28, mar=0.08)
    blink_face = make_face_points(ear=0.05, mar=0.08)
    surprise_turn_face = make_face_points(ear=0.28, mar=0.55, nose_dx=0.07)

    fake_mediapipe_tasks.set_face_sequence(
        [
            mp_face_payload([neutral_face], blendshapes=None),
            mp_face_payload([blink_face], blendshapes=None),
            mp_face_payload([surprise_turn_face], blendshapes=None),
            mp_face_payload([], blendshapes=None),
        ]
    )

    raw_frames = [make_low_contrast_noisy_frame(160, 120, seed=i) for i in range(4)]
    headless_cv2.set_capture_factory(lambda src: FakeVideoCapture(raw_frames, opened=True, source=src))
    headless_cv2.set_wait_keys([1, 1, 1, ord("q")])

    observed_expressions: list[FaceExpression] = []
    observed_yaws: list[float] = []
    ended_events: list[str] = []

    cfg = VisionConfig(landmark=True, bbox=True, gesture=True, annotations=True, tracking=True)
    with FaceModel(config=cfg) as face_model:
        face_model.events.on_any(GestureState.ENDED, lambda e: ended_events.append(e.gesture_name))
        pipeline = VisionPipeline({"face": face_model}, lighting=True, denoise=True)

        # Verify enhancement increases luminance over dark raw input
        boosted = ImageEnhancer(denoise=True, lighting=True, auto_gamma=True).process(raw_frames[0])
        assert float(np.mean(boosted)) > float(np.mean(raw_frames[0]))

        def monitor(frame: Frame) -> np.ndarray:
            results = pipeline.process(frame)
            face_res = results["face"]
            if face_res.detected and face_res.landmarks:
                observed_expressions.append(face_res.gesture[0])
                observed_yaws.append(estimate_head_pose(face_res.landmarks[0])["yaw"])
            return pipeline.draw(frame.image, results, copy=True)

        from gestures import Video

        Video("driver_monitor.mp4").run(process_fn=monitor)

    assert observed_expressions == [
        FaceExpression.NEUTRAL,
        FaceExpression.BLINK,
        FaceExpression.SURPRISE,
    ]
    assert abs(observed_yaws[-1]) > abs(observed_yaws[0])
    assert ended_events == ["SURPRISE"]
    assert headless_cv2.captures[0].released is True


def test_workflow_fitness_pose_squat_and_arms_up_session(fake_mediapipe_tasks):
    """T4-03: Pose session tracks standing -> squat -> standing -> hands_up with a rep counter and OverlayManager."""
    fake_mediapipe_tasks.set_pose_sequence(
        [
            mp_pose_payload([make_pose_points("standing")]),
            mp_pose_payload([make_pose_points("squat")]),
            mp_pose_payload([make_pose_points("standing")]),
            mp_pose_payload([make_pose_points("hands_up")]),
        ]
    )

    class _RepCounter:
        def __init__(self, down_angle: float = 100.0, up_angle: float = 160.0) -> None:
            self.down_angle = down_angle
            self.up_angle = up_angle
            self.stage = "up"
            self.counter = 0

        def update(self, pose_landmarks) -> None:
            angle = (pose_landmarks.left_knee_angle() + pose_landmarks.right_knee_angle()) / 2.0
            if angle <= self.down_angle:
                self.stage = "down"
            elif angle >= self.up_angle and self.stage == "down":
                self.stage = "up"
                self.counter += 1

    coach = _RepCounter(down_angle=100.0, up_angle=160.0)
    started_actions: list[str] = []
    vision = Vision.pose(actions=True, tracking=True, landmarks=True, annotations=True)
    vision.on_any(GestureState.STARTED, lambda e: started_actions.append(e.gesture_name))

    overlay = OverlayManager()
    overlay.add(DynamicTextComponent(lambda: f"Reps: {coach.counter}", x=15, y=40, color="green"))

    observed_actions: list[PoseAction] = []
    try:
        pose_model = vision.model("pose")
        pose_model.config = VisionConfig(
            landmark=True, connections=True, bbox=True, gesture=True, annotations=True, tracking=True
        )
        raw = np.zeros((240, 240, 3), dtype=np.uint8)
        for _ in range(4):
            res_dict = vision.process(raw)
            pose_res = res_dict["pose"]
            assert pose_res.detected is True
            assert pose_res.bbox is not None and len(pose_res.bbox) == 1
            observed_actions.append(pose_res.gesture[0])
            coach.update(pose_res.landmarks[0])
            rendered = overlay.draw(pose_res.image)
            assert np.any(rendered > 0)
    finally:
        vision.model().close()

    assert observed_actions == [
        PoseAction.STANDING,
        PoseAction.SQUAT,
        PoseAction.STANDING,
        PoseAction.HANDS_UP,
    ]
    assert coach.counter == 1
    assert "HANDS_UP" in started_actions


def test_workflow_concurrent_multi_model_hand_face_pose_pipeline(fake_mediapipe_tasks):
    """T4-04: Concurrent Hand + Face + Pose VisionPipeline tracks modalities, evicts FrameBuffer, and closes cleanly."""
    hand_pts = make_hand_points((False, True, True, False, False))
    face_pts = make_face_points()
    pose_pts = make_pose_points("t_pose")

    fake_mediapipe_tasks.set_hand_sequence(
        [
            mp_hand_payload([hand_pts]),
            mp_hand_payload([hand_pts]),
            mp_hand_payload([]),
            mp_hand_payload([hand_pts]),
            mp_hand_payload([hand_pts]),
            mp_hand_payload([hand_pts]),
        ]
    )
    fake_mediapipe_tasks.set_face_sequence(
        [
            mp_face_payload([face_pts], [{"mouthSmileLeft": 0.9, "mouthSmileRight": 0.9}]),
            mp_face_payload([], None),
            mp_face_payload([face_pts], [{"jawOpen": 0.85}]),
            mp_face_payload([face_pts], [{"jawOpen": 0.85}]),
            mp_face_payload([face_pts], [{"jawOpen": 0.85}]),
            mp_face_payload([face_pts], [{"jawOpen": 0.85}]),
        ]
    )
    fake_mediapipe_tasks.set_pose_sequence(
        [mp_pose_payload([pose_pts]) for _ in range(6)]
    )

    cfg = VisionConfig(landmark=True, bbox=True, gesture=True, tracking=True, annotations=True)
    hand = HandModel(config=cfg, gesture_pack=static.pack)
    face = FaceModel(config=cfg)
    pose = PoseModel(config=cfg)
    try:
        pipeline = VisionPipeline({"hand": hand, "face": face, "pose": pose}, buffer_size=4)
        base_img = make_bgr_frame(240, 180, value=20)

        frame_results = [pipeline.process(base_img.copy()) for _ in range(3)]
        assert frame_results[0]["hand"].detected is True
        assert frame_results[0]["face"].gesture == [FaceExpression.SMILE]
        assert frame_results[0]["pose"].gesture == [PoseAction.T_POSE]

        # Partial occlusion frames
        assert frame_results[1]["face"].detected is False
        assert frame_results[1]["hand"].detected is True
        assert frame_results[2]["hand"].detected is False
        assert frame_results[2]["face"].gesture == [FaceExpression.SURPRISE]

        # Push 3 more via process_frame -> total 6 frames, buffer_size=4 evicts oldest 2
        for _ in range(3):
            out = pipeline.process_frame(base_img.copy())
            assert out.shape == base_img.shape
            assert not np.array_equal(out, base_img)

        assert len(pipeline.buffer) == 4
        assert [f.frame_id for f in pipeline.buffer] == [2, 3, 4, 5]
    finally:
        hand.close()
        face.close()
        pose.close()

    assert fake_mediapipe_tasks.hand_instances[0].close_calls == 1
    assert fake_mediapipe_tasks.face_instances[0].close_calls == 1
    assert fake_mediapipe_tasks.pose_instances[0].close_calls == 1


def test_workflow_multi_hand_temporal_swipe_and_two_hand_interaction(fake_mediapipe_tasks):
    """T4-05: Dual-hand tracking triggers SWIPE_RIGHT on moving hand, keeps static hand independent, checks prayer."""
    static_hand = make_hand_points((True, True, True, True, True), wrist=(0.80, 0.75, 0.0))
    moving_hands = [
        make_hand_points((True, True, True, True, True), wrist=(0.15 + i * 0.08, 0.75, 0.0))
        for i in range(4)
    ]
    # Frame 5: Hand 2 leaves; Frame 6: both hands meet in prayer
    prayer_h1 = make_hand_points((True, True, True, True, True), wrist=(0.50, 0.75, 0.0))
    prayer_h2 = make_hand_points((True, True, True, True, True), wrist=(0.52, 0.76, 0.0))

    fake_mediapipe_tasks.set_hand_sequence(
        [
            mp_hand_payload([moving_hands[0], static_hand], handedness=["Left", "Right"]),
            mp_hand_payload([moving_hands[1], static_hand], handedness=["Left", "Right"]),
            mp_hand_payload([moving_hands[2], static_hand], handedness=["Left", "Right"]),
            mp_hand_payload([moving_hands[3], static_hand], handedness=["Left", "Right"]),
            mp_hand_payload([moving_hands[3]], handedness=["Left"]),
            mp_hand_payload([prayer_h1, prayer_h2], handedness=["Left", "Right"]),
        ]
    )

    ended_tracks: list[tuple[int, str]] = []
    temporal_clf = RuleBasedTemporalClassifier(
        {"SWIPE_RIGHT": swipe_right, "WAVE": wave},
        min_frames=3,
    )
    cfg = VisionConfig(max_objects=2, tracking=True, gesture=True, landmark=True)

    with HandModel(
        config=cfg,
        gesture_pack=static.pack,
        temporal_classifier=temporal_clf,
    ) as model:
        model.events.on_any(GestureState.ENDED, lambda e: ended_tracks.append((e.track_id, e.gesture_name)))
        img = make_bgr_frame()

        results = [model.infer(img) for _ in range(6)]

        # On frame 4 (index 3), moving hand (track 1) triggers SWIPE_RIGHT while static hand (track 2) stays OPEN_HAND
        r4 = results[3]
        assert r4.track_ids == [1, 2]
        assert [g.name for g in r4.gesture] == ["SWIPE_RIGHT", "OPEN_HAND"]

        # On frame 5, track 2 departed -> ENDED event emitted for track 2
        assert any(tid == 2 and name == "OPEN_HAND" for tid, name in ended_tracks)

        # On frame 6, prayer pose check via two_hand helper succeeds
        r6 = results[5]
        assert len(r6.landmarks) == 2
        assert are_two_hands_prayer(
            HandLandmarks(r6.landmarks[0]),
            HandLandmarks(r6.landmarks[1]),
        )


def test_workflow_isolated_subprocess_import_and_cli_diagnostics(tmp_path: Path):
    """T4-06: Isolated subprocess from outside repo imports gestures, runs CLI info/--help, and leaves CWD clean."""
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo_root) if not existing_pp else f"{repo_root}{os.pathsep}{existing_pp}"

    help_proc = subprocess.run(
        [sys.executable, "-m", "gestures.cli", "--help"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "usage: gestures" in help_proc.stdout

    info_proc = subprocess.run(
        [sys.executable, "-m", "gestures.cli", "info"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert info_proc.returncode == 0, info_proc.stderr
    assert "Gestures Library v0.1.0" in info_proc.stdout
    assert "[OK] Present" in info_proc.stdout

    import_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import gestures; "
                "from gestures import Vision, get_model_path; "
                "assert get_model_path('hand_landmarker.task').is_file(); "
                "assert gestures.__version__ == '0.1.0'"
            ),
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert import_proc.returncode == 0, import_proc.stderr
    assert list(tmp_path.iterdir()) == []
