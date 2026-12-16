"""E2E tests for Capability Area A5: Inputs, Rendering, CLI & Diagnostics."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pytest

from gestures import (
    BBox,
    Camera,
    DrawingStyle,
    DynamicTextComponent,
    FaceExpression,
    FaceLandmarks,
    Frame,
    HandLandmarks,
    Image,
    OverlayManager,
    PoseAction,
    PoseLandmarks,
    TextComponent,
    Video,
    VisionConfig,
    VisionResult,
    camera_diagnostics,
    cli,
)
from gestures.core.exceptions import CameraError
from gestures.drawing.face_drawer import draw_face_results
from gestures.drawing.hand_drawer import draw_hand_results
from gestures.drawing.pose_drawer import draw_pose_results
from gestures.packs import static
from tests.e2e.helpers import (
    FakeVideoCapture,
    make_bgr_frame,
    make_face_points,
    make_hand_points,
    make_pose_points,
    mp_hand_payload,
)


# ---------------------------------------------------------------------------
# Tier 1 — Happy-Path Capability Verification (6 tests)
# ---------------------------------------------------------------------------


def test_image_input_loads_processes_and_stops_cleanly(tmp_path: Path, headless_cv2):
    """T1-A5-1: Image input loads a real PNG file, wraps Frame(source='image'), and cleans up."""
    img_path = tmp_path / "sample.png"
    raw = make_bgr_frame(160, 120, value=60)
    assert cv2.imwrite(str(img_path), raw)

    seen_frames: list[Frame] = []

    def process_fn(frame: Frame) -> np.ndarray:
        seen_frames.append(frame)
        return frame.image

    Image(str(img_path)).run(process_fn=process_fn)

    assert len(seen_frames) == 1
    assert seen_frames[0].source == "image"
    assert seen_frames[0].shape == (120, 160, 3)
    assert len(headless_cv2.imshow_frames) == 1
    assert headless_cv2.destroy_calls == 1


def test_video_input_streams_frames_loops_and_releases_capture(headless_cv2):
    """T1-A5-2: Video input streams frames, handles pause and loop, and releases resources."""
    frames = [make_bgr_frame(100, 80, value=40), make_bgr_frame(100, 80, value=90)]
    headless_cv2.set_capture_factory(lambda src: FakeVideoCapture(frames, opened=True, source=src))
    # Frame 1 -> pause (' '), Frame paused -> unpause (' '), Frame 2 -> EOF -> loop -> Frame 1 -> quit ('q')
    headless_cv2.set_wait_keys([ord(" "), ord(" "), 1, ord("q")])

    seen_ids: list[int] = []

    def process_fn(frame: Frame) -> np.ndarray:
        seen_ids.append(frame.frame_id)
        assert frame.source == "video"
        return frame.image

    Video("dummy_video.mp4", loop=True, max_fps=30).run(process_fn=process_fn)

    assert len(seen_ids) == 3  # 2 initial frames + 1 looped frame
    assert len(headless_cv2.captures) == 1
    assert headless_cv2.captures[0].released is True
    assert headless_cv2.destroy_calls >= 1


def test_camera_input_auto_detect_flip_fps_and_stop(headless_cv2):
    """T1-A5-3: Camera(camera_id='auto') probes indices, applies settings, flips, overlays FPS, and releases."""
    # Asymmetric BGR frames (left half bright 220, right half dark 20) to verify horizontal flip.
    # Frame 0 is consumed by _auto_detect_camera() probe; frames 1 and 2 are streamed by run().
    asym = np.zeros((240, 320, 3), dtype=np.uint8)
    asym[:, :160] = 220
    asym[:, 160:] = 20
    frames = [asym.copy(), asym.copy(), asym.copy()]

    def factory(src):
        if src == 0:
            return FakeVideoCapture([], opened=False, source=src)
        if src == 1:
            return FakeVideoCapture(frames, opened=True, source=src)
        return FakeVideoCapture([], opened=False, source=src)

    headless_cv2.set_capture_factory(factory)
    headless_cv2.set_wait_keys([1, ord("q")])

    seen: list[Frame] = []
    process_outputs: list[np.ndarray] = []

    def process_fn(f: Frame) -> np.ndarray:
        seen.append(f)
        out = f.image.copy()
        process_outputs.append(out.copy())
        return out

    cam = Camera(camera_id="auto", width=320, height=240, fps=15)
    cam.run(
        process_fn=process_fn,
        flip=True,
        show_fps=True,
    )

    assert cam.camera_id == 1
    assert len(seen) == 2
    assert seen[0].source == "camera"
    # Horizontal flip must swap bright left / dark right halves
    assert float(np.mean(seen[0].image[:, :160])) < 30.0
    assert float(np.mean(seen[0].image[:, 160:])) > 210.0
    # show_fps=True must overlay green FPS text onto displayed frames relative to process_fn output
    assert len(headless_cv2.imshow_frames) == 2
    displayed_0 = headless_cv2.imshow_frames[0][1]
    assert not np.array_equal(displayed_0, process_outputs[0])
    assert not np.array_equal(displayed_0[:50, :180], process_outputs[0][:50, :180])
    assert np.any(np.all(displayed_0[:50, :180] == np.array([0, 255, 0], dtype=np.uint8), axis=-1))
    assert all(cap.released for cap in headless_cv2.captures)
    assert headless_cv2.destroy_calls >= 1


def test_drawers_and_drawing_style_render_without_mutating_when_copy_true():
    """T1-A5-4: Hand, face, and pose drawers render annotations and honor DrawingStyle without mutating input."""
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    blank_ref = blank.copy()

    box = BBox(0.2, 0.2, 0.8, 0.8)
    style = DrawingStyle(
        colorful_connections=False,
        landmark_color="cyan",
        bbox_color="red",
        annotation_color="yellow",
    )
    cfg = VisionConfig(landmark=True, connections=True, bbox=True, annotations=True)

    hand = HandLandmarks(make_hand_points((True, False, False, False, False)))
    hand_res = VisionResult(
        detected=True,
        landmarks=[hand],
        bbox=[box],
        gesture=[static.THUMBS_UP],
        handedness=["Right"],
        track_ids=[1],
    )
    out_hand = draw_hand_results(blank, hand_res, cfg, style=style, copy=True)
    out_hand_default = draw_hand_results(blank, hand_res, cfg, copy=True)
    assert np.array_equal(blank, blank_ref)
    assert not np.array_equal(out_hand, out_hand_default)
    assert np.any(np.all(out_hand == np.array([0, 0, 255], dtype=np.uint8), axis=-1))
    assert np.any(np.all(out_hand == np.array([255, 255, 0], dtype=np.uint8), axis=-1))

    face = FaceLandmarks(make_face_points())
    face_res = VisionResult(
        detected=True,
        landmarks=[face],
        bbox=[box],
        gesture=[FaceExpression.SMILE],
        track_ids=[2],
    )
    out_face = draw_face_results(blank, face_res, cfg, drawing_style=style, copy=True)
    out_face_default = draw_face_results(blank, face_res, cfg, copy=True)
    assert np.array_equal(blank, blank_ref)
    assert not np.array_equal(out_face, out_face_default)
    assert np.any(np.all(out_face == np.array([0, 0, 255], dtype=np.uint8), axis=-1))
    assert np.any(np.all(out_face == np.array([255, 255, 0], dtype=np.uint8), axis=-1))

    pose_pts = PoseLandmarks(make_pose_points("hands_up"))
    pose_res = VisionResult(
        detected=True,
        landmarks=[pose_pts],
        bbox=[box],
        gesture=[PoseAction.HANDS_UP],
        track_ids=[3],
    )
    cfg_no_bbox = VisionConfig(landmark=True, connections=True, bbox=False, annotations=True)
    out_pose = draw_pose_results(blank, pose_res, cfg, copy=True)
    out_pose_no_bbox = draw_pose_results(blank, pose_res, cfg_no_bbox, copy=True)
    assert np.array_equal(blank, blank_ref)
    assert np.any(out_pose > 0)
    assert not np.array_equal(out_pose, out_pose_no_bbox)


def test_overlay_manager_static_and_dynamic_text_components():
    """T1-A5-5: OverlayManager renders static and dynamic text components onto a canvas copy."""
    canvas = np.zeros((200, 320, 3), dtype=np.uint8)
    counter = {"n": 1}

    overlay = OverlayManager()
    overlay.add(TextComponent("TITLE", x=20, y=40, color="cyan"))
    overlay.add(DynamicTextComponent(lambda: f"Count: {counter['n']}", x=20, y=90, color=(0, 255, 0)))

    rendered1 = overlay.draw(canvas)
    assert np.array_equal(canvas, np.zeros_like(canvas))  # OverlayManager returns copy
    assert np.any(rendered1 > 0)

    counter["n"] = 2
    rendered2 = overlay.draw(canvas)
    assert not np.array_equal(rendered1, rendered2)


def test_cli_info_and_camera_diagnostics_scan(capsys, headless_cv2):
    """T1-A5-6: cli.main(['info']) reports library info and scan_cameras releases every handle."""
    cli.main(["info"])
    out = capsys.readouterr().out
    assert "Gestures Library v0.1.0" in out
    assert "Hand Static:" in out
    assert "Pose Actions:" in out

    headless_cv2.set_capture_factory(
        lambda idx: FakeVideoCapture([make_bgr_frame(32, 32)], opened=(idx in (0, 2)), source=idx)
    )
    found = camera_diagnostics.scan_cameras(max_index=4)
    assert found == [0, 2]
    assert len(headless_cv2.captures) == 4
    assert all(cap.released for cap in headless_cv2.captures)


# ---------------------------------------------------------------------------
# Tier 2 — Boundary, Corner-Case & Error Handling (6 tests)
# ---------------------------------------------------------------------------


def test_image_and_video_missing_files_raise_file_not_found(tmp_path: Path, headless_cv2):
    """T2-A5-1: Image and Video raise FileNotFoundError on missing/unopened files."""
    with pytest.raises(FileNotFoundError):
        Image(str(tmp_path / "missing.png")).start()

    headless_cv2.set_capture_factory(lambda src: FakeVideoCapture([], opened=False, source=src))
    with pytest.raises(FileNotFoundError):
        Video(str(tmp_path / "missing.mp4")).start()
    assert all(cap.released for cap in headless_cv2.captures)


def test_camera_failed_open_and_callback_exception_release_resources(headless_cv2):
    """T2-A5-2: CameraError on unopened device and callback exceptions always release handles."""
    headless_cv2.set_capture_factory(lambda src: FakeVideoCapture([], opened=False, source=src))
    with pytest.raises(CameraError):
        Camera(camera_id=99).start()

    # Callback raises mid-stream -> capture must still be released and windows destroyed
    frames = [make_bgr_frame(64, 48)]
    headless_cv2.set_capture_factory(lambda src: FakeVideoCapture(frames, opened=True, source=src))

    def exploding_fn(_frame):
        raise RuntimeError("callback failure")

    with pytest.raises(RuntimeError, match="callback failure"):
        Camera(camera_id=0).run(process_fn=exploding_fn)

    assert headless_cv2.captures[-1].released is True
    assert headless_cv2.destroy_calls >= 1


def test_drawers_handle_undetected_and_empty_results_without_error():
    """T2-A5-3: All drawers return clean copies when detected=False or landmarks are empty."""
    img = make_bgr_frame(120, 120, value=50)
    cfg = VisionConfig(landmark=True, connections=True, bbox=True, annotations=True)

    for empty_res in (VisionResult(detected=False), VisionResult(detected=True, landmarks=[])):
        for drawer in (draw_hand_results, draw_face_results, draw_pose_results):
            out = drawer(img, empty_res, cfg, copy=True)
            assert np.array_equal(out, img)
            assert out is not img


def test_overlay_manager_resilience_to_failing_dynamic_callback_and_unknown_color():
    """T2-A5-4: DynamicTextComponent isolates exceptions and unknown color names fall back cleanly."""
    canvas = np.zeros((100, 150, 3), dtype=np.uint8)
    overlay = OverlayManager()
    overlay.add(DynamicTextComponent(lambda: (_ for _ in ()).throw(ValueError("bad hud")), x=10, y=30))
    overlay.add(TextComponent("SAFE", x=10, y=70, color="nonexistent_neon_color"))

    out = overlay.draw(canvas)
    assert out.shape == canvas.shape
    assert np.any(out > 0)


@pytest.mark.parametrize(
    "argv",
    [
        ["demo", "--width", "0"],
        ["demo", "--height", "-5"],
        ["benchmark", "--frames", "0"],
        ["benchmark", "--frames", "abc"],
        ["demo", "--model", "invalid_model"],
    ],
)
def test_cli_rejects_invalid_args_and_handles_no_cameras(argv, capsys, headless_cv2):
    """T2-A5-5: CLI exits with status 2 on invalid args; camera_diagnostics handles zero cameras."""
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2

    headless_cv2.set_capture_factory(lambda src: FakeVideoCapture([], opened=False, source=src))
    camera_diagnostics.main()
    assert "No working cameras found." in capsys.readouterr().out


def test_cli_no_subcommand_prints_help_without_crashing(capsys):
    """T2-A5-6: cli.main([]) prints CLI usage help cleanly without raising SystemExit."""
    cli.main([])
    output = capsys.readouterr().out
    assert "usage: gestures" in output
