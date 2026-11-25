"""Regression tests for the installed command-line entry points and assets."""

from pathlib import Path

import pytest


def test_cli_camera_command_uses_packaged_diagnostics(monkeypatch):
    from gestures import cli

    called = []
    monkeypatch.setattr("gestures.camera_diagnostics.main", lambda: called.append(True))

    cli.cmd_test_cam(None)

    assert called == [True]


def test_camera_scan_releases_every_probed_device(monkeypatch):
    from gestures.camera_diagnostics import scan_cameras

    captures = []

    class Capture:
        def __init__(self, index):
            self.index = index
            self.released = False
            captures.append(self)

        def isOpened(self):
            return self.index != 1

        def read(self):
            return self.index != 1, None

        def release(self):
            self.released = True

    monkeypatch.setattr("gestures.camera_diagnostics.cv2.VideoCapture", Capture)

    assert scan_cameras(max_index=4) == [0, 2, 3]
    assert all(capture.released for capture in captures)


@pytest.mark.parametrize(
    "filename",
    ["hand_landmarker.task", "face_landmarker.task", "pose_landmarker.task"],
)
def test_bundled_model_assets_are_present(filename):
    from gestures.models import get_model_path

    path: Path = get_model_path(filename)

    assert path.is_file()
    assert path.stat().st_size > 0


@pytest.mark.parametrize(
    "arguments",
    [
        ["demo", "--width", "0"],
        ["demo", "--height", "-1"],
        ["benchmark", "--frames", "0"],
        ["benchmark", "--frames", "not-a-number"],
    ],
)
def test_cli_rejects_invalid_positive_integer_arguments(arguments):
    from gestures.cli import main

    with pytest.raises(SystemExit) as error:
        main(arguments)

    assert error.value.code == 2
