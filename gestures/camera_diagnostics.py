"""Small camera scan and preview utility used by the installed CLI."""

from __future__ import annotations

import cv2

from gestures.input.multi import scan_cameras as _scan_cameras


def scan_cameras(max_index: int = 10) -> list[int]:
    """Return camera indices that open and produce at least one frame."""
    return _scan_cameras(max_index, cv2_module=cv2)


def preview_camera(camera_id: int) -> None:
    """Show a camera preview until the user presses q or Escape."""
    capture = cv2.VideoCapture(camera_id)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Unable to open camera {camera_id}.")

    window_name = f"Gestures camera {camera_id}"
    try:
        while True:
            success, frame = capture.read()
            if not success:
                raise RuntimeError(f"Unable to read a frame from camera {camera_id}.")
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    """Scan camera indices and preview the first working camera."""
    cameras = scan_cameras()
    if not cameras:
        print("No working cameras found.")
        return

    print(f"Working cameras: {', '.join(map(str, cameras))}")
    print("Press q or Escape to close the preview.")
    preview_camera(cameras[0])


__all__ = ["main", "preview_camera", "scan_cameras"]
