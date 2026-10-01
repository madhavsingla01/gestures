"""Custom exceptions for the gestures library with built-in troubleshooting."""

class GesturesError(Exception):
    """Base exception for the gestures library."""
    
    def __init__(self, message: str, solution: str | None = None):
        self.message = message
        self.solution = solution
        
        full_message = f"\n❌ ERROR: {self.message}"
        if self.solution:
            full_message += f"\n💡 SOLUTION: {self.solution}\n"
            
        super().__init__(full_message)


class ModelLoadError(GesturesError):
    """Raised when a MediaPipe .task model file cannot be loaded."""
    
    def __init__(self, model_path: str, reason: str = "File not found"):
        message = f"Failed to load vision model at path: '{model_path}'. Reason: {reason}"
        solution = (
            "1. Verify that the file actually exists at that location.\n"
            "   2. If using relative paths, remember they are relative to where you ran the script.\n"
            "   3. Try using absolute paths (e.g. pathlib.Path(__file__).parent / 'model.task').\n"
            "   4. If you didn't provide a path, ensure the library was installed correctly and bundles the default models."
        )
        super().__init__(message, solution)


class DetectionError(GesturesError):
    """Raised when the MediaPipe pipeline crashes during frame processing."""
    
    def __init__(self, detail: str):
        message = f"Vision model crashed during detection: {detail}"
        solution = (
            "1. Check if the input frame is None or corrupted.\n"
            "   2. Ensure the frame format is BGR (standard OpenCV format).\n"
            "   3. Verify you have enough system memory."
        )
        super().__init__(message, solution)


class CameraError(GesturesError):
    """Raised when the webcam cannot be accessed."""
    
    def __init__(self, camera_id: int | str):
        message = f"Failed to initialize camera with ID: {camera_id}"
        solution = (
            "1. Try changing the camera_id (e.g., to 1 or 2 instead of 0).\n"
            "   2. Ensure no other applications (Zoom, OBS, browser) are using the camera.\n"
            "   3. On Windows, check 'Camera privacy settings' and allow Desktop apps to access the camera.\n"
            "   4. Try forcing the DirectShow backend by passing camera_id=cv2.CAP_DSHOW."
        )
        super().__init__(message, solution)
