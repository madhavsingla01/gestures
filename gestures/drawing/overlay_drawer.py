import cv2
import numpy as np
from typing import Callable, Any, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod

# Common colors mapped to BGR tuples for OpenCV
COLORS: dict[str, tuple[int, int, int]] = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
    "yellow": (0, 255, 255),
    "cyan": (255, 255, 0),
    "magenta": (255, 0, 255),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "gray": (128, 128, 128),
    "orange": (0, 165, 255),
    "purple": (128, 0, 128)
}

def resolve_color(color: Union[tuple[int, int, int], str]) -> tuple[int, int, int]:
    """Converts a string color name to a BGR tuple, or returns the tuple as-is."""
    if isinstance(color, str):
        color_lower = color.lower()
        if color_lower in COLORS:
            return COLORS[color_lower]
        return (255, 255, 255) # default to white if not found
    return color

class UIComponent(ABC):
    """Abstract base class for all UI overlay components."""
    
    @abstractmethod
    def draw(self, image: np.ndarray) -> np.ndarray:
        """Renders the component onto the image frame."""
        pass

class TextComponent(UIComponent):
    """A static text overlay component."""
    
    def __init__(self, text: str, x: int = 30, y: int = 80, 
                 scale: float = 1.0, color: Union[tuple[int, int, int], str] = "white", 
                 thickness: int = 2, font: int = cv2.FONT_HERSHEY_SIMPLEX):
        self.text = text
        self.x = x
        self.y = y
        self.scale = scale
        self.color = resolve_color(color)
        self.thickness = thickness
        self.font = font
        
    def draw(self, image: np.ndarray) -> np.ndarray:
        cv2.putText(image, self.text, (self.x, self.y), self.font, 
                    self.scale, self.color, self.thickness, cv2.LINE_AA)
        return image

class DynamicTextComponent(UIComponent):
    """A text overlay component that updates its content dynamically via a callback."""
    
    def __init__(self, callback: Callable[[], str], x: int = 30, y: int = 80, 
                 scale: float = 1.0, color: Union[tuple[int, int, int], str] = "white", 
                 thickness: int = 2, font: int = cv2.FONT_HERSHEY_SIMPLEX):
        self.callback = callback
        self.x = x
        self.y = y
        self.scale = scale
        self.color = resolve_color(color)
        self.thickness = thickness
        self.font = font
        
    def draw(self, image: np.ndarray) -> np.ndarray:
        try:
            text = self.callback()
            if text:
                cv2.putText(image, text, (self.x, self.y), self.font, 
                            self.scale, self.color, self.thickness, cv2.LINE_AA)
        except Exception:
            pass
        return image

class OverlayManager:
    """Manages rendering of multiple UI components onto video frames."""
    
    def __init__(self):
        self.components: list[UIComponent] = []

    def add(self, component: UIComponent) -> None:
        """Add a UI component to the rendering pipeline."""
        self.components.append(component)

    def draw(self, image: np.ndarray) -> np.ndarray:
        """Draws all UI components onto the image."""
        output_image = np.copy(image)
        for component in self.components:
            output_image = component.draw(output_image)
        return output_image
