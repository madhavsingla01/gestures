import cv2
import numpy as np
from typing import Callable, Union
from abc import ABC, abstractmethod

from gestures.drawing.colors import COLORS, resolve_color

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


__all__ = [
    "COLORS",
    "resolve_color",
    "UIComponent",
    "TextComponent",
    "DynamicTextComponent",
    "OverlayManager",
]
