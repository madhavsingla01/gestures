"""Base class for all input sources (Camera, Video, Image)."""

from abc import ABC, abstractmethod
from typing import Callable, Any
import numpy as np


class BaseInput(ABC):
    """Abstract base class for input sources."""
    
    @abstractmethod
    def start(self) -> 'BaseInput':
        """Initialize and open the input source."""
        pass
        
    @abstractmethod
    def stop(self) -> None:
        """Release the input resources."""
        pass
        
    @abstractmethod
    def run(self, process_fn: Callable[[np.ndarray], np.ndarray] | None = None, **kwargs: Any) -> None:
        """Run the input loop, yielding or displaying frames."""
        pass
