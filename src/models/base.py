'''from abc import ABC, abstractmethod
import numpy as np

class Binarizer(ABC):
    """Abstract base class for all binarization models."""
    
    def __init__(self, name):
        self.name = name

    @abstractmethod
    def binarize(self, image: np.ndarray) -> np.ndarray:
        """
        Input: Grayscale image (H, W) normalized 0-1 or 0-255
        Output: Binary mask (H, W) with 0 and 1
        """
        pass'''