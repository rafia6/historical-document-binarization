'''import cv2
import numpy as np
from skimage.filters import threshold_sauvola
from .base import Binarizer

class OtsuBinarizer(Binarizer):
    def __init__(self):
        super().__init__("Otsu")

    def binarize(self, image: np.ndarray) -> np.ndarray:
        # Ensure image is 8-bit integer (0-255) for OpenCV
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
            
        # Otsu's thresholding
        thresh_val, binary = cv2.threshold(
            image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        
        # Normalize to 0 and 1 for evaluation consistency
        return binary // 255

class SauvolaBinarizer(Binarizer):
    def __init__(self, window_size=25, k=0.2):
        super().__init__(f"Sauvola_w{window_size}_k{k}")
        self.window_size = window_size
        self.k = k

    def binarize(self, image: np.ndarray) -> np.ndarray:
        # Sauvola implementation from scikit-image
        thresh_map = threshold_sauvola(
            image, window_size=self.window_size, k=self.k
        )
        
        # Create binary mask: Pixel > Threshold is Foreground (usually)
        # Note: Check if input text is dark-on-light or light-on-dark
        binary = (image > thresh_map).astype(np.uint8)
        
        return binary'''