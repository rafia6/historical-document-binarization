# File: src/models/sauvola.py

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

class SauvolaBinarizer:
    """
    Implementation of Sauvola's Adaptive Binarization.
    Reference: Thesis Proposal [Source 8]
    """
    def __init__(self, window_size=25, k=0.2):
        """
        Args:
            window_size (int): Size of the pixel neighborhood (must be odd).
            k (float): Sensitivity factor (usually 0.2 - 0.5).
        """
        self.name = f"Sauvola (w={window_size}, k={k})"
        self.window_size = window_size
        self.k = k

    def binarize(self, image_path):
        """
        Reads an image and applies Sauvola local thresholding.
        """
        # 1. Read Image in Grayscale
        img = cv2.imread(image_path, 0)
        if img is None:
            raise FileNotFoundError(f"Image not found at {image_path}")

        # 2. Compute the Local Threshold Map
        # Scikit-image implementation is highly optimized [cite: 8]
        thresh_map = threshold_sauvola(img, window_size=self.window_size, k=self.k)

        # 3. Apply Threshold
        # Pixels brighter than the local threshold are background (1/255)
        # Pixels darker than the local threshold are foreground (0)
        # Note: We cast to uint8 (0 or 255) to match OpenCV format
        binary_img = (img > thresh_map).astype(np.uint8) * 255

        return img, binary_img