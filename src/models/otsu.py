import cv2
import numpy as np
import os

class OtsuBinarizer:
    """
    Implementation of Otsu's Binarization method using OpenCV.
    
    Otsu's method calculates a global threshold by minimizing the 
    intra-class variance of the black and white pixels.
    
    Reference: Thesis Proposal [Source 8]
    """
    def __init__(self):
        self.name = "Otsu"

    def binarize(self, image_path):
        """
        Reads an image and applies Otsu thresholding.
        
        Args:
            image_path (str): Path to the input image.
            
        Returns:
            original_img (numpy array): The grayscale source image.
            binary_img (numpy array): The resulting binary image (0 and 255).
        """
        # 1. Validation
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found at {image_path}")

        # 2. Read the image in Grayscale mode
        # OpenCV loads images as BGR by default, so we force grayscale using 0
        img = cv2.imread(image_path, 0)
        
        if img is None:
            raise ValueError(f"Could not decode image at {image_path}")

        # 3. Preprocessing: Gaussian Blur
        # Otsu is sensitive to noise. A slight blur usually improves the result 
        # by making the histogram peaks (foreground vs background) clearer.
        # (5, 5) is the kernel size, 0 lets OpenCV calculate sigma
        blur = cv2.GaussianBlur(img, (5, 5), 0)

        # 4. Apply Otsu's Thresholding
        # cv2.THRESH_OTSU calculates the optimal threshold value automatically.
        # It returns 'ret' (the calculated threshold) and 'binary_img'.
        ret, binary_img = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Invert if necessary:
        # Historical documents are usually light background with dark text.
        # If your output looks like white text on black background, 
        # you might need: binary_img = cv2.bitwise_not(binary_img)
        # For now, we return standard Otsu output.

        return img, binary_img