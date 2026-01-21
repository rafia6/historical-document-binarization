import numpy as np
import cv2
from math import log10, sqrt

class BinarizationMetrics:
    """
    Implements intrinsic evaluation metrics for binarization.
    Used for DIBCO dataset evaluation.
    Reference: Thesis Proposal [Source 73]
    """

    @staticmethod
    def calculate_fmeasure(pred_img, gt_img):
        """
        Calculates F-Measure (Harmonic mean of Precision and Recall).
        
        Args:
            pred_img: Predicted binary image (0=black/text, 1=white/background)
            gt_img: Ground Truth binary image.
            
        Note: We invert the images so we are counting BLACK pixels (Text)
        as the 'Positive' class.
        """
        # Ensure binary (0, 1) format
        p = (pred_img == 0).astype(int)
        g = (gt_img == 0).astype(int)

        tp = np.sum(p * g)         # True Positives (Correctly identified text)
        fp = np.sum(p * (1 - g))   # False Positives (Background identified as text)
        fn = np.sum((1 - p) * g)   # False Negatives (Text identified as background)

        epsilon = 1e-7 # To avoid division by zero

        precision = tp / (tp + fp + epsilon)
        recall = tp / (tp + fn + epsilon)

        f_measure = (2 * precision * recall) / (precision + recall + epsilon)
        
        return f_measure * 100  # Return as percentage

    @staticmethod
    def calculate_psnr(pred_img, gt_img):
        """
        Calculates Peak Signal-to-Noise Ratio (PSNR).
        Reference: Thesis Proposal [Source 73]
        """
        mse = np.mean((pred_img - gt_img) ** 2)
        if mse == 0:
            return 100  # Perfect match
            
        max_pixel = 1.0 # Since we normalized to 0-1
        psnr = 20 * log10(max_pixel / sqrt(mse))
        
        return psnr

    @staticmethod
    def compute_all(pred_path, gt_path):
        """
        Helper to load images and run all metrics.
        """
        # Load images as grayscale
        pred = cv2.imread(pred_path, 0)
        gt = cv2.imread(gt_path, 0)

        if pred is None or gt is None:
            raise FileNotFoundError("Could not find one of the images.")

        # Resize pred to match GT if necessary (sometimes DIBCO images vary slightly)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))

        # Normalize to 0 and 1
        pred = (pred > 127).astype(float)
        gt = (gt > 127).astype(float)

        return {
            "F-Measure": BinarizationMetrics.calculate_fmeasure(pred, gt),
            "PSNR": BinarizationMetrics.calculate_psnr(pred, gt)
        }