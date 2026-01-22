import numpy as np
import cv2
from math import log10, sqrt
from scipy.signal import convolve2d

class BinarizationMetrics:
    """
    Implements intrinsic evaluation metrics: F-Measure, PSNR, NRM, and DRD.
    Reference: Thesis Proposal [Source 73, 110]
    """

    @staticmethod
    def _load_image(input_data):
        if isinstance(input_data, str):
            img = cv2.imread(input_data, 0)
            if img is None:
                raise FileNotFoundError(f"Could not read image: {input_data}")
        elif isinstance(input_data, np.ndarray):
            img = input_data
        else:
            raise ValueError("Input must be a file path or numpy array")
        
        # Normalize to 0 (Text) and 1 (Background) 
        # Note: DIBCO conventions vary, but typically 0=Black/Text.
        # We force binary 0 and 1.
        return (img > 127).astype(int)

    @staticmethod
    def calculate_fmeasure(pred, gt):
        # Invert so 1=Text (Positive Class) for calculation
        p = 1 - pred
        g = 1 - gt

        tp = np.sum(p * g)
        fp = np.sum(p * (1 - g))
        fn = np.sum((1 - p) * g)

        epsilon = 1e-7
        precision = tp / (tp + fp + epsilon)
        recall = tp / (tp + fn + epsilon)

        return (2 * precision * recall) / (precision + recall + epsilon) * 100

    @staticmethod
    def calculate_psnr(pred, gt):
        mse = np.mean((pred - gt) ** 2)
        if mse == 0:
            return 100
        return 20 * log10(1.0 / sqrt(mse))

    @staticmethod
    def calculate_nrm(pred, gt):
        """
        Negative Rate Metric (NRM).
        NRM = (NR_FN + NR_FP) / 2
        Lower is better.
        """
        # Invert: 1=Text, 0=Background
        y_pred = 1 - pred
        y_true = 1 - gt
        
        tp = np.sum(y_pred * y_true)
        fp = np.sum(y_pred * (1 - y_true))
        tn = np.sum((1 - y_pred) * (1 - y_true))
        fn = np.sum((1 - y_pred) * y_true)
        
        nr_fn = fn / (tp + fn + 1e-10)
        nr_fp = fp / (fp + tn + 1e-10)
        
        return (nr_fn + nr_fp) / 2

    @staticmethod
    def calculate_drd(pred, gt):
        """
        Distance Reciprocal Distortion (DRD).
        Lower is better.
        """
        # 1. Calculate Error Map (pixels that differ)
        diff = np.abs(pred - gt)
        if np.sum(diff) == 0:
            return 0.0

        # 2. Create Weight Matrix (5x5) as per DIBCO standard
        # Weights are reciprocal of Euclidean distance
        xm, ym = np.mgrid[-2:3, -2:3]
        with np.errstate(divide='ignore'):
            weights = 1.0 / np.sqrt(xm**2 + ym**2)
        weights[2,2] = 0 # Center is ignored
        weights /= np.sum(weights) # Normalize sum to 1

        # 3. Calculate NUBN (Non-Uniform 8x8 Blocks)
        # We pad to multiples of 8 first
        h, w = gt.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        gt_padded = np.pad(gt, ((0, pad_h), (0, pad_w)), mode='edge')
        
        # Reshape into 8x8 blocks
        blocks = gt_padded.reshape(gt_padded.shape[0]//8, 8, gt_padded.shape[1]//8, 8)
        # A block is non-uniform if it contains both 0 and 1 (std dev > 0)
        block_std = np.std(blocks, axis=(1, 3))
        nubn = np.sum(block_std > 0)
        if nubn == 0: nubn = 1 # Avoid div by zero

        # 4. Calculate DRD Sum
        # Convolution allows us to sum neighbors efficiently
        # We process 'Text' errors and 'Background' errors separately
        
        # If GT is Text (0), we want weighted sum of Text neighbors
        # If GT is Bg (1), we want weighted sum of Bg neighbors
        
        # Inverted GT (1=Text, 0=Bg)
        gt_inv = 1 - gt
        
        # Sum of weights of Text neighbors
        w_text = convolve2d(gt_inv.astype(float), weights, mode='same')
        # Sum of weights of Bg neighbors
        w_bg = convolve2d(gt.astype(float), weights, mode='same')
        
        # Combined weighted error
        # If pixel is error AND GT was Text (gt_inv=1): Cost is w_text
        # If pixel is error AND GT was Bg (gt=1): Cost is w_bg
        drd_sum = np.sum(diff * (gt_inv * w_text + gt * w_bg))

        return drd_sum / nubn

    @staticmethod
    def compute_all(pred_input, gt_input):
        pred = BinarizationMetrics._load_image(pred_input)
        gt = BinarizationMetrics._load_image(gt_input)

        # Safety resize
        if pred.shape != gt.shape:
            pred = cv2.resize(pred.astype(np.float32), (gt.shape[1], gt.shape[0]))
            pred = (pred > 0.5).astype(int)

        return {
            "F-Measure": BinarizationMetrics.calculate_fmeasure(pred, gt),
            "PSNR": BinarizationMetrics.calculate_psnr(pred, gt),
            "DRD": BinarizationMetrics.calculate_drd(pred, gt),
            "NRM": BinarizationMetrics.calculate_nrm(pred, gt)
        }