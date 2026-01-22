import os
import cv2
import pandas as pd
import numpy as np
from tqdm import tqdm
from glob import glob

# Import your modules
from src.models import OtsuBinarizer, SauvolaBinarizer
from src.evaluation.metrics import BinarizationMetrics

# --- Configuration ---
IMG_DIR = "data/DIBCO/normalized/images"
GT_DIR = "data/DIBCO/normalized/gt"
RESULTS_FILE = "baseline_results.csv"

def main():
    # 1. Setup Models
    # Using the window sizes we fixed earlier (must be ODD)
    models = [
        OtsuBinarizer(),
        SauvolaBinarizer(window_size=25, k=0.2), 
        SauvolaBinarizer(window_size=51, k=0.2)
    ]

    img_paths = sorted(glob(os.path.join(IMG_DIR, "*.jpg")))
    results = []

    print(f"Benchmarking {len(models)} models on {len(img_paths)} images...")
    print("Metrics: F-Measure, PSNR, DRD, NRM")

    for img_path in tqdm(img_paths):
        filename = os.path.basename(img_path)
        gt_filename = filename.replace(".jpg", ".png")
        gt_path = os.path.join(GT_DIR, gt_filename)

        if not os.path.exists(gt_path):
            continue

        # Load GT
        gt_img = cv2.imread(gt_path, 0)
        
        for model in models:
            try:
                # Binarize
                _, binary_pred = model.binarize(img_path)
                
                # Calculate All Metrics
                scores = BinarizationMetrics.compute_all(binary_pred, gt_img)
                
                results.append({
                    "Image": filename,
                    "Model": model.name,
                    "F-Measure": scores["F-Measure"],
                    "PSNR": scores["PSNR"],
                    "DRD": scores["DRD"],
                    "NRM": scores["NRM"]
                })
                
            except Exception as e:
                print(f"Error on {filename} with {model.name}: {e}")

    # 3. Save and Summarize
    if not results:
        print("No results generated.")
        return

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_FILE, index=False)
    
    print("\n" + "="*60)
    print("BASELINE RESULTS SUMMARY (Mean Scores)")
    print("="*60)
    
    # Group by Model and calculate mean for all 4 metrics
    summary = df.groupby("Model")[["F-Measure", "PSNR", "DRD", "NRM"]].mean()
    
    # Formatting for cleaner output
    pd.set_option('display.float_format', '{:.4f}'.format)
    print(summary)
    print("="*60)
    print(f"Detailed results saved to {RESULTS_FILE}")

if __name__ == "__main__":
    main()