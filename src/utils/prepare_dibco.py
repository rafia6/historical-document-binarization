import os
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm

# --- Configuration ---
PATCH_SIZE = 256
STRIDE = 128  # Overlap of 50% helps the model learn edge continuity
INPUT_DIR = "data/DIBCO/normalized"  # <--- CHANGED THIS
OUTPUT_DIR = "data/DIBCO/processed/train_patches"

def create_patches(image_path, gt_path, output_dir, patch_size=256, stride=128):
    """
    Slices an image and its ground truth into smaller patches.
    """
    img_name = os.path.basename(image_path).split('.')[0]
    
    # Read Image and GT
    img = cv2.imread(image_path, 0)  # Grayscale
    gt = cv2.imread(gt_path, 0)      # Grayscale (Binary)

    if img is None or gt is None:
        print(f"Warning: Could not read {img_name}")
        return

    # Ensure GT is binary (0 and 255)
    _, gt = cv2.threshold(gt, 127, 255, cv2.THRESH_BINARY)

    h, w = img.shape
    
    # Sliding window loops
    count = 0
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            # Extract crops
            img_patch = img[y:y+patch_size, x:x+patch_size]
            gt_patch = gt[y:y+patch_size, x:x+patch_size]

            # Save patches
            # We save them with matching IDs so the DataLoader can pair them later
            save_name = f"{img_name}_{y}_{x}.png"
            
            # Create subfolders for better organization
            img_out = os.path.join(output_dir, "images")
            gt_out = os.path.join(output_dir, "gt")
            os.makedirs(img_out, exist_ok=True)
            os.makedirs(gt_out, exist_ok=True)

            cv2.imwrite(os.path.join(img_out, save_name), img_patch)
            cv2.imwrite(os.path.join(gt_out, save_name), gt_patch)
            count += 1

def main():
    # 1. Setup paths
    img_paths = sorted(glob(os.path.join(INPUT_DIR, "images", "*.*")))
    gt_paths = sorted(glob(os.path.join(INPUT_DIR, "gt", "*.*")))

    # 2. Check alignment
    # Assumes filenames match (e.g., img_01.jpg and img_01_gt.png)
    # You might need to manually rename files if DIBCO years use different conventions
    print(f"Found {len(img_paths)} images and {len(gt_paths)} GT masks.")

    # 3. Generate Patches
    print(f"Generating {PATCH_SIZE}x{PATCH_SIZE} patches...")
    for img_p, gt_p in tqdm(zip(img_paths, gt_paths), total=len(img_paths)):
        create_patches(img_p, gt_p, OUTPUT_DIR, PATCH_SIZE, STRIDE)

    print("Data preparation complete.")

if __name__ == "__main__":
    main()