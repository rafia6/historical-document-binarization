import os
import cv2
import shutil
import numpy as np
from glob import glob
from tqdm import tqdm

# --- Configuration based on your file tree ---
RAW_ROOT = "data/DIBCO"  # Where your current folders are
OUTPUT_ROOT = "data/DIBCO/normalized"

# Map: Year -> (Image Folder, GT Folder, GT Suffix)
# set GT Folder to None if images and GT are in the same directory
DATA_MAP = [
    # 2009 (Split into Hand/Printed)
    ("2009", "DIBCO 2009/DIBC02009_Test_images-handwritten (1)", "DIBCO 2009/DIBCO2009-GT-Test-images_handwritten", ""),
    ("2009", "DIBCO 2009/DIBCO2009_Test_images-printed", "DIBCO 2009/DIBCO2009-GT-Test-images_printed", ""),
    
    # 2010 (Uses _estGT)
    ("2010", "DIBCO 2010/H_DIBCO2010_test_images", "DIBCO 2010/H_DIBCO2010_GT", "_estGT"),
    
    # 2011 (Co-located files)
    ("2011", "DIBCO 2011/DIBCO11-handwritten", None, "_GT"),
    ("2011", "DIBCO 2011/DIBCO11-machine_printed", None, "_GT"),
    
    # 2012 (Co-located files)
    ("2012", "DIBCO 2012/H-DIBCO2012-dataset/H-DIBCO2012-dataset", None, "_GT"),
    
    # 2013 (Uses _estGT)
    ("2013", "DIBCO 2013/DIBCO2013-dataset/OriginalImages", "DIBCO 2013/DIBCO2013-dataset/GTimages", "_estGT"),
    
    # 2014 (Uses _estGT)
    ("2014", "DIBCO 2014/original_images", "DIBCO 2014/GT", "_estGT"),
    
    # 2016 (Uses _gt)
    ("2016", "DIBCO 2016/DIPCO2016_dataset", "DIBCO 2016/DIPCO2016_Dataset_GT", "_gt"),
    
    # 2017 (Uses _gt)
    ("2017", "DIBCO 2017/Dataset", "DIBCO 2017/GT", "_gt"),
    
    # 2018 (Uses _gt)
    ("2018", "DIBCO 2018/dataset", "DIBCO 2018/dibco2018-GT/gt", "_gt"),
    
    # 2019 (Exact match names, split into 1 and 2)
    ("2019", "DIBCO 2019/Dataset", "DIBCO 2019/GT", ""),
    ("2019", "DIBCO 2019/Dataset 2", "DIBCO 2019/GT 2", "")
]

def ensure_binary_gt(gt_img):
    """Force GT to be 0 (Text) and 255 (Background)"""
    # DIBCO GTs are usually 0=Text, 255=Background.
    # Some TIFFs might be compressed or different.
    if len(gt_img.shape) > 2:
        gt_img = cv2.cvtColor(gt_img, cv2.COLOR_BGR2GRAY)
    
    # Threshold to be safe
    _, binary = cv2.threshold(gt_img, 127, 255, cv2.THRESH_BINARY)
    return binary

def process_dataset():
    # Setup Output Dirs
    out_img_dir = os.path.join(OUTPUT_ROOT, "images")
    out_gt_dir = os.path.join(OUTPUT_ROOT, "gt")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_gt_dir, exist_ok=True)

    total_pairs = 0

    for year, img_sub, gt_sub, suffix in DATA_MAP:
        img_folder = os.path.join(RAW_ROOT, img_sub)
        
        # Handle cases where GT is in the same folder or separate
        if gt_sub:
            gt_folder = os.path.join(RAW_ROOT, gt_sub)
        else:
            gt_folder = img_folder # Co-located

        # Get all images
        types = ('*.bmp', '*.jpg', '*.png', '*.tif', '*.tiff')
        images = []
        for t in types:
            images.extend(glob(os.path.join(img_folder, t)))

        print(f"Processing {year} ({len(images)} candidates)...")

        for img_path in images:
            filename = os.path.basename(img_path)
            name_no_ext = os.path.splitext(filename)[0]
            
            # Skip if this file IS a Ground Truth file (for co-located folders)
            if "_GT" in name_no_ext or "_gt" in name_no_ext:
                continue

            # Find matching GT
            # We look for files starting with the name + suffix
            gt_candidates = glob(os.path.join(gt_folder, f"{name_no_ext}{suffix}.*"))
            
            if not gt_candidates:
                # Try handling "estGT" vs "GT" inconsistencies if strict match fails
                continue
                
            gt_path = gt_candidates[0]

            # Read and Verify
            img = cv2.imread(img_path)
            gt = cv2.imread(gt_path)

            if img is None or gt is None:
                print(f"  Error reading pair: {filename}")
                continue

            # Process GT
            gt = ensure_binary_gt(gt)

            # New standard name: Year_OriginalName
            new_name = f"{year}_{name_no_ext}"
            
            # Save Normalized
            cv2.imwrite(os.path.join(out_img_dir, f"{new_name}.jpg"), img) # Save all as JPG
            cv2.imwrite(os.path.join(out_gt_dir, f"{new_name}.png"), gt)   # Save all GT as PNG
            
            total_pairs += 1

    print("-" * 30)
    print(f"Normalization Complete. Found {total_pairs} valid image/GT pairs.")
    print(f"Data saved to: {OUTPUT_ROOT}")

if __name__ == "__main__":
    process_dataset()