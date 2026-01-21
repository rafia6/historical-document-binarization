import os
import cv2
import glob
from tqdm import tqdm  # Progress bar library (pip install tqdm)

# Import your models from the src package
from src.models import OtsuBinarizer, SauvolaBinarizer

# --- Configuration ---
INPUT_DIR = "data/DIBCO"        # Folder containing your raw images
OUTPUT_DIR = "results"          # Folder where results will be saved
EXTENSIONS = ["*.jpg", "*.png", "*.bmp"] # Supported image formats

def main():
    # 1. Setup Output Directories
    # We create separate subfolders for each model to keep things organized
    otsu_dir = os.path.join(OUTPUT_DIR, "traditional_otsu")
    sauvola_dir = os.path.join(OUTPUT_DIR, "traditional_sauvola")
    
    os.makedirs(otsu_dir, exist_ok=True)
    os.makedirs(sauvola_dir, exist_ok=True)

    # 2. Initialize Models
    # You can easily add more models here later (e.g., DeepOtsu)
    models = [
        OtsuBinarizer(),
        SauvolaBinarizer(window_size=25, k=0.2) # Tunable parameters
    ]

    # 3. Collect Image Paths
    image_paths = []
    for ext in EXTENSIONS:
        image_paths.extend(glob.glob(os.path.join(INPUT_DIR, ext)))
    
    print(f"Found {len(image_paths)} images in {INPUT_DIR}")
    print("-" * 30)

    # 4. Processing Loop
    # We use tqdm to show a progress bar (helpful when processing dataset batches)
    for img_path in tqdm(image_paths, desc="Processing Images"):
        filename = os.path.basename(img_path)
        
        for model in models:
            try:
                # Apply binarization
                _, binary_result = model.binarize(img_path)
                
                # Determine save path based on model name
                if "Otsu" in model.name:
                    save_path = os.path.join(otsu_dir, filename)
                else:
                    save_path = os.path.join(sauvola_dir, filename)
                
                # Save the result
                cv2.imwrite(save_path, binary_result)
                
            except Exception as e:
                print(f"Failed to process {filename} with {model.name}: {e}")

    print("-" * 30)
    print("Processing complete.")
    print(f"Otsu results saved to: {otsu_dir}")
    print(f"Sauvola results saved to: {sauvola_dir}")

if __name__ == "__main__":
    main()