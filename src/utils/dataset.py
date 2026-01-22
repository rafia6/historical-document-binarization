import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class DIBCODataset(Dataset):
    """
    PyTorch Dataset for DIBCO that applies on-the-fly augmentations.
    Matches Thesis Proposal requirements [Source 47].
    """
    def __init__(self, images_dir, masks_dir, augmentation=True):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.image_ids = sorted(os.listdir(images_dir))
        
        # Define the Augmentation Pipeline
        if augmentation:
            self.transform = A.Compose([
                # 1. Geometric (spatial) transforms
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5),
                
                # 2. Pixel-level (color/noise) transforms
                # Simulate degradation types: noise, blur, fading
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                A.GaussianBlur(blur_limit=(3, 7), p=0.3),
                A.RandomBrightnessContrast(p=0.5),
                
                # 3. Normalization (Required for Deep Learning)
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ])
        else:
            # For Validation/Testing: Only Normalize, no flips/noise
            self.transform = A.Compose([
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ])

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        # Load Image and Mask
        img_name = self.image_ids[idx]
        img_path = os.path.join(self.images_dir, img_name)
        mask_path = os.path.join(self.masks_dir, img_name)

        # Read Image (RGB for Deep Learning models usually, even if grayscale source)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Read Mask (Grayscale)
        mask = cv2.imread(mask_path, 0)
        
        # Binarize Mask (Ensure 0 and 1)
        # 0 = Background, 1 = Text (or vice versa, strictly check your convention)
        mask = (mask < 127).astype(np.float32) 

        # Apply Augmentations
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        # Add channel dimension to mask: (H, W) -> (1, H, W)
        mask = mask.unsqueeze(0)

        return image, mask