from src.utils.dataset import DIBCODataset
import matplotlib.pyplot as plt

# Test the dataset
ds = DIBCODataset(
    "data/DIBCO/processed/train_patches/images",
    "data/DIBCO/processed/train_patches/gt",
    augmentation=True
)

img, mask = ds[0] # Get first sample

# Visualization
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Augmented Image")
# Un-normalize for display
plt.imshow(img.permute(1, 2, 0).numpy() * 0.2 + 0.5) 

plt.subplot(1, 2, 2)
plt.title("Matching Augmented Mask")
plt.imshow(mask.squeeze().numpy(), cmap='gray')
plt.show()