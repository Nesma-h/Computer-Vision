from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

images_dir = Path("data/raw/images")
masks_dir = Path("data/raw/masks")

images = sorted(images_dir.glob("*.png"))
masks = sorted(masks_dir.glob("*.png"))

print(f"Number of images: {len(images)}")
print(f"Number of masks: {len(masks)}")

assert len(images) == len(masks), "Images and masks count mismatch!"

# Display 4 samples
fig, axes = plt.subplots(4, 3, figsize=(12, 16))

for i in range(4):
    image = Image.open(images[i]).convert("RGB")
    mask = Image.open(masks[i]).convert("L")

    image_array = np.array(image)
    mask_array = np.array(mask)

    axes[i, 0].imshow(image_array)
    axes[i, 0].set_title("MRI Image")

    axes[i, 1].imshow(mask_array, cmap="gray")
    axes[i, 1].set_title("Ground Truth Mask")

    axes[i, 2].imshow(image_array)
    axes[i, 2].imshow(mask_array, cmap="jet", alpha=0.4)
    axes[i, 2].set_title("Overlay")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()
plt.savefig("dataset_samples.png", dpi=150)
plt.show()

print("Visualization saved to dataset_samples.png")