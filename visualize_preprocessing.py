from pathlib import Path
import random
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import torch
from torchvision import transforms

# Dataset location
DATASET_DIR = Path("chest_xray_dataset")

CLASSES = ["Normal", "Pneumonia", "Tuberculosis"]

# EfficientNet-B0 preprocessing
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Reverse normalization for displaying the processed image
def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image = tensor.cpu() * std + mean
    image = image.clamp(0, 1)

    return image.permute(1, 2, 0).numpy()


fig, axes = plt.subplots(3, 2, figsize=(10, 13))

for row, class_name in enumerate(CLASSES):

    folder = DATASET_DIR / "train" / class_name

    images = list(folder.glob("*"))

    if not images:
        print("No images found:", folder)
        continue

    image_path = random.choice(images)

    # Load original image
    original = Image.open(image_path).convert("RGB")

    # Apply preprocessing
    processed = preprocess(original)

    # Display original image
    axes[row, 0].imshow(original)
    axes[row, 0].set_title(f"{class_name} - Before Preprocessing")
    axes[row, 0].axis("off")

    # Display processed image
    processed_image = denormalize(processed)

    axes[row, 1].imshow(processed_image)
    axes[row, 1].set_title(f"{class_name} - After Preprocessing")
    axes[row, 1].axis("off")

    print(f"\n{class_name}")
    print("Original image size:", original.size)
    print("Processed tensor shape:", processed.shape)
    print("Tensor data type:", processed.dtype)

plt.tight_layout()
plt.show()