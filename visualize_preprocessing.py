
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
from tkinter import Tk, filedialog


# =====================================
# CONFIGURATION
# =====================================

OUTPUT_FOLDER = "processed_images"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# =====================================
# SELECT CHEST X-RAY IMAGE
# =====================================

root = Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Select Chest X-ray Image",
    filetypes=[
        ("Image files", "*.jpg *.jpeg *.png *.bmp")
    ]
)

root.destroy()

if not image_path:
    print("No image selected.")
    raise SystemExit


# =====================================
# LOAD ORIGINAL IMAGE
# =====================================

original_image = Image.open(image_path).convert("RGB")


# =====================================
# PREPROCESSING TRANSFORMATIONS
# =====================================

preprocess = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# =====================================
# APPLY PREPROCESSING
# =====================================

processed_tensor = preprocess(original_image)

print("\nIMAGE PREPROCESSING DETAILS")
print("-" * 50)

print("Original image size:", original_image.size)
print("Processed image size:", (224, 224))
print("Tensor shape:", tuple(processed_tensor.shape))
print("Normalization: ImageNet Mean and Standard Deviation")

print("\nPreprocessing completed successfully!")


# =====================================
# CREATE DISPLAY IMAGE
# =====================================

# Reverse normalization for visualization
display_tensor = processed_tensor.clone()

mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

display_tensor = display_tensor * std + mean

display_tensor = torch.clamp(display_tensor, 0, 1)

processed_image = transforms.ToPILImage()(display_tensor)


# =====================================
# DISPLAY ORIGINAL AND PROCESSED IMAGE
# =====================================

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(original_image)
plt.title("Original Chest X-ray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(processed_image)
plt.title("Preprocessed X-ray (224 x 224)")
plt.axis("off")

plt.tight_layout()
plt.show()


# =====================================
# SAVE PREPROCESSED IMAGE
# =====================================

filename = os.path.splitext(
    os.path.basename(image_path)
)[0]

save_path = os.path.join(
    OUTPUT_FOLDER,
    filename + "_processed.png"
)

processed_image.save(save_path)

# Save normalized tensor separately
tensor_path = os.path.join(
    OUTPUT_FOLDER,
    filename + "_tensor.pt"
)

torch.save(processed_tensor, tensor_path)

print("\nSaved files:")
print("Processed image:", save_path)
print("Normalized tensor:", tensor_path)

print("\nIMAGE PREPROCESSING FINISHED")
