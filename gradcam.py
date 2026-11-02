
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from tkinter import Tk, filedialog
from torchvision import transforms
from torchvision.models import efficientnet_b0


# ---------------- CONFIGURATION ----------------

MODEL_FILE = "models/efficientnet_b0_best.pth"
IMAGE_SIZE = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ---------------- SELECT X-RAY IMAGE ----------------

root = Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Select Chest X-ray Image",
    filetypes=[
        ("Image Files", "*.png *.jpg *.jpeg *.bmp")
    ]
)

root.destroy()

if not image_path:
    print("No image selected.")
    exit()

original_image = Image.open(image_path).convert("RGB")

print("Selected image:", image_path)


# ---------------- PREPROCESS IMAGE ----------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

input_tensor = transform(original_image).unsqueeze(0).to(device)


# ---------------- LOAD MODEL ----------------

checkpoint = torch.load(
    MODEL_FILE,
    map_location=device,
    weights_only=True
)

class_names = checkpoint["class_names"]

model = efficientnet_b0(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(class_names)
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

print("EfficientNet-B0 loaded successfully!")


# ---------------- GRAD-CAM SETUP ----------------

target_layer = model.features[-1]

activations = []
gradients = []


def forward_hook(module, input, output):
    activations.append(output)


def backward_hook(module, grad_input, grad_output):
    gradients.append(grad_output[0])


target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)


# ---------------- PREDICTION ----------------

model.zero_grad()

outputs = model(input_tensor)

probabilities = torch.softmax(outputs, dim=1)

predicted_class = torch.argmax(probabilities, dim=1).item()

confidence = probabilities[0, predicted_class].item() * 100

predicted_name = class_names[predicted_class]

print("\n========== PREDICTION ==========")
print("Predicted Class:", predicted_name)
print(f"Confidence: {confidence:.2f}%")


# ---------------- GENERATE GRAD-CAM ----------------

score = outputs[0, predicted_class]

score.backward()

feature_map = activations[0]
gradient = gradients[0]

weights = gradient.mean(dim=(2, 3), keepdim=True)

cam = (weights * feature_map).sum(dim=1)

cam = torch.relu(cam)

cam = cam[0].detach().cpu().numpy()

cam = cam - cam.min()

if cam.max() > 0:
    cam = cam / cam.max()

heatmap = Image.fromarray(
    np.uint8(cam * 255)
)

heatmap = heatmap.resize(
    original_image.size,
    Image.Resampling.BILINEAR
)

heatmap = np.array(heatmap) / 255.0


# ---------------- DISPLAY RESULTS ----------------

plt.figure(figsize=(15, 5))

# Original X-ray
plt.subplot(1, 3, 1)
plt.imshow(original_image, cmap="gray")
plt.title("Original X-ray")
plt.axis("off")

# Grad-CAM
plt.subplot(1, 3, 2)
plt.imshow(heatmap, cmap="jet")
plt.title("Grad-CAM Heatmap")
plt.axis("off")

# Overlay
plt.subplot(1, 3, 3)
plt.imshow(original_image, cmap="gray")
plt.imshow(heatmap, cmap="jet", alpha=0.4)
plt.title("Grad-CAM Overlay")
plt.axis("off")

plt.suptitle(
    f"Prediction: {predicted_name} | "
    f"Confidence: {confidence:.2f}%",
    fontsize=14
)

plt.tight_layout()
plt.show()

print("\nGrad-CAM completed successfully!")
