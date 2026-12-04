
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

MODEL_PATH = "models/efficientnet_b0_best.pth"
TEST_DIR = "chest_xray_dataset/test"

CLASS_NAMES = [
    "Normal",
    "Pneumonia",
    "Tuberculosis"
]

IMAGE_SIZE = 224
BATCH_SIZE = 32

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\n" + "=" * 60)
print("       EFFICIENTNET-B0 MODEL EVALUATION")
print("=" * 60)

print("Device:", DEVICE)


# =====================================================
# 2. TRAINING HISTORY
# =====================================================

epochs = [1, 2, 3, 4, 5]

train_accuracy = [96.25, 98.79, 98.84, 99.32, 99.16]
val_accuracy = [98.59, 99.01, 99.34, 99.42, 99.42]

train_loss = [0.1769, 0.0660, 0.0519, 0.0378, 0.0369]
val_loss = [0.0689, 0.0362, 0.0270, 0.0269, 0.0211]


# =====================================================
# 3. IMAGE PREPROCESSING
# =====================================================

transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# =====================================================
# 4. LOAD TEST DATASET
# =====================================================

print("\nLoading test dataset...")

if not os.path.isdir(TEST_DIR):
    raise FileNotFoundError(
        f"Test dataset not found: {TEST_DIR}"
    )

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=transform
)

if test_dataset.classes != CLASS_NAMES:
    raise ValueError(
        f"Unexpected class mapping: {test_dataset.classes}"
    )

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("Total Test Images:", len(test_dataset))
print("Classes:", test_dataset.classes)


# =====================================================
# 5. LOAD EFFICIENTNET-B0
# =====================================================

print("\nLoading EfficientNet-B0...")

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Checkpoint not found: {MODEL_PATH}"
    )

model = efficientnet_b0(weights=None)

in_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    in_features,
    len(CLASS_NAMES)
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

if isinstance(checkpoint, dict):

    if "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    elif "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

checkpoint = {
    key.replace("module.", "", 1): value
    for key, value in checkpoint.items()
}

model.load_state_dict(checkpoint)

model = model.to(DEVICE)
model.eval()

print("Model loaded successfully!")


# =====================================================
# 6. MODEL EVALUATION
# =====================================================

print("\nEvaluating test images...")

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )


all_predictions = np.array(all_predictions)
all_labels = np.array(all_labels)


# =====================================================
# 7. CALCULATE OVERALL METRICS
# =====================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)


# =====================================================
# 8. PRINT PERFORMANCE TABLE
# =====================================================

print("\n" + "=" * 60)
print("             FINAL TEST RESULTS")
print("=" * 60)

print(f"{'Metric':<25}{'Score':>15}")
print("-" * 40)

print(f"{'Accuracy':<25}{accuracy * 100:>14.2f}%")
print(f"{'Precision':<25}{precision * 100:>14.2f}%")
print(f"{'Recall':<25}{recall * 100:>14.2f}%")
print(f"{'F1-Score':<25}{f1 * 100:>14.2f}%")

print("-" * 40)

print("Correct Predictions:",
      np.sum(all_predictions == all_labels))

print("Incorrect Predictions:",
      np.sum(all_predictions != all_labels))

print("Total Test Images:",
      len(all_labels))


# =====================================================
# 9. CLASSIFICATION REPORT
# =====================================================

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )
)


# =====================================================
# 10. CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1, 2]
)

print("\nConfusion Matrix:")
print(cm)


# =====================================================
# GRAPH 1: ACCURACY GRAPH
# =====================================================

plt.figure(figsize=(9, 5))

plt.plot(
    epochs,
    train_accuracy,
    marker="o",
    linewidth=2,
    label="Training Accuracy"
)

plt.plot(
    epochs,
    val_accuracy,
    marker="s",
    linewidth=2,
    label="Validation Accuracy"
)

plt.title("Training and Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")

plt.xticks(epochs)
plt.ylim(90, 101)

plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# =====================================================
# GRAPH 2: LOSS GRAPH
# =====================================================

plt.figure(figsize=(9, 5))

plt.plot(
    epochs,
    train_loss,
    marker="o",
    linewidth=2,
    label="Training Loss"
)

plt.plot(
    epochs,
    val_loss,
    marker="s",
    linewidth=2,
    label="Validation Loss"
)

plt.title("Training and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")

plt.xticks(epochs)

plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# =====================================================
# GRAPH 3: CONFUSION MATRIX
# =====================================================

fig, ax = plt.subplots(figsize=(7, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("EfficientNet-B0 Confusion Matrix")
plt.tight_layout()
plt.show()


# =====================================================
# GRAPH 4: OVERALL PERFORMANCE METRICS
# =====================================================

metric_names = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
]

metric_values = [
    accuracy * 100,
    precision * 100,
    recall * 100,
    f1 * 100
]

plt.figure(figsize=(9, 5))

bars = plt.bar(
    metric_names,
    metric_values
)

plt.title("EfficientNet-B0 Performance Metrics")
plt.ylabel("Score (%)")
plt.ylim(0, 105)

for bar, value in zip(bars, metric_values):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()
plt.show()


# =====================================================
# 11. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 60)
print("             EVALUATION COMPLETED")
print("=" * 60)

print("Model:", "EfficientNet-B0")
print("Test Images:", len(test_dataset))

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-Score:  {f1 * 100:.2f}%")

print("\nFour performance graphs displayed successfully.")
print("No graphs or images were saved.")

print("=" * 60)
