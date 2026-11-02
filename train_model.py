
import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torch.utils.data import DataLoader


# ---------------- CONFIGURATION ----------------

DATASET_PATH = "chest_xray_dataset"
MODEL_PATH = "models"

BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 0.001
IMAGE_SIZE = 224

os.makedirs(MODEL_PATH, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ---------------- IMAGE TRANSFORMS ----------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ---------------- LOAD DATASET ----------------

train_dataset = datasets.ImageFolder(
    os.path.join(DATASET_PATH, "train"),
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    os.path.join(DATASET_PATH, "val"),
    transform=val_transform
)

class_names = train_dataset.classes
print("\nClasses:", class_names)
print("Class mapping:", train_dataset.class_to_idx)

if train_dataset.class_to_idx != val_dataset.class_to_idx:
    raise ValueError("Training and validation class mappings do not match!")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nTraining images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# ---------------- CLASS WEIGHTS ----------------

class_counts = torch.bincount(
    torch.tensor(train_dataset.targets),
    minlength=len(class_names)
).float()

class_weights = len(train_dataset) / (
    len(class_names) * class_counts
)

class_weights = class_weights.to(device)

print("\nClass counts:", class_counts.tolist())
print("Class weights:", class_weights)


# ---------------- LOAD EFFICIENTNET-B0 ----------------

weights = EfficientNet_B0_Weights.DEFAULT
model = efficientnet_b0(weights=weights)

# Freeze feature extractor for faster CPU training
for parameter in model.features.parameters():
    parameter.requires_grad = False

# Replace final classifier
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(class_names)
)

model = model.to(device)

print("\nEfficientNet-B0 loaded successfully!")


# ---------------- LOSS AND OPTIMIZER ----------------

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = optim.Adam(
    model.classifier.parameters(),
    lr=LEARNING_RATE
)


# ---------------- TRAINING ----------------

best_accuracy = 0.0
best_weights = copy.deepcopy(model.state_dict())

for epoch in range(EPOCHS):

    print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

    model.train()

    # Keep frozen feature extractor in evaluation mode
    model.features.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if (batch_index + 1) % 50 == 0:
            print(
                f"Training batch {batch_index + 1}/"
                f"{len(train_loader)}"
            )

    train_loss = running_loss / total
    train_accuracy = 100 * correct / total


    # ---------------- VALIDATION ----------------

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_loss / val_total
    val_accuracy = 100 * val_correct / val_total

    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")


    # ---------------- SAVE BEST MODEL ----------------

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy
        best_weights = copy.deepcopy(model.state_dict())

        torch.save({
            "model_state_dict": best_weights,
            "class_names": class_names,
            "class_to_idx": train_dataset.class_to_idx,
            "image_size": IMAGE_SIZE,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "frozen_features": True
        }, os.path.join(MODEL_PATH, "efficientnet_b0_best.pth"))

        print("Best model saved successfully!")


print("\n========== TRAINING COMPLETE ==========")
print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
print("Model saved at: models/efficientnet_b0_best.pth")
