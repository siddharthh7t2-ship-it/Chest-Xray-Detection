import os
import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import cv2

from PIL import Image, UnidentifiedImageError
from tkinter import Tk, filedialog
from torchvision import transforms
from torchvision.models import efficientnet_b0


# =====================================================
# 1. CONFIGURATION
# =====================================================

MODEL_PATH = "models/efficientnet_b0_best.pth"

CLASS_NAMES = ["Normal", "Pneumonia", "Tuberculosis"]

IMAGE_SIZE = 224
OVERLAY_ALPHA = 0.38

# "gradcam" is the recommended default.
# You can try "gradcam++" and compare the resulting explanations.
CAM_METHOD = "gradcam"

# Light smoothing reduces blocky appearance without changing the model.
SMOOTH_HEATMAP = True
HEATMAP_BLUR_KERNEL = 5       # Must be an odd number: 3, 5, 7, ...
COLOR_MAP = cv2.COLORMAP_TURBO

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Keep this preprocessing identical to the preprocessing used during training.
TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================================================
# 2. LOAD TRAINED EFFICIENTNET-B0
# =====================================================

def load_model():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}\n"
            "Run this program from your project root directory."
        )

    print("\nLoading EfficientNet-B0...")

    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(CLASS_NAMES))

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

    if not isinstance(checkpoint, dict):
        raise ValueError("Unsupported checkpoint format.")

    # Support checkpoints saved using DataParallel.
    cleaned_checkpoint = {
        key.removeprefix("module."): value
        for key, value in checkpoint.items()
    }

    model.load_state_dict(cleaned_checkpoint, strict=True)
    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")
    print(f"Execution device: {DEVICE}")

    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")

    return model


# =====================================================
# 3. SELECT CHEST X-RAY IMAGE
# =====================================================

def select_image():
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    image_path = filedialog.askopenfilename(
        title="Select Chest X-ray Image",
        filetypes=[
            ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")
        ]
    )

    root.destroy()

    if not image_path:
        raise SystemExit("No image selected.")

    return image_path


# =====================================================
# 4. IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image):
    """
    Uses the same 224x224 resize and ImageNet normalization
    as the supplied original program.
    """
    tensor = TRANSFORM(image).unsqueeze(0)
    return tensor.to(DEVICE)


# =====================================================
# 5. IMPROVED GRAD-CAM
# =====================================================

class GradCAM:
    def __init__(self, model, target_layer, method="gradcam"):
        self.model = model
        self.method = method.lower()
        self.activations = None

        if self.method not in ("gradcam", "gradcam++"):
            raise ValueError("CAM_METHOD must be 'gradcam' or 'gradcam++'.")

        self.forward_handle = target_layer.register_forward_hook(
            self._save_activation
        )

    def _save_activation(self, module, inputs, output):
        self.activations = output

    @staticmethod
    def _normalize_cam(cam):
        cam = np.maximum(cam, 0)
        cam_min = float(cam.min())
        cam_max = float(cam.max())

        if not np.isfinite(cam_max) or cam_max - cam_min < 1e-8:
            return np.zeros_like(cam, dtype=np.float32)

        cam = (cam - cam_min) / (cam_max - cam_min)
        return np.clip(cam, 0.0, 1.0).astype(np.float32)

    def _gradcam(self, activations, gradients):
        # Average gradients over the spatial dimensions.
        weights = gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted sum of feature maps.
        cam = (weights * activations).sum(dim=1)
        return cam[0]

    def _gradcam_plus_plus(self, activations, gradients):
        # Grad-CAM++ weighting.
        grads_squared = gradients.pow(2)
        grads_cubed = gradients.pow(3)

        activation_sum = activations.sum(dim=(2, 3), keepdim=True)

        denominator = (
            2.0 * grads_squared
            + activation_sum * grads_cubed
        )

        denominator = torch.where(
            denominator.abs() > 1e-8,
            denominator,
            torch.full_like(denominator, 1e-8)
        )

        alpha = grads_squared / denominator
        positive_gradients = torch.relu(gradients)

        weights = (alpha * positive_gradients).sum(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * activations).sum(dim=1)
        return cam[0]

    def generate(self, input_tensor, target_class=None):
        self.model.zero_grad(set_to_none=True)
        self.activations = None

        # Gradients must remain enabled for Grad-CAM.
        with torch.enable_grad():
            logits = self.model(input_tensor)

            probabilities = torch.softmax(logits, dim=1)

            predicted_class = int(
                torch.argmax(probabilities, dim=1).item()
            )

            # By default, explain the model's predicted class.
            class_to_explain = (
                predicted_class if target_class is None else int(target_class)
            )

            if not 0 <= class_to_explain < len(CLASS_NAMES):
                raise ValueError("Invalid target class index.")

            score = logits[0, class_to_explain]

            if self.activations is None:
                raise RuntimeError(
                    "Could not capture target-layer activations."
                )

            # Calculate gradients only for the selected class score.
            gradients = torch.autograd.grad(
                outputs=score,
                inputs=self.activations,
                retain_graph=False,
                create_graph=False
            )[0]

            activations = self.activations.detach()
            gradients = gradients.detach()

            if self.method == "gradcam++":
                cam_tensor = self._gradcam_plus_plus(
                    activations, gradients
                )
            else:
                cam_tensor = self._gradcam(
                    activations, gradients
                )

            cam = cam_tensor.cpu().numpy()

        probabilities_np = probabilities[0].detach().cpu().numpy()

        cam = self._normalize_cam(cam)

        return (
            predicted_class,
            class_to_explain,
            probabilities_np,
            cam
        )

    def remove_hooks(self):
        if self.forward_handle is not None:
            self.forward_handle.remove()
            self.forward_handle = None


# =====================================================
# 6. GENERATE AND REFINE HEATMAP
# =====================================================

def generate_heatmap(cam, width, height):
    # Resize CAM to the original image dimensions.
    heatmap = cv2.resize(
        cam,
        (width, height),
        interpolation=cv2.INTER_CUBIC
    )

    heatmap = np.clip(heatmap, 0.0, 1.0)

    if SMOOTH_HEATMAP:
        kernel = max(1, int(HEATMAP_BLUR_KERNEL))
        if kernel % 2 == 0:
            kernel += 1

        if kernel > 1:
            heatmap = cv2.GaussianBlur(
                heatmap,
                (kernel, kernel),
                sigmaX=0
            )

        heatmap = np.clip(heatmap, 0.0, 1.0)

    heatmap_uint8 = np.uint8(heatmap * 255)

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        COLOR_MAP
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    return heatmap, colored_heatmap


# =====================================================
# 7. CREATE OVERLAY
# =====================================================

def create_overlay(original, colored_heatmap):
    original_float = original.astype(np.float32)
    heatmap_float = colored_heatmap.astype(np.float32)

    overlay = (
        (1.0 - OVERLAY_ALPHA) * original_float
        + OVERLAY_ALPHA * heatmap_float
    )

    return np.clip(overlay, 0, 255).astype(np.uint8)


# =====================================================
# 8. DISPLAY RESULTS
# =====================================================

def display_results(
    original,
    colored_heatmap,
    overlay,
    predicted_class,
    probabilities,
    explained_class
):
    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 6),
        dpi=140
    )

    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Original Chest X-ray", fontsize=13)
    axes[0].axis("off")

    axes[1].imshow(colored_heatmap)
    axes[1].set_title(
        f"{CAM_METHOD.upper()} Heatmap",
        fontsize=13
    )
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Explanation Overlay", fontsize=13)
    axes[2].axis("off")

    probability_text = "\n".join(
        f"{name}: {probabilities[i] * 100:.2f}%"
        for i, name in enumerate(CLASS_NAMES)
    )

    fig.suptitle(
        f"Prediction: {CLASS_NAMES[predicted_class]}  |  "
        f"Explained class: {CLASS_NAMES[explained_class]}\n"
        f"{probability_text}",
        fontsize=12,
        fontweight="bold"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.show()
    plt.close(fig)


# =====================================================
# 9. PRINT RESULTS
# =====================================================

def print_results(
    image_path,
    original,
    predicted_class,
    probabilities,
    explained_class
):
    height, width = original.shape[:2]

    print("\n" + "=" * 60)
    print("             PULMOAI - GRAD-CAM RESULTS")
    print("=" * 60)

    print(f"{'Image':<25}: {os.path.basename(image_path)}")
    print(f"{'Predicted class':<25}: {CLASS_NAMES[predicted_class]}")
    print(f"{'Explained class':<25}: {CLASS_NAMES[explained_class]}")
    print(f"{'Original image size':<25}: {width} x {height}")
    print(f"{'Model input size':<25}: {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"{'CAM method':<25}: {CAM_METHOD}")
    print(f"{'Execution device':<25}: {DEVICE}")

    print("\nClass probabilities:")
    for name, probability in zip(CLASS_NAMES, probabilities):
        print(f"  {name:<18}: {probability * 100:6.2f}%")

    print("\nNote: Grad-CAM highlights image regions that influenced")
    print("the selected class score. It does not measure disease")
    print("severity, lung damage, or diagnostic certainty.")

    print("\nNo images were saved.")
    print("=" * 60)


# =====================================================
# 10. MAIN EXECUTION
# =====================================================

def main():
    gradcam = None

    try:
        model = load_model()
        image_path = select_image()

        try:
            original_image = Image.open(image_path).convert("RGB")
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError(
                "The selected file is not a valid readable image."
            ) from error

        original_array = np.array(original_image)
        height, width = original_array.shape[:2]

        print(f"\nOriginal image size: {width} x {height}")

        input_tensor = preprocess_image(original_image)

        # EfficientNet-B0 final convolutional feature block.
        target_layer = model.features[-1]

        gradcam = GradCAM(
            model=model,
            target_layer=target_layer,
            method=CAM_METHOD
        )

        predicted_class, explained_class, probabilities, cam = (
            gradcam.generate(input_tensor)
        )

        heatmap, colored_heatmap = generate_heatmap(
            cam,
            width,
            height
        )

        overlay = create_overlay(
            original_array,
            colored_heatmap
        )

        display_results(
            original_array,
            colored_heatmap,
            overlay,
            predicted_class,
            probabilities,
            explained_class
        )

        print_results(
            image_path,
            original_array,
            predicted_class,
            probabilities,
            explained_class
        )

        print("\nGrad-CAM completed successfully.")

    except KeyboardInterrupt:
        print("\nProgram interrupted by user.")

    finally:
        if gradcam is not None:
            gradcam.remove_hooks()


if __name__ == "__main__":
    main()
