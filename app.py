
import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0
import torch.nn.functional as F


# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="Chest X-ray AI Analysis",
    page_icon="🩻",
    layout="wide"
)

st.title("🩻 Chest X-ray AI Analysis")
st.write(
    "EfficientNet-B0 classification with Grad-CAM explainability"
)


# ================= DISCLAIMER =================

st.warning(
    "Research and educational use only. This application is not a "
    "medical diagnostic tool. Predictions and heatmaps must not be "
    "used to make treatment decisions. Consult a qualified doctor."
)


# ================= CONFIGURATION =================

MODEL_FILE = "models/efficientnet_b0_best.pth"
IMAGE_SIZE = 224

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ================= DISEASE INFORMATION =================

disease_info = {

    "Normal": {
        "description": (
            "The model classified this image as Normal. "
            "This does not guarantee that the lungs are healthy "
            "or exclude every possible abnormality."
        ),
        "symptoms": [
            "No symptoms may be present.",
            "Symptoms can still occur even when an X-ray appears normal."
        ],
        "precautions": [
            "Avoid smoking and second-hand smoke.",
            "Maintain a healthy lifestyle.",
            "Seek medical advice if symptoms continue."
        ],
        "medical_info": (
            "A clinician should interpret the X-ray together with "
            "symptoms, examination, and other relevant tests."
        )
    },

    "Pneumonia": {
        "description": (
            "Pneumonia is an infection that inflames the air sacs "
            "in one or both lungs. The air sacs may fill with fluid."
        ),
        "symptoms": [
            "Cough",
            "Fever or chills",
            "Shortness of breath",
            "Chest pain while breathing or coughing",
            "Fatigue"
        ],
        "precautions": [
            "Avoid smoking and indoor air pollution.",
            "Maintain hand hygiene.",
            "Follow appropriate vaccination advice.",
            "Seek medical assessment for symptoms."
        ],
        "medical_info": (
            "Treatment depends on the cause and severity. "
            "A doctor determines whether antibiotics or other "
            "treatment is appropriate."
        )
    },

    "Tuberculosis": {
        "description": (
            "Tuberculosis (TB) is a bacterial infection that commonly "
            "affects the lungs and can spread through the air."
        ),
        "symptoms": [
            "Persistent cough",
            "Chest pain",
            "Coughing up blood or sputum",
            "Fever",
            "Night sweats",
            "Unexplained weight loss"
        ],
        "precautions": [
            "Seek medical testing if TB is suspected.",
            "Follow healthcare advice about ventilation and masks.",
            "Cover coughs and sneezes.",
            "Complete prescribed TB treatment.",
            "Follow public health advice about close contacts."
        ],
        "medical_info": (
            "TB is curable with appropriate medical treatment. "
            "A healthcare professional must confirm diagnosis "
            "and prescribe the correct treatment."
        )
    }
}


# ================= LOAD MODEL =================

@st.cache_resource
def load_model():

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

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    return model, class_names


# ================= PREPROCESSING =================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def create_preprocessed_display(tensor):

    # Reverse ImageNet normalization for display
    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    image = tensor.cpu() * std + mean
    image = image.clamp(0, 1)

    image = image.permute(1, 2, 0).numpy()

    return image


# ================= GRAD-CAM =================

def generate_gradcam(model, input_tensor, target_class):

    activations = []
    gradients = []

    target_layer = model.features[-1]

    def forward_hook(module, inputs, output):

        activations.append(output)

        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    handle = target_layer.register_forward_hook(
        forward_hook
    )

    model.zero_grad()

    outputs = model(input_tensor)

    score = outputs[0, target_class]

    score.backward()

    handle.remove()

    feature_map = activations[0]
    gradient = gradients[0]

    weights = gradient.mean(
        dim=(2, 3),
        keepdim=True
    )

    cam = (weights * feature_map).sum(dim=1)

    cam = torch.relu(cam)

    cam = F.interpolate(
        cam.unsqueeze(1),
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False
    )

    cam = cam[0, 0].detach().cpu().numpy()

    cam = cam - cam.min()

    if cam.max() > 0:
        cam = cam / cam.max()

    return cam, outputs.detach()


# ================= IMAGE UPLOAD =================

uploaded_file = st.file_uploader(
    "Upload a chest X-ray image",
    type=["png", "jpg", "jpeg"]
)


# ================= ANALYSIS =================

if uploaded_file is not None:

    original_image = Image.open(
        uploaded_file
    ).convert("RGB")

    input_tensor = transform(
        original_image
    ).unsqueeze(0).to(device)

    st.subheader("1. Input Image")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            original_image,
            caption="Original X-ray",
            use_container_width=True
        )

    with col2:
        preprocessed_image = create_preprocessed_display(
            input_tensor[0]
        )

        st.image(
            preprocessed_image,
            caption="Preprocessed X-ray (224 × 224)",
            use_container_width=True
        )

    # Load model
    try:

        model, class_names = load_model()

        st.success("EfficientNet-B0 loaded successfully!")

        # Grad-CAM prediction
        with st.spinner("Analyzing image..."):

            cam, outputs = generate_gradcam(
                model,
                input_tensor,
                target_class=0
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0]

            predicted_class = torch.argmax(
                probabilities
            ).item()

            predicted_name = class_names[
                predicted_class
            ]

            confidence = probabilities[
                predicted_class
            ].item() * 100

            # Regenerate Grad-CAM for actual predicted class
            cam, outputs = generate_gradcam(
                model,
                input_tensor,
                predicted_class
            )

        # Prediction result
        st.subheader("2. Model Prediction")

        st.metric(
            label="Predicted Class",
            value=predicted_name
        )

        st.metric(
            label="Model Confidence",
            value=f"{confidence:.2f}%"
        )

        st.write("### Class probabilities")

        for index, name in enumerate(class_names):

            st.write(
                f"{name}: "
                f"{probabilities[index].item() * 100:.2f}%"
            )

        # Grad-CAM
        st.subheader("3. Explainable AI - Grad-CAM")

        heatmap = plt.get_cmap("jet")(cam)[..., :3]

        original_array = np.array(
            original_image.resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )
        )

        overlay = (
            0.6 * original_array / 255.0
            + 0.4 * heatmap
        )

        overlay = np.clip(
            overlay,
            0,
            1
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(
                original_array,
                caption="Original Image",
                use_container_width=True
            )

        with col2:
            st.image(
                cam,
                caption="Grad-CAM Heatmap",
                clamp=True,
                use_container_width=True
            )

        with col3:
            st.image(
                overlay,
                caption="Grad-CAM Overlay",
                use_container_width=True
            )

        st.info(
            "Grad-CAM highlights regions that influenced the "
            "model prediction. It does not measure disease "
            "severity or percentage of lung damage."
        )

        # Disease information
        st.subheader("4. Disease Information")

        info = disease_info.get(
            predicted_name,
            disease_info["Normal"]
        )

        st.write("### Explanation")
        st.write(info["description"])

        st.write("### Possible Symptoms")

        for symptom in info["symptoms"]:
            st.write("- " + symptom)

        st.write("### Precautions")

        for precaution in info["precautions"]:
            st.write("- " + precaution)

        st.write("### Medical Information")
        st.write(info["medical_info"])

        # Severity limitation
        st.subheader("5. Severity Information")

        st.info(
            "Severity assessment is not available in this model. "
            "The heatmap and confidence score do not indicate "
            "mild, moderate, severe disease, or percentage of "
            "lung damage."
        )

        st.subheader("6. Medical Disclaimer")

        st.warning(
            "This application is a student research project. "
            "It cannot confirm or exclude pneumonia, tuberculosis, "
            "or other lung diseases. Please consult a qualified "
            "healthcare professional for diagnosis and treatment."
        )

    except Exception as error:

        st.error(
            "An error occurred while analyzing the image:"
        )

        st.exception(error)
