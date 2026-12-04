"""
PulmoAI Hugging Face chest X-ray domain validator.



The Hugging Face model's OOD gate is used only as an input-domain screen.
Its six-class disease prediction is NOT used as PulmoAI's result.
"""

import os
import importlib.util
import sys
import tempfile
from pathlib import Path

# Set the Keras backend before importing the repository inference module.
os.environ["KERAS_BACKEND"] = "torch"

from huggingface_hub import hf_hub_download

REPO_ID = "FarhanKO/lung-disease-prediction"


def load_hf_validator():
    """Download and initialize the repository's official inference pipeline."""
    inference_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="inference.py",
    )

    spec = importlib.util.spec_from_file_location(
        "pulmoai_hf_inference",
        inference_path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the Hugging Face inference script.")

    inference_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = inference_module
    spec.loader.exec_module(inference_module)

    return inference_module.ChestXrayClassifier(REPO_ID)


def validate_uploaded_image(validator, image_bytes: bytes, filename: str):
    """
    Run the Hugging Face pipeline on an uploaded image.

    'rejected' means the model's OOD gate rejected the image.
    'accepted' and 'review' both mean the image passed the OOD gate.
    'review' additionally means the auxiliary six-class classifier had
    less than 0.75 top-class confidence.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        suffix = ".png"

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as temporary_file:
            temporary_file.write(image_bytes)
            temporary_path = temporary_file.name

        result = validator.predict(temporary_path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)

    if not isinstance(result, dict):
        raise RuntimeError(
            "Unexpected response from Hugging Face. "
            "Expected a dictionary containing a status."
        )

    status = result.get("status")
    if status == "rejected":
        return False, result
    if status in {"accepted", "review"}:
        return True, result

    raise RuntimeError(f"Unknown Hugging Face validation status: {status!r}")
