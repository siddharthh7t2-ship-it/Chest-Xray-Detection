"""Chest X-ray quality screening and lung abnormality localisation.

Single-file Streamlit app styled after the supplied navy clinical mockups.

    streamlit run app.py

Expected alongside app.py:
    models/efficientnet_b0_best.pth   (required - your trained checkpoint)
    chest_xray_validator.py           (optional - enables the domain gate)
"""

from __future__ import annotations

import hashlib
import html
import io
import sqlite3
from contextlib import closing
from datetime import datetime
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from torchvision.models import efficientnet_b0

try:
    from chest_xray_validator import load_hf_validator, validate_uploaded_image

    VALIDATOR_IMPORTED = True
except Exception:
    VALIDATOR_IMPORTED = False
    load_hf_validator = None
    validate_uploaded_image = None

st.set_page_config(
    page_title="AI Chest X-ray Abnormality Detection",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- CONFIGURATION -------------------------

APP_DIR = Path(__file__).resolve().parent
MODEL_FILE = APP_DIR / "models" / "efficientnet_b0_best.pth"
IMAGE_SIZE = 224
EXPECTED_CLASSES = ["Normal", "Pneumonia", "Tuberculosis"]
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000
TARGET_LAYER_NAME = "features.8"

BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")

CLASS_COLORS = {
    "Normal": "#26C289",
    "Pneumonia": "#EE9800",
    "Tuberculosis": "#FB7185",
}

DISEASE_INFO = {
    "Normal": {
        "title": "No abnormality identified by this model",
        "overview": "The model classified this image as Normal. This does not guarantee that the lungs are healthy or rule out disease.",
        "symptoms": ["No symptoms are inferred from an X-ray classification."],
        "causes": ["Not applicable to a Normal model category."],
        "lung_effect": "The model did not identify a pattern strongly associated with its Pneumonia or Tuberculosis training classes.",
        "precautions": [
            "Seek medical advice if you have persistent cough, fever, chest pain or breathlessness.",
            "Continue routine healthcare and avoid smoking.",
        ],
        "urgent": "Seek urgent medical care for severe difficulty breathing, blue lips, confusion or severe chest pain.",
    },
    "Pneumonia": {
        "title": "Pneumonia – educational information",
        "overview": "Pneumonia is an infection that inflames air sacs in one or both lungs. The air sacs may fill with fluid or pus.",
        "symptoms": [
            "Cough, sometimes with phlegm",
            "Fever or chills",
            "Shortness of breath",
            "Chest pain when breathing or coughing",
            "Tiredness",
        ],
        "causes": ["Bacteria", "Viruses", "Less commonly, fungi"],
        "lung_effect": "Inflammation and fluid in the air sacs can make oxygen exchange more difficult.",
        "precautions": [
            "Consult a qualified healthcare professional for assessment.",
            "Follow prescribed treatment and advice; do not self-medicate with antibiotics.",
            "Rest, drink fluids if appropriate, and avoid smoking.",
        ],
        "urgent": "Seek urgent medical care for severe or worsening breathlessness, blue lips, confusion or severe chest pain.",
    },
    "Tuberculosis": {
        "title": "Tuberculosis (TB) – educational information",
        "overview": "Tuberculosis is an infectious disease caused by bacteria, most often affecting the lungs. A chest X-ray alone cannot confirm TB.",
        "symptoms": [
            "Cough lasting several weeks",
            "Coughing blood or sputum",
            "Fever or night sweats",
            "Unexplained weight loss",
            "Reduced appetite or fatigue",
        ],
        "causes": [
            "Infection with Mycobacterium tuberculosis, usually spread through the air when a person with active pulmonary TB coughs or sneezes."
        ],
        "lung_effect": "TB can cause inflammation and other changes in lung tissue. Confirmation requires clinical assessment and appropriate tests.",
        "precautions": [
            "Contact a healthcare professional or TB clinic for evaluation if symptoms are present.",
            "Complete any prescribed treatment exactly as directed.",
            "Follow public-health advice about ventilation, cough hygiene and reducing transmission.",
        ],
        "urgent": "Seek urgent medical care for significant coughing of blood, severe breathlessness or severe chest pain.",
    },
}

_CLASS_LOOKUP = {
    "normal": "Normal",
    "no finding": "Normal",
    "healthy": "Normal",
    "pneumonia": "Pneumonia",
    "tuberculosis": "Tuberculosis",
    "tb": "Tuberculosis",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

try:
    JET = matplotlib.colormaps["jet"]
except Exception:
    JET = plt.get_cmap("jet")

NAV_ITEMS = [
    ("Project Overview", "dashboard"),
    ("X-ray Analysis", "radiology"),
    ("Analysis History", "history"),
    ("Reports", "description"),
    ("About Project", "info"),
]

DISCLAIMER = (
    "Educational research prototype only. Not a clinically validated diagnostic system. "
    "Do not use its output for treatment decisions."
)

TECH_INFO = {
    "Python": {
        "package": None,
        "icon": "terminal",
        "role": "Application language",
        "summary": "Runs the entire pipeline: image decoding, preprocessing, model inference, "
        "Grad-CAM and report generation.",
        "used": "app.py — every stage",
    },
    "PyTorch": {
        "package": "torch",
        "icon": "memory",
        "role": "Deep-learning runtime",
        "summary": "Loads the EfficientNet-B0 checkpoint, computes the class probabilities and "
        "back-propagates the predicted class score that Grad-CAM needs.",
        "used": "load_checkpoint(), predict_with_gradcam()",
    },
    "Torchvision": {
        "package": "torchvision",
        "icon": "hub",
        "role": "Model architecture",
        "summary": "Provides the EfficientNet-B0 definition; its classifier is replaced with a "
        "three-class Linear layer to match your checkpoint.",
        "used": "efficientnet_b0(weights=None)",
    },
    "Streamlit": {
        "package": "streamlit",
        "icon": "web",
        "role": "Web interface",
        "summary": "Renders every page and handles uploads, widgets, session state and report "
        "downloads.",
        "used": "app.py — UI layer",
    },
    "NumPy": {
        "package": "numpy",
        "icon": "grid_on",
        "role": "Array processing",
        "summary": "Converts the resized image to arrays, applies ImageNet scaling and composites "
        "the Grad-CAM heatmap over the radiograph.",
        "used": "preprocess_image(), make_gradcam_images()",
    },
    "Pandas": {
        "package": "pandas",
        "icon": "table_chart",
        "role": "Tabular data",
        "summary": "Builds the preprocessing comparison table and the CSV export of the scan "
        "history.",
        "used": "history_export_rows(), preprocessing table",
    },
    "Pillow": {
        "package": "Pillow",
        "icon": "image",
        "role": "Image handling",
        "summary": "Opens and validates uploads, applies EXIF orientation, converts to RGB and "
        "resizes to 224×224.",
        "used": "preprocess_image(), upload validation",
    },
    "Matplotlib": {
        "package": "matplotlib",
        "icon": "gradient",
        "role": "Visual explanation",
        "summary": "Maps the Grad-CAM activation map to the jet colormap used by the heatmap and "
        "overlay.",
        "used": "make_gradcam_images()",
    },
}

# ------------------------- DESIGN SYSTEM -------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:wght,FILL@100..700,0..1&display=block');

    :root {
        --cx-bg: #060E1F;
        --cx-sidebar: #060B16;
        --cx-slate: #0B162C;
        --cx-card: #0D1B36;
        --cx-callout: #0E1D38;
        --cx-elevated: #0F1E3A;
        --cx-line: #1E3254;
        --cx-sky: #38BDF8;
        --cx-sky-deep: #0284C7;
        --cx-coral: #F43F5E;
        --cx-coral-light: #FB7185;
        --cx-success: #26C289;
        --cx-warning: #EE9800;
        --cx-error: #FF5449;
        --cx-text: #F8FAFC;
        --cx-muted: #94A3B8;
    }

    html, body, .stApp, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp { background: var(--cx-bg); color: var(--cx-text); }
    [data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; height: 0; }

    .block-container {
        max-width: 1280px;
        padding: 32px 32px 56px;
    }

    h1, h2, h3, h4, h5 {
        font-family: 'Inter', sans-serif;
        color: var(--cx-text);
        letter-spacing: -0.2px;
    }
    p, li, label, span { color: inherit; }
    a { color: var(--cx-sky); }
    hr { border-color: var(--cx-line); }

    .ms {
        font-family: 'Material Symbols Outlined';
        font-size: 18px;
        line-height: 1;
        font-variation-settings: 'FILL' 0, 'wght' 400;
        vertical-align: middle;
    }

    /* ---------- sidebar ---------- */
    [data-testid="stSidebar"] {
        background: var(--cx-sidebar);
        border-right: 1px solid var(--cx-line);
        min-width: 258px;
        max-width: 258px;
    }
    [data-testid="stSidebar"] > div { background: var(--cx-sidebar); }
    [data-testid="stSidebar"] .block-container { padding: 16px 16px 24px; }

    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        justify-content: flex-start;
        text-align: left;
        background: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        color: var(--cx-muted);
        font-size: 13px;
        font-weight: 600;
        letter-spacing: .1px;
        padding: 9px 12px;
        min-height: 40px;
        box-shadow: none;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: var(--cx-slate);
        color: var(--cx-text);
        border-color: transparent;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: var(--cx-elevated);
        color: var(--cx-text);
        border-color: transparent;
        box-shadow: inset 3px 0 0 0 var(--cx-sky);
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
        background: var(--cx-elevated);
        color: var(--cx-text);
    }

    .cx-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 6px 2px 18px;
    }
    .cx-brand-mark {
        width: 36px;
        height: 36px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: var(--cx-sky);
        background: rgba(0, 102, 138, 0.2);
        border: 1px solid rgba(56, 189, 248, 0.3);
        flex-shrink: 0;
    }
    .cx-brand-title {
        font-size: 14px;
        font-weight: 700;
        color: var(--cx-text);
        text-transform: uppercase;
        letter-spacing: .2px;
        line-height: 1.2;
    }
    .cx-brand-sub {
        font-size: 11px;
        font-weight: 600;
        color: var(--cx-muted);
        text-transform: uppercase;
        letter-spacing: .8px;
        line-height: 1.4;
    }
    .cx-nav-label {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: .8px;
        text-transform: uppercase;
        color: var(--cx-muted);
        padding: 0 12px 6px;
        margin: 0;
    }
    .cx-callout {
        background: var(--cx-callout);
        border: 1px solid var(--cx-line);
        border-radius: 12px;
        padding: 16px;
        margin-top: 24px;
    }
    .cx-callout-head { display: flex; align-items: center; gap: 10px; }
    .cx-callout-icon {
        width: 28px; height: 28px; border-radius: 8px;
        display: flex; align-items: center; justify-content: center;
        background: #00354A; color: var(--cx-sky);
        box-shadow: 0 0 0 1px rgba(56, 189, 248, .4);
    }
    .cx-callout-title { font-size: 14px; font-weight: 600; color: var(--cx-text); }
    .cx-callout-copy { font-size: 13px; line-height: 20px; color: var(--cx-muted); margin: 10px 0 12px; }
    .cx-tags { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
    .cx-tag {
        font-size: 11px; font-weight: 600; color: var(--cx-muted);
        background: var(--cx-slate); border: 1px solid var(--cx-line);
        border-radius: 999px; padding: 3px 8px;
    }
    .cx-tag.mono { font-family: 'JetBrains Mono', monospace; color: #C4E7FF; }
    .cx-tech-detail {
        background: var(--cx-slate);
        border: 1px solid var(--cx-line);
        border-radius: 8px;
        padding: 16px;
        margin-top: 12px;
    }
    .cx-tech-head { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }
    .cx-tech-icon {
        width: 32px; height: 32px; border-radius: 8px;
        display: flex; align-items: center; justify-content: center;
        background: #00354A; color: var(--cx-sky); flex-shrink: 0;
    }
    .cx-tech-name { font-size: 15px; font-weight: 600; color: var(--cx-text); }
    .cx-tech-role { font-size: 11px; font-weight: 600; letter-spacing: .8px; text-transform: uppercase; color: var(--cx-muted); }
    .cx-tech-detail p { font-size: 13px; line-height: 20px; color: var(--cx-muted); margin: 0 0 10px; }
    .cx-tech-used {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px; color: #C4E7FF;
        border-top: 1px solid var(--cx-line);
        padding-top: 10px;
    }
    [data-testid="stPills"] { row-gap: 8px; }
    [data-testid="stPills"] button {
        border-radius: 999px !important;
        background: var(--cx-slate) !important;
        border: 1px solid var(--cx-line) !important;
        color: var(--cx-muted) !important;
        font-size: 11px !important;
        font-weight: 600 !important;
        padding: 3px 12px !important;
        min-height: 30px;
    }
    [data-testid="stPills"] button:hover {
        border-color: var(--cx-sky) !important;
        color: var(--cx-text) !important;
    }
    [data-testid="stPills"] button[aria-checked="true"] {
        background: #00354A !important;
        color: #C4E7FF !important;
        border-color: var(--cx-sky) !important;
    }
    .cx-callout-foot {
        border-top: 1px solid var(--cx-line);
        padding-top: 10px;
        display: flex; align-items: center; gap: 8px;
        font-size: 13px; color: var(--cx-muted);
    }

    /* ---------- cards & headings ---------- */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--cx-card);
        border: 1px solid var(--cx-line);
        border-radius: 12px;
    }
    [data-testid="stVerticalBlockBorderWrapper"] > div { padding: 20px; }

    .cx-kicker {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: .8px;
        text-transform: uppercase;
        color: var(--cx-sky);
        margin: 0 0 6px;
    }
    .cx-title { font-size: 28px; font-weight: 700; letter-spacing: -.4px; color: var(--cx-text); margin: 0 0 6px; }
    .cx-title-sm { font-size: 20px; font-weight: 600; letter-spacing: -.2px; color: var(--cx-text); margin: 0; }
    .cx-sub { font-size: 14px; line-height: 22px; color: var(--cx-muted); margin: 0; }
    .cx-section { font-size: 20px; font-weight: 600; color: var(--cx-text); margin: 8px 0 14px; }

    .cx-hero {
        position: relative;
        overflow: hidden;
        background: var(--cx-card);
        border: 1px solid var(--cx-line);
        border-radius: 12px;
        padding: 32px;
        margin-bottom: 8px;
    }
    .cx-hero-mark {
        position: absolute;
        top: -16px; right: 24px;
        color: var(--cx-sky);
        opacity: .10;
        pointer-events: none;
    }
    .cx-hero-kicker {
        font-size: 11px; font-weight: 600; letter-spacing: .8px;
        text-transform: uppercase; color: var(--cx-sky); margin: 0 0 8px;
    }
    .cx-hero-title { font-size: 32px; font-weight: 700; letter-spacing: -.5px; line-height: 40px; margin: 0 0 8px; }
    .cx-hero-copy { font-size: 14px; line-height: 22px; color: var(--cx-muted); margin: 0; max-width: 760px; }

    .cx-kpi {
        background: var(--cx-card);
        border: 1px solid var(--cx-line);
        border-radius: 12px;
        padding: 24px;
        min-height: 118px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        gap: 12px;
    }
    .cx-kpi-top {
        display: flex; align-items: center; justify-content: space-between;
        gap: 8px; font-size: 13px; color: var(--cx-muted);
    }
    .cx-kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 30px; font-weight: 700; letter-spacing: -.5px;
        color: var(--cx-text); font-variant-numeric: tabular-nums;
    }

    .cx-badge {
        display: inline-flex; align-items: center; gap: 6px;
        padding: 4px 10px; border-radius: 999px;
        font-size: 11px; font-weight: 600; letter-spacing: .3px;
        white-space: nowrap;
    }
    .cx-badge .dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }
    .cx-success { background: #003824; color: #6FFBBE; }
    .cx-success .dot { background: var(--cx-success); }
    .cx-error { background: #690005; color: #FFDAD6; }
    .cx-error .dot { background: var(--cx-error); }
    .cx-warning { background: #472A00; color: #FFDDB8; }
    .cx-warning .dot { background: var(--cx-warning); }
    .cx-neutral { background: var(--cx-slate); color: var(--cx-muted); }
    .cx-neutral .dot { background: var(--cx-muted); }

    .cx-mono { font-family: 'JetBrains Mono', monospace; font-size: 12px; font-variant-numeric: tabular-nums; }
    .cx-muted-text { color: var(--cx-muted); }
    .cx-strong { color: var(--cx-text); font-weight: 600; }

    .cx-stepbar {
        display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
        padding: 20px 24px;
        background: var(--cx-card);
        border: 1px solid var(--cx-line);
        border-bottom: none;
        border-radius: 12px 12px 0 0;
        font-size: 14px; font-weight: 600;
    }
    .cx-stepbar .arrow { color: var(--cx-sky); font-size: 16px; }
    .cx-emptystate {
        display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
        gap: 16px;
        background: var(--cx-slate);
        border: 1px solid var(--cx-line);
        border-top: none;
        border-radius: 0 0 12px 12px;
        padding: 16px 24px;
        font-size: 14px; color: var(--cx-muted);
    }

    .cx-prob { display: flex; flex-direction: column; gap: 6px; margin-bottom: 14px; }
    .cx-prob-head { display: flex; align-items: center; justify-content: space-between; }
    .cx-track { height: 10px; background: var(--cx-slate); border-radius: 999px; overflow: hidden; }
    .cx-fill { height: 100%; border-radius: 999px; }

    .cx-legend-bar {
        height: 8px; border-radius: 999px;
        background: linear-gradient(90deg, #38BDF8, #EE9800, #F43F5E);
        flex: 1; margin: 0 16px;
    }
    .cx-telemetry {
        display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
        gap: 8px; margin-top: 12px;
    }
    .cx-chip {
        font-family: 'JetBrains Mono', monospace; font-size: 12px;
        padding: 4px 10px; border-radius: 8px;
        background: rgba(6, 11, 22, .9);
        border: 1px solid var(--cx-line);
        color: var(--cx-text);
    }

    .cx-table { width: 100%; border-collapse: collapse; background: var(--cx-card); border: 1px solid var(--cx-line); border-radius: 12px; overflow: hidden; }
    .cx-table th {
        background: var(--cx-slate); color: var(--cx-muted);
        font-size: 11px; font-weight: 600; letter-spacing: .8px; text-transform: uppercase;
        text-align: left; padding: 14px 18px; border-bottom: 1px solid var(--cx-line);
    }
    .cx-table td { padding: 15px 18px; border-bottom: 1px solid var(--cx-line); font-size: 13px; color: var(--cx-text); }
    .cx-table tr:last-child td { border-bottom: none; }
    .cx-table tbody tr:hover td { background: var(--cx-elevated); }
    .cx-table .right { text-align: right; }
    .cx-empty-row { color: var(--cx-muted); text-align: center; padding: 32px 18px; }

    .cx-footer {
        display: flex; align-items: flex-start; gap: 10px;
        border-top: 1px solid var(--cx-line);
        margin-top: 32px; padding-top: 16px;
        color: var(--cx-muted); font-size: 13px; line-height: 20px;
    }
    .cx-footer .ms { font-size: 16px; margin-top: 1px; }

    .cx-note {
        background: var(--cx-slate);
        border: 1px solid var(--cx-line);
        border-radius: 8px;
        padding: 12px 14px;
        color: var(--cx-muted);
        font-size: 13px;
        line-height: 20px;
    }

    /* ---------- widgets ---------- */
    .stButton > button, .stDownloadButton > button {
        border-radius: 8px;
        font-size: 13px;
        font-weight: 600;
        border: 1px solid var(--cx-line);
        background: var(--cx-slate);
        color: var(--cx-text);
        min-height: 40px;
        transition: background .12s ease, border-color .12s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: var(--cx-sky);
        color: var(--cx-text);
        background: var(--cx-elevated);
    }
    .stButton > button[kind="primary"], .stDownloadButton > button {
        background: #00668A;
        border-color: #00668A;
        color: #FFFFFF;
    }
    .stButton > button[kind="primary"]:hover, .stDownloadButton > button:hover {
        background: var(--cx-sky-deep);
        border-color: var(--cx-sky-deep);
        color: #FFFFFF;
    }

    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: var(--cx-elevated);
        border-color: transparent;
        color: var(--cx-text);
    }

    div[data-testid="stFileUploader"] { background: transparent; }
    [data-testid="stFileUploaderDropzone"] {
        background: var(--cx-slate);
        border: 2px dashed var(--cx-line);
        border-radius: 8px;
        padding: 22px;
    }
    [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--cx-sky); }
    [data-testid="stFileUploaderDropzone"] button {
        background: var(--cx-elevated);
        border: 1px solid var(--cx-line);
        color: var(--cx-text);
    }
    [data-testid="stFileUploaderFile"] { background: var(--cx-slate); border-radius: 8px; }

    [data-baseweb="input"] > div {
        background: var(--cx-slate) !important;
        border-color: var(--cx-line) !important;
        border-radius: 8px !important;
        color: var(--cx-text) !important;
    }
    [data-baseweb="select"] > div {
        background: var(--cx-slate) !important;
        border-color: var(--cx-line) !important;
        border-radius: 8px !important;
        color: var(--cx-text) !important;
    }
    [data-baseweb="popover"] * { color: var(--cx-text); }

    [data-testid="stExpander"] {
        background: var(--cx-slate);
        border: 1px solid var(--cx-line);
        border-radius: 8px;
    }
    [data-testid="stExpander"] details summary { color: var(--cx-text); }

    [data-testid="stSlider"] [role="slider"] {
        background-color: var(--cx-sky) !important;
        box-shadow: 0 0 0 3px rgba(56, 189, 248, .25) !important;
    }
    [data-testid="stCheckbox"] label span { color: var(--cx-text); }

    [data-testid="stAlert"] { border-radius: 8px; }

    @media (max-width: 768px) {
        .block-container { padding: 20px 16px 40px; }
        .cx-hero { padding: 24px 18px; }
        .cx-hero-title { font-size: 26px; line-height: 1.25; }
        .cx-kpi-value { font-size: 24px; }
        .cx-stepbar { padding: 16px; gap: 8px; font-size: 12px; }
        .cx-table th, .cx-table td { padding: 11px 10px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------- SESSION STATE -------------------------

for _key, _default in [
    ("history", None),
    ("result", None),
    ("last_upload_id", None),
    ("page", "Project Overview"),
    ("gate_cache", {}),
]:
    if _key not in st.session_state:
        st.session_state[_key] = _default

st.session_state.page = {
    "Dashboard": "Project Overview",
    "Scan History": "Analysis History",
    "Model Information": "About Project",
}.get(st.session_state.page, st.session_state.page)


# ------------------------- HELPERS -------------------------

def normalise_class_name(name: str) -> str:
    key = str(name).strip().lower().replace("_", " ")
    return _CLASS_LOOKUP.get(key, str(name))


def model_available() -> bool:
    return MODEL_FILE.is_file()


HISTORY_DB = APP_DIR / "pulmoai_history.sqlite3"


def _connect_history_db():
    connection = sqlite3.connect(HISTORY_DB, timeout=10)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS analyses (
            scan_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            file_name TEXT NOT NULL,
            ood_status TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence TEXT NOT NULL,
            report_pdf BLOB
        )"""
    )
    return connection


def load_persisted_history():
    with closing(_connect_history_db()) as connection, connection:
        rows = connection.execute(
            "SELECT scan_id, timestamp, file_name, ood_status, prediction, confidence "
            "FROM analyses ORDER BY timestamp, scan_id"
        ).fetchall()
    return [
        {
            "Scan ID": row[0], "Timestamp": row[1], "File": row[2],
            "OOD Status": row[3], "Prediction": row[4], "Confidence": row[5],
            "Images": None,
        }
        for row in rows
    ]


def save_persisted_record(row, report_pdf=None):
    with closing(_connect_history_db()) as connection, connection:
        connection.execute(
            """INSERT INTO analyses
               (scan_id, timestamp, file_name, ood_status, prediction, confidence, report_pdf)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(scan_id) DO UPDATE SET
                 timestamp=excluded.timestamp, file_name=excluded.file_name,
                 ood_status=excluded.ood_status, prediction=excluded.prediction,
                 confidence=excluded.confidence,
                 report_pdf=COALESCE(excluded.report_pdf, analyses.report_pdf)""",
            (
                row.get("Scan ID", ""), row.get("Timestamp", ""), row.get("File", ""),
                row.get("OOD Status", ""), row.get("Prediction", "—"),
                row.get("Confidence", "—"), sqlite3.Binary(report_pdf) if report_pdf else None,
            ),
        )


def load_persisted_reports():
    with closing(_connect_history_db()) as connection, connection:
        return connection.execute(
            "SELECT scan_id, timestamp, file_name, prediction, confidence, report_pdf "
            "FROM analyses WHERE report_pdf IS NOT NULL ORDER BY timestamp DESC, scan_id DESC"
        ).fetchall()


def clear_persisted_history():
    with closing(_connect_history_db()) as connection, connection:
        connection.execute("DELETE FROM analyses")


if st.session_state.history is None:
    try:
        st.session_state.history = load_persisted_history()
    except sqlite3.Error as error:
        st.session_state.history = []
        st.error(f"Analysis history could not be loaded from local storage: {error}")


def badge(text: str, kind: str = "success") -> str:
    """kind: success | error | warning | neutral"""
    return (
        f'<span class="cx-badge cx-{kind}"><span class="dot"></span>{html.escape(text)}</span>'
    )


def page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div style="margin-bottom:4px">'
        f'<p class="cx-kicker">{html.escape(kicker)}</p>'
        f'<p class="cx-title">{html.escape(title)}</p>'
        f'<p class="cx-sub">{html.escape(subtitle)}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )


def metric_card(label: str, value, icon: str, color: str) -> None:
    st.markdown(
        f'<div class="cx-kpi">'
        f'<div class="cx-kpi-top"><span>{html.escape(label)}</span>'
        f'<span class="ms" style="color:{color}">{icon}</span></div>'
        f'<div class="cx-kpi-value">{value}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def footer_note() -> None:
    st.markdown(
        f'<div class="cx-footer"><span class="ms">info</span>'
        f"<div>{html.escape(DISCLAIMER)}</div></div>",
        unsafe_allow_html=True,
    )


def scan_id(upload_id: str) -> str:
    return f"CXR-{upload_id[:8].upper()}"


def package_version(name):
    if not name:
        return "runtime"
    try:
        from importlib import metadata

        return metadata.version(name)
    except Exception:
        return "not installed"


def to_u8(array: np.ndarray) -> np.ndarray:
    return (np.clip(array, 0.0, 1.0) * 255).astype(np.uint8)


def history_export_rows(rows):
    export = []
    for row in rows:
        export.append(
            {
                "Scan ID": row.get("Scan ID", ""),
                "Timestamp": row.get("Timestamp", ""),
                "File": row.get("File", ""),
                "OOD Status": row.get("OOD Status", ""),
                "Predicted Class": row.get("Prediction", ""),
                "Confidence": row.get("Confidence", ""),
            }
        )
    return export


def history_table(rows, empty_text: str = "No analyses yet.") -> None:
    if not rows:
        st.markdown(
            f'<table class="cx-table"><tbody><tr>'
            f'<td class="cx-empty-row">{html.escape(empty_text)}</td>'
            f"</tr></tbody></table>",
            unsafe_allow_html=True,
        )
        return

    body = []
    for row in rows:
        status = row.get("OOD Status", "No gate")
        if status == "Valid chest X-ray":
            status_html = badge("Valid chest X-ray", "success")
        elif status == "OOD / Rejected":
            status_html = badge("OOD / Rejected", "error")
        else:
            status_html = badge(status, "warning")

        prediction = row.get("Prediction", "—")
        canonical = normalise_class_name(prediction)
        color = CLASS_COLORS.get(canonical, "#94A3B8")
        prediction_html = (
            f'<span style="font-weight:600;color:{color}">{html.escape(prediction)}</span>'
            if prediction and prediction != "—"
            else '<span class="cx-muted-text">—</span>'
        )
        confidence = row.get("Confidence", "—")

        body.append(
            "<tr>"
            f'<td class="cx-mono">{html.escape(row.get("Scan ID", ""))}</td>'
            f'<td class="cx-mono cx-muted-text">{html.escape(row.get("Timestamp", ""))}</td>'
            f"<td>{status_html}</td>"
            f"<td>{prediction_html}</td>"
            f'<td class="cx-mono" style="color:#38BDF8">{html.escape(confidence)}</td>'
            f'<td class="cx-mono cx-muted-text">{html.escape(row.get("File", ""))}</td>'
            "</tr>"
        )

    st.markdown(
        '<table class="cx-table"><thead><tr>'
        "<th>Scan ID</th><th>Timestamp</th><th>OOD quality status</th>"
        "<th>Predicted class</th><th>Confidence</th><th>File</th>"
        "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table>",
        unsafe_allow_html=True,
    )


def probability_bars(probabilities: dict, predicted: str) -> None:
    blocks = []
    ordered = sorted(
        probabilities.items(),
        key=lambda item: normalise_class_name(item[0]) != normalise_class_name(predicted),
    )
    for name, value in ordered:
        canonical = normalise_class_name(name)
        color = CLASS_COLORS.get(canonical, "#38BDF8")
        highlight = canonical == normalise_class_name(predicted)
        label_color = color if highlight else "#94A3B8"
        label_weight = "600" if highlight else "400"
        blocks.append(
            '<div class="cx-prob">'
            '<div class="cx-prob-head">'
            f'<span style="color:{label_color};font-size:14px;font-weight:{label_weight}">{html.escape(str(name))}</span>'
            f'<span class="cx-mono" style="color:{label_color}">{value * 100:.1f}%</span>'
            "</div>"
            f'<div class="cx-track"><div class="cx-fill" style="width:{max(value * 100, 0.6):.1f}%;background:{color}"></div></div>'
            "</div>"
        )
    st.markdown("".join(blocks), unsafe_allow_html=True)


# ------------------------- MODEL -------------------------

def _state_dict_from_checkpoint(checkpoint):
    """Accept several common checkpoint layouts and strip DataParallel prefixes."""
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, dict):
                state_dict = candidate
                class_names = checkpoint.get("class_names", EXPECTED_CLASSES)
                break
        else:
            if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
                state_dict = checkpoint
                class_names = EXPECTED_CLASSES
            else:
                raise KeyError(
                    "The checkpoint has no 'model_state_dict', 'state_dict' or 'model' entry."
                )
    else:
        raise ValueError("The checkpoint must be a dictionary.")

    cleaned = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }
    return cleaned, list(class_names)


def load_checkpoint():
    if not MODEL_FILE.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_FILE}. Place efficientnet_b0_best.pth "
            "inside the models folder next to app.py."
        )

    try:
        checkpoint = torch.load(MODEL_FILE, map_location=DEVICE, weights_only=True)
    except TypeError:
        checkpoint = torch.load(MODEL_FILE, map_location=DEVICE)

    state_dict, class_names = _state_dict_from_checkpoint(checkpoint)

    if len(class_names) != 3:
        raise ValueError(f"Expected 3 classes, but the checkpoint contains {len(class_names)}.")

    classifier_weight = state_dict.get("classifier.1.weight")
    if classifier_weight is not None and classifier_weight.shape[0] != len(class_names):
        raise ValueError("The checkpoint's classifier output size does not match its class names.")

    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model, [str(name) for name in class_names]


@st.cache_resource(show_spinner="Loading EfficientNet-B0 model...")
def get_model():
    return load_checkpoint()


@st.cache_resource(show_spinner="Loading chest X-ray domain validator...")
def get_hf_validator():
    if not VALIDATOR_IMPORTED or load_hf_validator is None:
        return None
    return load_hf_validator()


def preprocess_image(image: Image.Image):
    original_mode = image.mode
    original_format = image.format or "Unknown"
    original_size = image.size

    original_array = np.asarray(image)
    original_dtype = str(original_array.dtype)
    original_min = int(original_array.min())
    original_max = int(original_array.max())

    rgb_image = image.convert("RGB")
    resized_image = rgb_image.resize((IMAGE_SIZE, IMAGE_SIZE), BILINEAR)

    resized_array = np.asarray(resized_image, dtype=np.float32)
    scaled_array = resized_array / 255.0

    tensor_image = torch.from_numpy(scaled_array).permute(2, 0, 1)
    normalized_tensor = (tensor_image - IMAGENET_MEAN) / IMAGENET_STD
    model_input = normalized_tensor.unsqueeze(0).to(DEVICE)

    colourfulness = float(
        np.mean(np.abs(resized_array - resized_array.mean(axis=2, keepdims=True)))
    )

    metadata = {
        "original_format": original_format,
        "original_mode": original_mode,
        "original_width": original_size[0],
        "original_height": original_size[1],
        "original_dtype": original_dtype,
        "original_min": original_min,
        "original_max": original_max,
        "resized_min": int(resized_array.min()),
        "resized_max": int(resized_array.max()),
        "tensor_shape": str(tuple(normalized_tensor.shape)),
        "tensor_dtype": str(normalized_tensor.dtype),
        "normalized_min": float(normalized_tensor.min().item()),
        "normalized_max": float(normalized_tensor.max().item()),
        "model_input_shape": str(tuple(model_input.shape)),
        "colourfulness": colourfulness,
    }

    return rgb_image, resized_image, model_input, metadata


def predict_with_gradcam(model, input_tensor, target_class: int | None = None):
    """One forward pass, then Grad-CAM for the predicted (or given) class."""
    activations = []
    gradients = []
    target_layer = model.features[-1]

    def forward_hook(_module, _inputs, output):
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    handle = target_layer.register_forward_hook(forward_hook)

    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)
            predicted_index = int(torch.argmax(probabilities, dim=1).item())
            class_index = predicted_index if target_class is None else target_class
            logits[0, class_index].backward()

        if not activations or not gradients or gradients[0] is None:
            raise RuntimeError("Grad-CAM could not capture model activations.")

        feature_map = activations[0]
        gradient = gradients[0]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * feature_map).sum(dim=1)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        cam = cam[0, 0].detach().cpu().numpy()

        cam = cam - cam.min()
        maximum = cam.max()
        cam = cam / maximum if maximum > 0 else np.zeros_like(cam)

        return cam, probabilities.detach(), predicted_index
    finally:
        handle.remove()


def make_gradcam_images(original_rgb: Image.Image, cam: np.ndarray):
    base = (
        np.asarray(original_rgb.resize((IMAGE_SIZE, IMAGE_SIZE), BILINEAR), dtype=np.float32)
        / 255.0
    )
    heatmap = JET(cam)[..., :3].astype(np.float32)
    overlay = np.clip(0.60 * base + 0.40 * heatmap, 0.0, 1.0)
    return base, heatmap, overlay


def make_text_report(result: dict) -> str:
    probabilities = result["probabilities"]
    lines = [
        "CHEST X-RAY ANALYSIS REPORT",
        "=" * 48,
        f"Date and time: {result['time']}",
        "Model: EfficientNet-B0",
        f"Predicted class: {result['prediction']}",
        f"Model confidence: {result['confidence']:.2f}%",
        "",
        "CLASS PROBABILITIES",
    ]
    for name, value in probabilities.items():
        lines.append(f"{name}: {value * 100:.2f}%")

    lines.extend(
        [
            "",
            "PREPROCESSING",
            f"Original dimensions: {result['metadata']['original_width']} x "
            f"{result['metadata']['original_height']}",
            "Processed dimensions: 224 x 224",
            f"Original colour mode: {result['metadata']['original_mode']}",
            "Processed colour mode: RGB",
            f"Tensor shape: {result['metadata']['tensor_shape']}",
            f"Domain gate: {result.get('gate', 'not run')}",
            "",
            "IMPORTANT MEDICAL DISCLAIMER",
            "This is an educational research prototype, not a clinically "
            "validated diagnostic system. The model output does not confirm "
            "or exclude disease. Consult a qualified healthcare professional.",
            "Grad-CAM highlights image regions influencing the model; it does "
            "not measure disease severity or lung damage.",
        ]
    )
    return "\n".join(lines)


_PDF_STYLES = None


def _pdf_styles():
    global _PDF_STYLES
    if _PDF_STYLES is None:
        styles = getSampleStyleSheet()
        if "SmallNote" not in styles:
            styles.add(
                ParagraphStyle(
                    name="SmallNote",
                    parent=styles["BodyText"],
                    fontSize=8,
                    leading=11,
                )
            )
        _PDF_STYLES = styles
    return _PDF_STYLES


def _overlay_png(result: dict):
    overlay = result.get("overlay")
    if overlay is None:
        return None
    array = (np.clip(overlay, 0.0, 1.0) * 255).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(array, mode="RGB").save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def create_pdf_report(result: dict) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    styles = _pdf_styles()
    info = DISEASE_INFO.get(normalise_class_name(result["prediction"]))

    story = [
        Paragraph("Chest X-ray Analysis Report", styles["Title"]),
        Spacer(1, 5 * mm),
        Paragraph(f"Date and time: {xml_escape(str(result['time']))}", styles["BodyText"]),
        Paragraph(
            f"Image file: {xml_escape(str(result.get('filename', 'Uploaded image')))}",
            styles["BodyText"],
        ),
        Paragraph("Model: EfficientNet-B0", styles["BodyText"]),
        Paragraph(
            f"Predicted class: <b>{xml_escape(str(result['prediction']))}</b>",
            styles["Heading2"],
        ),
        Paragraph(f"Model confidence: {result['confidence']:.2f}%", styles["BodyText"]),
        Spacer(1, 3 * mm),
        Paragraph("Class probabilities", styles["Heading3"]),
    ]

    probability_rows = [["Class", "Probability"]]
    probability_rows += [
        [xml_escape(str(name)), f"{value * 100:.2f}%"]
        for name, value in result["probabilities"].items()
    ]
    table = Table(probability_rows, colWidths=[70 * mm, 45 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(table)

    overlay = _overlay_png(result)
    if overlay is not None:
        story += [
            Spacer(1, 5 * mm),
            Paragraph("Grad-CAM overlay", styles["Heading3"]),
            RLImage(overlay, width=64 * mm, height=64 * mm),
            Paragraph(
                "Highlighted regions influenced the model. This is not a disease "
                "boundary or a severity measure.",
                styles["SmallNote"],
            ),
        ]

    if info is not None:
        story += [
            Spacer(1, 4 * mm),
            Paragraph("Disease information (educational)", styles["Heading2"]),
        ]
        for heading, value in [
            ("Overview", info["overview"]),
            ("How it may affect the lungs", info["lung_effect"]),
        ]:
            story += [
                Paragraph(heading, styles["Heading3"]),
                Paragraph(xml_escape(value), styles["BodyText"]),
                Spacer(1, 2 * mm),
            ]
        for heading, key in [
            ("Common symptoms", "symptoms"),
            ("Possible causes", "causes"),
            ("General precautions", "precautions"),
        ]:
            story.append(Paragraph(heading, styles["Heading3"]))
            for item in info[key]:
                story.append(Paragraph("• " + xml_escape(item), styles["BodyText"]))
            story.append(Spacer(1, 2 * mm))
        story += [
            Paragraph("When to seek medical attention", styles["Heading3"]),
            Paragraph(xml_escape(info["urgent"]), styles["BodyText"]),
        ]

    story += [
        Spacer(1, 4 * mm),
        Paragraph("Preprocessing", styles["Heading2"]),
        Paragraph(
            "Original dimensions: "
            f"{result['metadata']['original_width']} × {result['metadata']['original_height']}; "
            "processed dimensions: 224 × 224 RGB; ImageNet normalization applied.",
            styles["BodyText"],
        ),
        Spacer(1, 4 * mm),
        Paragraph("Medical and research disclaimer", styles["Heading2"]),
        Paragraph(
            "This application is a student research prototype and is not a "
            "clinically validated diagnostic system. Its prediction does not "
            "confirm or exclude disease and must not guide treatment. A chest "
            "X-ray and AI output require interpretation by a qualified "
            "healthcare professional. Grad-CAM shows regions influencing the "
            "model and does not measure disease severity or lung damage.",
            styles["SmallNote"],
        ),
    ]

    doc.build(story)
    return buffer.getvalue()


# ------------------------- SIDEBAR -------------------------

with st.sidebar:
    st.markdown(
        """
        <div class="cx-brand">
          <div class="cx-brand-mark">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                 stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M12 4v8"></path>
              <path d="M12 8c-1.5 0-2.5.8-3 1.8"></path>
              <path d="M12 8c1.5 0 2.5.8 3 1.8"></path>
              <path d="M9 6.5C6.2 7.2 4 10.5 4 15.2c0 2.8 1.4 4.3 3.4 4.3 1.7 0 2.6-1.1 2.6-2.9V9.8"></path>
              <path d="M15 6.5c2.8.7 5 4 5 8.7 0 2.8-1.4 4.3-3.4 4.3-1.7 0-2.6-1.1-2.6-2.9V9.8"></path>
            </svg>
          </div>
          <div>
            <div class="cx-brand-title">CXR AI</div>
            <div class="cx-brand-sub">CHEST X-RAY RESEARCH</div>
          </div>
        </div>
        <p class="cx-nav-label">WORKSPACE</p>
        """,
        unsafe_allow_html=True,
    )

    glyphs = {
        "Project Overview": "▦",
        "X-ray Analysis": "◉",
        "Analysis History": "◷",
        "Reports": "▤",
        "About Project": "ⓘ",
    }
    for _item, _icon in NAV_ITEMS:
        if st.button(
            f"{glyphs.get(_item, '•')}   {_item}",
            key=f"nav-{_item}",
            type="primary" if st.session_state.page == _item else "secondary",
            width="stretch",
        ):
            st.session_state.page = _item
            st.rerun()

    st.markdown(
        """
        <div class="cx-callout">
          <div class="cx-callout-head">
            <span class="cx-callout-icon"><span class="ms">add</span></span>
            <span class="cx-callout-title">Explore your scans</span>
          </div>
          <p class="cx-callout-copy">
            Upload a chest X-ray to view AI analysis, model prediction and visual explanation
          </p>
          <div class="cx-tags">
            <span class="cx-tag mono">224×224</span>
            <span class="cx-tag">3 classes</span>
            <span class="cx-tag">Grad-CAM</span>
          </div>
          <div class="cx-callout-foot">
            <span style="width:8px;height:8px;border-radius:50%;background:#38BDF8;display:inline-block"></span>
            Analysis workspace
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

page = st.session_state.page

# ============================================================
# DASHBOARD
# ============================================================

if page == "Project Overview":
    st.markdown(
        """
        <section class="cx-hero">
          <div class="cx-hero-mark">
            <svg width="160" height="160" viewBox="0 0 120 120" fill="currentColor">
              <rect x="44" y="12" width="32" height="96" rx="6"></rect>
              <rect x="12" y="44" width="96" height="32" rx="6"></rect>
            </svg>
          </div>
          <p class="cx-hero-kicker">AUTOMATED CHEST X-RAY IMAGE QUALITY DETECTION &amp; LUNG ABNORMALITY LOCALISATION</p>
          <h1 class="cx-hero-title">AI Chest X-ray Abnormality Detection</h1>
          <p class="cx-hero-copy">
            An academic research prototype for three-class chest X-ray screening with
            EfficientNet-B0 and Grad-CAM explanations.
          </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    action_col, _ = st.columns([2, 7])
    with action_col:
        if st.button(
            "Open X-ray Analysis",
            type="primary",
            width="stretch",
            key="overview_open_analysis",
        ):
            st.session_state.page = "X-ray Analysis"
            st.rerun()

    history = st.session_state.history
    total = len(history)
    normal = sum(normalise_class_name(x.get("Prediction", "")) == "Normal" for x in history)
    pneumonia = sum(normalise_class_name(x.get("Prediction", "")) == "Pneumonia" for x in history)
    tb = sum(normalise_class_name(x.get("Prediction", "")) == "Tuberculosis" for x in history)

    st.markdown('<h2 class="cx-section">Persisted Analysis Summary</h2>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        metric_card("Total analyses", total, "analytics", "#38BDF8")
    with k2:
        metric_card("Normal results", normal, "check_circle", "#26C289")
    with k3:
        metric_card("Pneumonia results", pneumonia, "pulmonology", "#EE9800")
    with k4:
        metric_card("Tuberculosis results", tb, "warning", "#FB7185")

    st.markdown('<h2 class="cx-section">System Workflow</h2>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="cx-stepbar">
          <span>1. Upload image</span><span class="arrow">→</span>
          <span>2. Chest X-ray domain gate</span><span class="arrow">→</span>
          <span>3. Preprocess to 224 × 224 RGB</span><span class="arrow">→</span>
          <span>4. EfficientNet-B0: Normal / Pneumonia / TB</span><span class="arrow">→</span>
          <span>5. Grad-CAM explanation</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if history:
        st.markdown(
            '<div class="cx-emptystate">Latest analyses are listed below.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="cx-emptystate">'
            "No analyses yet. Open X-ray Analysis to upload an image."
            "</div>",
            unsafe_allow_html=True,
        )

    if not model_available():
        st.error(
            f"Model checkpoint not found at {MODEL_FILE}. Analysis will show this status "
            "instead of a prediction."
        )

    if history:
        st.markdown('<h2 class="cx-section">Recent Analysis</h2>', unsafe_allow_html=True)
        history_table(history[-5:][::-1], "No analyses yet.")

    footer_note()


# ============================================================
# X-RAY ANALYSIS
# ============================================================

elif page == "X-ray Analysis":
    page_header(
        "CLINICAL SCREENING PIPELINE",
        "X-ray Analysis",
        "Upload a chest radiograph to run the domain check, EfficientNet-B0 classification and Grad-CAM localization.",
    )

    uploaded_file = None
    upload_id = None
    gate_status = None
    gate_detail = ""
    metadata = None
    rgb_image = None
    input_tensor = None
    result = st.session_state.result

    left, right = st.columns([5, 7], gap="large")

    with left:
        with st.container(border=True):
            st.markdown(
                '<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px">'
                '<p class="cx-title-sm">Radiograph Input</p>'
                '<span class="cx-mono" style="color:#38BDF8">224 × 224 RGB</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            uploaded_file = st.file_uploader(
                "Drop chest X-ray image or click to browse",
                type=["jpg", "jpeg", "png"],
                help="JPG or PNG chest X-ray. Maximum file size: 15 MB.",
                label_visibility="collapsed",
                key="xray_uploader",
            )

            if uploaded_file is not None:
                kb = max(len(uploaded_file.getvalue()) / 1024, 0.1)
                size_text = f"{kb / 1024:.1f} MB" if kb >= 1024 else f"{kb:.0f} KB"
                st.markdown(
                    '<div style="display:flex;align-items:center;justify-content:space-between;'
                    "padding:8px 12px;background:#0B162C;border:1px solid #1E3254;border-radius:8px;margin-top:10px\">"
                    '<div style="display:flex;align-items:center;gap:8px;min-width:0">'
                    '<span class="ms" style="color:#38BDF8">image</span>'
                    f'<span class="cx-mono" style="color:#F8FAFC;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">'
                    f"{html.escape(uploaded_file.name)}</span></div>"
                    f'<span class="cx-mono" style="color:#94A3B8">{size_text}</span>'
                    "</div>",
                    unsafe_allow_html=True,
                )

        if uploaded_file is not None:
            try:
                uploaded_bytes = uploaded_file.getvalue()

                if len(uploaded_bytes) > MAX_UPLOAD_BYTES:
                    raise ValueError(
                        f"This file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
                    )

                try:
                    probe = Image.open(io.BytesIO(uploaded_bytes))
                    probe_width, probe_height = probe.size
                    probe.verify()
                except Exception as exc:
                    raise ValueError(
                        "The uploaded file is not a readable image. Please upload a valid "
                        "chest X-ray image."
                    ) from exc

                if probe_width * probe_height > MAX_PIXELS:
                    raise ValueError("This image has an unusually large pixel count.")

                upload_id = hashlib.sha256(uploaded_bytes).hexdigest()[:16]
                if st.session_state.last_upload_id != upload_id:
                    st.session_state.last_upload_id = upload_id
                    st.session_state.result = None
                    result = None

                original_image = Image.open(io.BytesIO(uploaded_bytes))
                original_image.load()
                original_image = ImageOps.exif_transpose(original_image)
                rgb_image, resized_image, input_tensor, metadata = preprocess_image(original_image)

                with st.container(border=True):
                    st.markdown(
                        '<p class="cx-kicker">IMAGE PREPARATION</p>'
                        '<p class="cx-title-sm" style="margin-bottom:12px">Original vs model input</p>',
                        unsafe_allow_html=True,
                    )
                    original_col, processed_col = st.columns(2, gap="small")
                    with original_col:
                        st.image(original_image, caption="Uploaded image", width="stretch")
                    with processed_col:
                        st.image(resized_image, caption="224 × 224 RGB", width="stretch")
                    st.caption(
                        "The displayed resized image is the model’s RGB input before ImageNet normalization."
                    )

                # Domain gate, cached per upload so widget reruns do not repeat it.
                gate_cache = st.session_state.gate_cache
                if upload_id in gate_cache:
                    gate_status, gate_detail = gate_cache[upload_id]
                else:
                    validator = None
                    if VALIDATOR_IMPORTED:
                        try:
                            validator = get_hf_validator()
                        except Exception:
                            validator = None

                    if validator is None:
                        gate_status = "skipped"
                        gate_detail = (
                            "chest_xray_validator.py was not found."
                            if not VALIDATOR_IMPORTED
                            else "The validator model could not be loaded."
                        )
                    else:
                        try:
                            passed, hf_result = validate_uploaded_image(
                                validator, uploaded_bytes, uploaded_file.name
                            )
                            if passed is True:
                                gate_status = "passed"
                                gate_detail = (
                                    "In-distribution thoracic radiograph confirmed by the "
                                    "Hugging Face gate."
                                )
                                if isinstance(hf_result, dict) and hf_result.get("status") == "review":
                                    gate_detail += " The auxiliary classifier had low own-confidence."
                            elif passed is False:
                                gate_status = "rejected"
                                gate_detail = (
                                    "The domain gate rejected this image as outside the chest "
                                    "X-ray domain."
                                )
                            else:
                                gate_status = "unavailable"
                                gate_detail = "The domain gate returned no decision."
                        except Exception:
                            gate_status = "unavailable"
                            gate_detail = "The domain gate raised an error for this image."

                    gate_cache[upload_id] = (gate_status, gate_detail)

                # Gate card
                with st.container(border=True):
                    if gate_status == "passed":
                        badge_html = badge("Valid chest X-ray", "success")
                    elif gate_status == "rejected":
                        badge_html = badge("OOD / Rejected", "error")
                    elif gate_status == "skipped":
                        badge_html = badge("Gate unavailable", "warning")
                    else:
                        badge_html = badge("Gate error", "warning")

                    st.markdown(
                        '<div style="display:flex;align-items:flex-start;justify-content:space-between;gap:8px">'
                        '<div><p class="cx-kicker">STAGE 1 • QUALITY GATE</p>'
                        '<p class="cx-title-sm">Chest X-ray Domain Gate</p></div>'
                        f"{badge_html}"
                        "</div>"
                        f'<p class="cx-sub" style="margin-top:10px">{html.escape(gate_detail)}</p>',
                        unsafe_allow_html=True,
                    )

                if gate_status == "rejected":
                    st.error(
                        "This image was rejected by the domain gate and was not classified. "
                        "Please upload a chest X-ray."
                    )
                    if not any(
                        row.get("_upload_id") == upload_id or row.get("Scan ID") == scan_id(upload_id)
                        for row in st.session_state.history
                    ):
                        rejected_entry = {
                            "Scan ID": scan_id(upload_id),
                            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "File": uploaded_file.name,
                            "OOD Status": "OOD / Rejected",
                            "Prediction": "—",
                            "Confidence": "—",
                            "Images": None,
                            "_upload_id": upload_id,
                        }
                        st.session_state.history = st.session_state.history + [rejected_entry]
                        try:
                            save_persisted_record(rejected_entry)
                        except sqlite3.Error as error:
                            st.warning(f"This rejected upload could not be saved to history: {error}")
                else:
                    # Analyze action
                    with st.container(border=True):
                        st.markdown(
                            '<p class="cx-kicker">STAGE 2 • CLASSIFICATION</p>'
                            '<p class="cx-title-sm" style="margin-bottom:12px">EfficientNet-B0</p>',
                            unsafe_allow_html=True,
                        )
                        if not model_available():
                            st.error(
                                f"Model checkpoint not found: {MODEL_FILE}. Add "
                                "models/efficientnet_b0_best.pth and upload the image again. "
                                "No prediction is shown without the trained model."
                            )
                            analyze = False
                        else:
                            analyze = st.button(
                                "Analyze X-ray",
                                type="primary",
                                width="stretch",
                            )

                        if analyze:
                            try:
                                with st.spinner("Running EfficientNet-B0 and Grad-CAM..."):
                                    model, class_names = get_model()
                                    cam, probs_tensor, predicted_index = predict_with_gradcam(
                                        model, input_tensor
                                    )
                                    probabilities = {
                                        class_names[i]: float(probs_tensor[0, i].item())
                                        for i in range(len(class_names))
                                    }
                                    prediction = class_names[predicted_index]
                                    confidence = probabilities[prediction] * 100.0
                                    base, heatmap, overlay = make_gradcam_images(rgb_image, cam)

                                    result = {
                                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                        "prediction": prediction,
                                        "confidence": confidence,
                                        "probabilities": probabilities,
                                        "metadata": metadata,
                                        "base": base,
                                        "heatmap": heatmap,
                                        "overlay": overlay,
                                        "filename": uploaded_file.name,
                                        "upload_id": upload_id,
                                        "gate": gate_status,
                                        "scan_id": scan_id(upload_id),
                                    }
                                    try:
                                        result["pdf"] = create_pdf_report(result)
                                    except Exception:
                                        result["pdf"] = None
                                    result["txt"] = make_text_report(result).encode("utf-8")
                                    st.session_state.result = result

                                    entry = {
                                        "Scan ID": result["scan_id"],
                                        "Timestamp": result["time"],
                                        "File": uploaded_file.name,
                                        "OOD Status": "Valid chest X-ray",
                                        "Prediction": prediction,
                                        "Confidence": f"{confidence:.2f}%",
                                        "Images": {
                                            "base": to_u8(base),
                                            "heatmap": to_u8(heatmap),
                                        },
                                        "_upload_id": upload_id,
                                    }
                                    st.session_state.history = [
                                        row for row in st.session_state.history
                                        if row.get("_upload_id") != upload_id
                                        and row.get("Scan ID") != result["scan_id"]
                                    ] + [entry]
                                    try:
                                        save_persisted_record(entry, result.get("pdf"))
                                    except sqlite3.Error as error:
                                        st.warning(f"The prediction is ready, but it could not be saved to persistent history: {error}")
                            except FileNotFoundError as error:
                                st.error(str(error))
                            except Exception as error:
                                st.error("The image could not be analyzed.")
                                st.exception(error)

                        result = st.session_state.result
                        if result is not None and result.get("upload_id") == upload_id:
                            header = (
                                '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:14px">'
                                "<p class=\"cx-kicker\" style=\"margin:0\">PREDICTION</p>"
                                f"{badge(result['prediction'], 'warning' if result['prediction'] != 'Normal' else 'success')}"
                                "</div>"
                            )
                            st.markdown(header, unsafe_allow_html=True)
                            probability_bars(result["probabilities"], result["prediction"])
                        else:
                            st.markdown(
                                '<p class="cx-sub">Run the analysis to see class probabilities.</p>',
                                unsafe_allow_html=True,
                            )

                    with st.expander("Preprocessing details"):
                        st.markdown(
                            f"""
                            **Pipeline**

                            - Original: `{metadata['original_width']} × {metadata['original_height']}` {metadata['original_mode']} → RGB
                            - Resize: bilinear to `224 × 224` (aspect ratio is not preserved)
                            - Tensor: `{metadata['tensor_shape']}` `{metadata['tensor_dtype']}`
                            - Normalization: ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`
                            - Normalized range: `{metadata['normalized_min']:.4f}` to `{metadata['normalized_max']:.4f}`
                            """
                        )
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "Property": "Dimensions",
                                        "Original": f"{metadata['original_width']} × {metadata['original_height']}",
                                        "Processed": "224 × 224",
                                    },
                                    {
                                        "Property": "Colour",
                                        "Original": metadata["original_mode"],
                                        "Processed": "RGB",
                                    },
                                    {
                                        "Property": "Pixels",
                                        "Original": f"{metadata['original_min']}–{metadata['original_max']}",
                                        "Processed": "0–1, then normalized",
                                    },
                                ]
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                        if metadata["colourfulness"] > 12:
                            st.warning(
                                "This image contains strong colour. Chest X-rays are normally "
                                "greyscale, so check that you uploaded the intended radiograph."
                            )

            except ValueError as error:
                st.error(str(error))
            except Exception as error:
                st.error("Unable to validate, read or preprocess this image.")
                st.exception(error)
        else:
            st.info("Upload an image to begin. No analysis will run until you upload one.")

    with right:
        with st.container(border=True):
            st.markdown(
                '<div style="display:flex;align-items:flex-start;justify-content:space-between;gap:12px">'
                '<div><p class="cx-kicker">STAGE 3 • VISUAL LOCALISATION</p>'
                '<p class="cx-title-sm">Grad-CAM Heatmap Overlay</p></div></div>',
                unsafe_allow_html=True,
            )

            current = st.session_state.result
            matched = current is not None and upload_id is not None and current.get("upload_id") == upload_id

            if matched or rgb_image is not None:
                if matched:
                    show_heatmap = st.toggle("Show heatmap", value=True)
                    opacity = st.slider("Heatmap opacity", 0, 100, 65, format="%d%%") / 100.0
                    if show_heatmap:
                        shown = np.clip(
                            (1 - opacity) * current["base"] + opacity * current["heatmap"], 0, 1
                        )
                    else:
                        shown = current["base"]
                    st.image(
                        shown,
                        width="stretch",
                        caption=None,
                    )
                    st.markdown(
                        '<div class="cx-telemetry">'
                        f'<span class="cx-chip">Layer: {TARGET_LAYER_NAME}</span>'
                        '<span class="cx-chip" style="color:#38BDF8">Input • 224×224</span>'
                        "</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        '<div style="display:flex;align-items:center;justify-content:space-between;margin-top:16px">'
                        '<span style="font-size:11px;font-weight:600;color:#94A3B8;text-transform:uppercase;letter-spacing:.8px">Low activation</span>'
                        '<div class="cx-legend-bar"></div>'
                        '<span style="font-size:11px;font-weight:600;color:#94A3B8;text-transform:uppercase;letter-spacing:.8px">High activation</span>'
                        "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.image(rgb_image, width="stretch")
                    st.caption("Radiograph loaded. Run the analysis to generate the Grad-CAM overlay.")
            else:
                st.markdown(
                    '<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;'
                    "min-height:320px;border:1px solid #1E3254;border-radius:8px;background:#060B16;color:#94A3B8;"
                    'text-align:center;padding:24px;gap:10px">'
                    '<span class="ms" style="font-size:32px;color:#38BDF8">radiology</span>'
                    "<div style=\"font-size:14px;font-weight:600;color:#F8FAFC\">No radiograph loaded</div>"
                    "<div style=\"font-size:13px\">Upload a chest X-ray to view the Grad-CAM localization.</div>"
                    "</div>",
                    unsafe_allow_html=True,
                )

            current = st.session_state.result
            matched = current is not None and upload_id is not None and current.get("upload_id") == upload_id

            if matched:
                st.markdown("---")
                disease = DISEASE_INFO.get(normalise_class_name(current["prediction"]))
                if disease is not None:
                    st.markdown("#### " + disease["title"])
                    st.write(disease["overview"])
                    with st.expander("Symptoms, causes and general precautions"):
                        st.markdown("**Common symptoms / relevant notes**")
                        for item in disease["symptoms"]:
                            st.markdown(f"- {item}")
                        st.markdown("**Possible causes**")
                        for item in disease["causes"]:
                            st.markdown(f"- {item}")
                        st.markdown("**How it may affect the lungs**")
                        st.write(disease["lung_effect"])
                        st.markdown("**General precautions**")
                        for item in disease["precautions"]:
                            st.markdown(f"- {item}")
                    st.warning("When to seek medical attention: " + disease["urgent"])
                    st.caption(
                        "General education based on the predicted category. Not a diagnosis "
                        "or personalized medical advice."
                    )

                dl1, dl2 = st.columns(2)
                with dl1:
                    if current.get("pdf"):
                        st.download_button(
                            "Download PDF report",
                            data=current["pdf"],
                            file_name="Chest_Xray_Analysis_Report.pdf",
                            mime="application/pdf",
                            width="stretch",
                        )
                with dl2:
                    st.download_button(
                        "Download TXT report",
                        data=current["txt"],
                        file_name="Chest_Xray_Analysis_Report.txt",
                        mime="text/plain",
                        width="stretch",
                    )

    footer_note()


# ============================================================
# ANALYSIS HISTORY
# ============================================================

elif page == "Analysis History":
    header_left, header_right = st.columns([7, 3], gap="medium")
    with header_left:
        page_header(
            "SCREENING LOGS",
            "Analysis History",
            "Persisted prediction records and domain gate outcomes. Image overlays remain available during the current session.",
        )
    with header_right:
        if st.button("New X-ray Analysis", type="primary", width="stretch"):
            st.session_state.page = "X-ray Analysis"
            st.rerun()

    history = st.session_state.history

    with st.container(border=True):
        f1, f2 = st.columns([2, 1])
        with f1:
            query = st.text_input(
                "Filter by scan ID, file or class",
                placeholder="Filter by scan ID, file or class...",
                label_visibility="collapsed",
            )
        with f2:
            class_filter = st.selectbox(
                "Class filter",
                ["All", "Normal", "Pneumonia", "Tuberculosis", "OOD Rejected"],
                label_visibility="collapsed",
            )

    filtered = []
    for row in history:
        prediction = normalise_class_name(row.get("Prediction", ""))
        if class_filter == "OOD Rejected":
            if row.get("OOD Status") != "OOD / Rejected":
                continue
        elif class_filter != "All" and prediction != class_filter:
            continue
        haystack = " ".join(
            str(row.get(key, "")) for key in ("Scan ID", "File", "Prediction", "OOD Status")
        ).lower()
        if query and query.strip().lower() not in haystack:
            continue
        filtered.append(row)

    history_table(filtered[::-1], "No scans match the current filter.")

    if history:
        with st.container(border=True):
            options = [
                row["Scan ID"]
                for row in history
                if isinstance(row.get("Images"), dict)
            ]
            if options:
                c1, c2 = st.columns([2, 1], gap="medium")
                with c1:
                    selected = st.selectbox("Inspect a scan", options)
                with c2:
                    show_history_overlay = st.checkbox("Show heatmap", value=True)

                selected_row = next(
                    (row for row in history if row.get("Scan ID") == selected), None
                )
                if selected_row is not None:
                    base = selected_row["Images"]["base"].astype(np.float32) / 255.0
                    heat = selected_row["Images"]["heatmap"].astype(np.float32) / 255.0
                    shown = np.clip(0.6 * base + 0.4 * heat, 0, 1) if show_history_overlay else base
                    v1, v2 = st.columns([1, 1])
                    with v1:
                        st.image(shown, width="stretch", caption="Grad-CAM overlay")
                    with v2:
                        st.markdown(
                            f'<div class="cx-note"><div style="font-weight:600;color:#F8FAFC;margin-bottom:6px">'
                            f"{html.escape(selected_row['Scan ID'])}</div>"
                            f"Predicted: {html.escape(selected_row.get('Prediction', '—'))}<br>"
                            f"Confidence: {html.escape(selected_row.get('Confidence', '—'))}<br>"
                            f"Gate: {html.escape(selected_row.get('OOD Status', '—'))}<br>"
                            f"Time: {html.escape(selected_row.get('Timestamp', '—'))}"
                            "</div>",
                            unsafe_allow_html=True,
                        )
            else:
                st.caption("No classified scans are available for Grad-CAM inspection yet.")

        a1, a2 = st.columns([2, 1])
        with a1:
            csv_data = pd.DataFrame(history_export_rows(history)).to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export history CSV",
                data=csv_data,
                file_name="AI_Chest_Xray_Analysis_History.csv",
                mime="text/csv",
            )
        with a2:
            if st.button("Clear saved history", width="stretch"):
                try:
                    clear_persisted_history()
                except sqlite3.Error as error:
                    st.error(f"Persistent history could not be cleared: {error}")
                    st.stop()
                st.session_state.history = []
                st.session_state.result = None
                st.session_state.last_upload_id = None
                st.session_state.gate_cache = {}
                st.rerun()

    footer_note()


# ============================================================
# REPORTS
# ============================================================

elif page == "Reports":
    page_header(
        "SAVED DOCUMENTS",
        "Reports",
        "Download PDF reports generated from completed model predictions.",
    )
    try:
        reports = load_persisted_reports()
    except sqlite3.Error as error:
        reports = []
        st.error(f"Saved reports could not be loaded: {error}")

    if not reports:
        st.info("No saved PDF reports yet. Complete an X-ray analysis to generate a report.")
        if st.button("Start X-ray Analysis", type="primary"):
            st.session_state.page = "X-ray Analysis"
            st.rerun()
    else:
        for scan, timestamp, filename, prediction, confidence, pdf_data in reports:
            with st.container(border=True):
                left, right = st.columns([7, 3])
                with left:
                    st.markdown(f"**{html.escape(scan)} · {html.escape(prediction)}**")
                    st.caption(f"{timestamp} · {html.escape(filename)} · Confidence {confidence}")
                with right:
                    st.download_button(
                        "Download PDF",
                        data=bytes(pdf_data),
                        file_name=f"{scan}_Report.pdf",
                        mime="application/pdf",
                        key=f"report-{scan}",
                        width="stretch",
                    )
    footer_note()


# ============================================================
# MODEL INFORMATION
# ============================================================

elif page == "Model Information":
    page_header(
        "ARCHITECTURE & VALIDATION",
        "Model Information",
        "Technical configuration of the screening pipeline, preprocessing tensor flow and Grad-CAM interpretability.",
    )

    def info_card(kicker, title, icon, copy, facts, color="#38BDF8"):
        st.markdown(
            '<div class="cx-kpi" style="min-height:0;justify-content:flex-start;gap:14px">'
            '<div style="display:flex;align-items:center;justify-content:space-between">'
            f'<span class="cx-kicker" style="margin:0">{html.escape(kicker)}</span>'
            f'<span class="ms" style="color:{color}">{icon}</span>'
            "</div>"
            f'<div style="font-size:20px;font-weight:600;color:#F8FAFC">{html.escape(title)}</div>'
            f'<p class="cx-sub">{html.escape(copy)}</p>'
            '<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;'
            'border-top:1px solid #1E3254;padding-top:12px">'
            + "".join(
                f'<div><div style="font-size:11px;font-weight:600;letter-spacing:.8px;'
                f'text-transform:uppercase;color:#94A3B8">{html.escape(label)}</div>'
                f'<div class="cx-mono" style="color:{value_color};margin-top:4px">{html.escape(value)}</div></div>'
                for label, value, value_color in facts
            )
            + "</div></div>",
            unsafe_allow_html=True,
        )

    row1, row2 = st.columns(2, gap="large")
    with row1:
        info_card(
            "STAGE 1 • QUALITY GATE",
            "Chest X-ray Domain Gate",
            "verified_user",
            "Optional Hugging Face gate that screens uploaded images for the chest X-ray domain before classification.",
            [
                ("Module status", "Available" if VALIDATOR_IMPORTED else "Not installed", "#26C289" if VALIDATOR_IMPORTED else "#FF5449"),
                ("Behaviour", "Screens upload", "#F8FAFC"),
            ],
        )
    with row2:
        info_card(
            "TENSOR PIPELINE",
            "224×224 RGB Preprocessing",
            "transform",
            "Converts radiographs to 3-channel RGB, applies a bilinear resize to 224×224 and normalizes with ImageNet statistics.",
            [
                ("Input shape", "[1, 3, 224, 224]", "#F8FAFC"),
                ("Normalization", "ImageNet-1K", "#38BDF8"),
            ],
        )

    row3, row4 = st.columns(2, gap="large")
    with row3:
        info_card(
            "STAGE 2 • CLASSIFIER",
            "EfficientNet-B0",
            "monitoring",
            "Three-class classification head (Normal, Pneumonia, Tuberculosis) loaded from your trained checkpoint.",
            [
                ("Checkpoint", "Found" if model_available() else "Missing", "#26C289" if model_available() else "#FF5449"),
                ("Classes", "3", "#F8FAFC"),
                ("Device", str(DEVICE).upper(), "#38BDF8"),
                ("Metrics", "Not recorded", "#94A3B8"),
            ],
        )
    with row4:
        info_card(
            "STAGE 3 • EXPLAINABILITY",
            "Grad-CAM",
            "gradient",
            "Class-discriminative gradients from the final convolutional block are weighted, ReLU-activated and upsampled for localization.",
            [
                ("Target layer", TARGET_LAYER_NAME, "#F8FAFC"),
                ("Upsampling", "Bilinear 224²", "#38BDF8"),
            ],
        )

    st.markdown(
        '<div class="cx-note" style="margin-top:16px">'
        "Accuracy, F1 and AUROC values are not stored by this application. Evaluate the "
        "checkpoint on your own held-out test set and report those numbers separately."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            '<p class="cx-kicker">RESEARCH SCOPE</p>'
            '<p class="cx-title-sm" style="margin-bottom:8px">About Project</p>'
            '<p class="cx-sub">This research workspace demonstrates how automated domain gating and '
            "Grad-CAM visual attribution can make pulmonary screening models more transparent and "
            "auditable in academic settings.</p>",
            unsafe_allow_html=True,
        )

    footer_note()


# ============================================================
# ABOUT PROJECT
# ============================================================

elif page == "About Project":
    page_header(
        "RESEARCH SCOPE",
        "About Project",
        "An educational chest X-ray screening prototype built for a CSE academic mini project.",
    )

    with st.container(border=True):
        st.markdown(
            '<p class="cx-kicker">OBJECTIVE</p>'
            '<p class="cx-title-sm" style="margin-bottom:8px">Automated chest X-ray quality detection '
            "and lung abnormality localization</p>"
            '<p class="cx-sub">Classifies chest radiographs into Normal, Pneumonia and Tuberculosis '
            "using EfficientNet-B0, with Grad-CAM visual explanations and an optional domain gate.</p>",
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown(
            '<p class="cx-kicker">TECHNOLOGIES</p>'
            '<p class="cx-sub" style="margin-bottom:10px">Select a technology to see what it does '
            "in this project.</p>",
            unsafe_allow_html=True,
        )

        tech_names = list(TECH_INFO.keys())
        if hasattr(st, "pills"):
            selected_tech = st.pills(
                "Technologies",
                tech_names,
                key="tech_pills",
                label_visibility="collapsed",
            )
        else:
            selected_tech = st.radio(
                "Technologies",
                tech_names,
                index=None,
                horizontal=True,
                key="tech_radio",
                label_visibility="collapsed",
            )

        if selected_tech:
            info = TECH_INFO[selected_tech]
            st.markdown(
                '<div class="cx-tech-detail">'
                '<div class="cx-tech-head">'
                f'<span class="cx-tech-icon"><span class="ms">{info["icon"]}</span></span>'
                "<div>"
                f'<div class="cx-tech-name">{html.escape(selected_tech)}</div>'
                f'<div class="cx-tech-role">{html.escape(info["role"])}</div>'
                "</div>"
                f'<span class="cx-tag mono" style="margin-left:auto">v{html.escape(package_version(info["package"]))}</span>'
                "</div>"
                f'<p>{html.escape(info["summary"])}</p>'
                f'<div class="cx-tech-used">Used in: {html.escape(info["used"])}</div>'
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption("Click one of the technologies above to see its role in the pipeline.")

    st.warning(
        "The optional domain gate is not a guarantee that every leg X-ray, CT scan, ECG or "
        "ordinary photo will be rejected. When it is unavailable the app says so instead of "
        "pretending the check ran. A model prediction is not a medical diagnosis; clinical "
        "interpretation must be performed by a qualified healthcare professional."
    )

    footer_note()

