"""
Model Loader and Inference Engine
AI-Enabled Multi-Disease Healthcare Support System Using YOLOv8

Safely caches and manages PyTorch / Ultralytics YOLOv8 classification weights.
"""

import os
from pathlib import Path
import streamlit as st
from ultralytics import YOLO

# Resolve paths
APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
MODELS_DIR = PROJECT_DIR / "models"

MODEL_PATHS = {
    "brain": MODELS_DIR / "brain_best.pt",
    "eye": MODELS_DIR / "eye_best.pt",
    "lungs": MODELS_DIR / "lungs_best.pt",
    "chest": MODELS_DIR / "chest_best.pt",
    "skin": MODELS_DIR / "skin_best.pt"
}

CLINICAL_CLASS_NAMES = {
    "brain": {
        "glioma": "Glioma (Malignant Glial Tumor)",
        "meningioma": "Meningioma (Meningeal Tumor)",
        "notumor": "No Tumor (Normal Cranial MRI)",
        "pituitary": "Pituitary Tumor (Adenoma)"
    },
    "eye": {
        "No_DR": "Stage 0: No Diabetic Retinopathy",
        "Mild": "Stage 1: Mild Non-Proliferative DR",
        "Moderate": "Stage 2: Moderate Non-Proliferative DR",
        "Severe": "Stage 3: Severe Non-Proliferative DR",
        "Proliferate_DR": "Stage 4: Proliferative Diabetic Retinopathy"
    },
    "lungs": {
        "Normal": "Normal (Clear Pulmonary Parenchyma)",
        "Tuberculosis": "Tuberculosis (Active/Cavitory TB Infiltrates)"
    },
    "chest": {
        "NORMAL": "Normal (Clear Pediatric Lungs)",
        "PNEUMONIA": "Pneumonia (Bacterial Consolidation / Viral Infiltrate)"
    },
    "skin": {
        "akiec": "Actinic Keratosis / Intraepithelial Carcinoma (Precancerous)",
        "bcc": "Basal Cell Carcinoma (Malignant)",
        "bkl": "Benign Keratosis-like Lesion",
        "df": "Dermatofibroma (Benign)",
        "mel": "Melanoma (Malignant Neoplasm - High Risk)",
        "nv": "Melanocytic Nevus (Benign Mole)",
        "vasc": "Vascular Lesion (Benign Angioma)"
    }
}


@st.cache_resource(show_spinner="Loading YOLOv8 neural weights...")
def load_screening_model(category: str):
    """
    Loads and caches YOLOv8 classification model for the selected category.
    """
    if category not in MODEL_PATHS:
        raise ValueError(f"Unknown category: {category}")
        
    model_path = MODEL_PATHS[category]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model weights not found at {model_path}. "
            "Please ensure train_models.py has been executed."
        )
        
    model = YOLO(str(model_path))
    return model


def run_inference(model, image_path_or_pil, category: str):
    """
    Runs model prediction and returns formatted confidence distribution.
    """
    results = model.predict(source=image_path_or_pil, imgsz=224, verbose=False)
    probs_obj = results[0].probs
    
    # Extract top prediction and probabilities
    top1_index = int(probs_obj.top1)
    top1_class_raw = model.names[top1_index]
    top1_conf = float(probs_obj.top1conf)
    
    # Build complete class confidence dictionary
    conf_distribution = {}
    class_mapping = CLINICAL_CLASS_NAMES.get(category, {})
    
    for idx, raw_name in model.names.items():
        conf_val = float(probs_obj.data[idx])
        display_name = class_mapping.get(raw_name, raw_name)
        conf_distribution[display_name] = round(conf_val * 100, 2)
        
    top1_display = class_mapping.get(top1_class_raw, top1_class_raw)
    
    return {
        "raw_class": top1_class_raw,
        "display_class": top1_display,
        "confidence": round(top1_conf * 100, 2),
        "distribution": conf_distribution,
        "inference_speed_ms": round(float(results[0].speed["inference"]), 2)
    }
