"""
Clinical Utilities, Image Validation & Triage Logic
AI-Enabled Multi-Disease Healthcare Support System Using YOLOv8
"""

import os
import random
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_DIR / "datasets"

TRIAGE_GUIDELINES = {
    "brain": {
        "glioma": {
            "level": "Urgent",
            "color": "#DC2626", # Red
            "icon": "🚨",
            "action": "Immediate neurosurgical consultation, brain MRI with contrast, and stereotactic biopsy evaluation."
        },
        "meningioma": {
            "level": "Urgent",
            "color": "#DC2626",
            "icon": "⚠️",
            "action": "Neurosurgical referral for anatomical mass-effect evaluation and baseline volumetric monitoring."
        },
        "pituitary": {
            "level": "Priority",
            "color": "#EA580C", # Orange
            "icon": "⚠️",
            "action": "Endocrine hormone panel (prolactin, GH, ACTH) and visual field perimetry examination."
        },
        "notumor": {
            "level": "Routine",
            "color": "#16A34A", # Green
            "icon": "✅",
            "action": "No mass lesion identified on screening. Correlate with clinical neurological symptoms."
        }
    },
    "eye": {
        "No_DR": {
            "level": "Routine",
            "color": "#16A34A",
            "icon": "✅",
            "action": "Annual dilated fundus screening recommended as per ADA standard diabetes care."
        },
        "Mild": {
            "level": "Routine",
            "color": "#16A34A",
            "icon": "ℹ️",
            "action": "Microaneurysms detected. Maintain strict glycemic/HbA1c and blood pressure control; rescreen in 12 months."
        },
        "Moderate": {
            "level": "Priority",
            "color": "#EA580C",
            "icon": "⚠️",
            "action": "Exudates and hemorrhages observed. Non-urgent ophthalmologist review within 3-6 months; OCT evaluation."
        },
        "Severe": {
            "level": "Urgent",
            "color": "#DC2626",
            "icon": "🚨",
            "action": "Pre-proliferative changes (>20 hemorrhages/quadrant). Urgent retina specialist referral (<2 weeks) for panretinal photocoagulation assessment."
        },
        "Proliferate_DR": {
            "level": "Urgent",
            "color": "#DC2626",
            "icon": "🚨",
            "action": "Active neovascularization. Immediate vitreoretinal intervention required to prevent catastrophic vitreous hemorrhage or tractional retinal detachment."
        }
    },
    "lungs": {
        "Normal": {
            "level": "Routine",
            "color": "#16A34A",
            "icon": "✅",
            "action": "Clear lung fields. No radiographic signs of active pulmonary tuberculosis or consolidation."
        },
        "Tuberculosis": {
            "level": "Urgent",
            "color": "#DC2626",
            "icon": "🚨",
            "action": "Radiographic findings suspicious for pulmonary TB. Order immediate sputum GeneXpert/microscopy, isolate patient, and notify district TB dispensary."
        }
    },
    "chest": {
        "NORMAL": {
            "level": "Routine",
            "color": "#16A34A",
            "icon": "✅",
            "action": "Normal pediatric pulmonary parenchyma. Costophrenic and cardiophrenic angles sharp."
        },
        "PNEUMONIA": {
            "level": "Urgent",
            "color": "#DC2626",
            "icon": "🚨",
            "action": "Focal consolidation or diffuse infiltrates detected. Immediate pediatric clinical assessment for respiratory rate, oxygen saturation, and antimicrobial therapy."
        }
    },
    "skin": {
        "mel": {
            "level": "Urgent",
            "color": "#DC2626",
            "icon": "🚨",
            "action": "Dermatoscopic signs suggestive of Malignant Melanoma. Urgent dermatologist referral within 7 days for complete excisional biopsy with 2mm margins."
        },
        "bcc": {
            "level": "Priority",
            "color": "#EA580C",
            "icon": "⚠️",
            "action": "Basal Cell Carcinoma suspected. Schedule dermatology visit for biopsy, dermoscopy staging, and surgical/cryoablation planning."
        },
        "akiec": {
            "level": "Priority",
            "color": "#EA580C",
            "icon": "⚠️",
            "action": "Actinic Keratosis / Bowen's disease (precancerous). Dermatological evaluation for 5-fluorouracil, imiquimod, or cryotherapy."
        },
        "nv": {
            "level": "Routine",
            "color": "#16A34A",
            "icon": "✅",
            "action": "Melanocytic Nevus (benign mole). Self-monitoring using ABCDE criteria (Asymmetry, Border, Color, Diameter, Evolution)."
        },
        "bkl": {
            "level": "Routine",
            "color": "#16A34A",
            "icon": "✅",
            "action": "Benign keratosis / seborrheic keratosis. No therapeutic intervention mandatory unless symptomatic or irritated."
        },
        "df": {
            "level": "Routine",
            "color": "#16A34A",
            "icon": "✅",
            "action": "Dermatofibroma (benign fibrohistiocytic lesion). Positive pinch sign confirmation; routine follow-up."
        },
        "vasc": {
            "level": "Routine",
            "color": "#16A34A",
            "icon": "✅",
            "action": "Benign vascular lesion (hemangioma / cherry angioma). Reassure patient; cosmetic removal only if required."
        }
    }
}


def check_modality_conformance(pil_image, category: str):
    """
    Validates whether uploaded image optical features match the clinical modality:
      - Desktop Screenshot / Synthetic Graphic check (flat UI color blocks)
      - Chest CXR / Brain MRI: Monochromatic/grayscale (color divergence < 7.0)
      - Skin (Dermatoscopy): Human skin chrominance cluster in YCrCb (> 35% skin coverage)
      - Eye (Fundus): Non-grayscale optical fundus profile
    Returns: (is_conforming: bool, message: str)
    """
    arr = np.array(pil_image.convert("RGB"))
    h, w, c = arr.shape
    
    # 1. Synthetic UI / Screenshot Detection
    # Screenshots contain large uniform rectangular backgrounds (e.g., solid gray, dark blue window)
    pixels = arr.reshape(-1, 3)
    # Downsample for fast unique calculation
    sampled_pixels = pixels[::4]
    _, counts = np.unique(sampled_pixels, axis=0, return_counts=True)
    top_color_pct = (np.max(counts) / len(sampled_pixels)) * 100.0
    
    if top_color_pct > 14.0:
        return False, (
            f"Non-Medical Screenshot Detected: This image contains large flat digital color blocks "
            f"({top_color_pct:.1f}% uniform UI pixels) characteristic of desktop software, dialog boxes, "
            f"or screenshots. Real medical scans contain continuous optical camera or radiographic sensor noise."
        )

    # 2. Color Divergence (for Grayscale Modalities)
    r, g, b = arr[:, :, 0].astype(float), arr[:, :, 1].astype(float), arr[:, :, 2].astype(float)
    rg_diff = np.mean(np.abs(r - g))
    rb_diff = np.mean(np.abs(r - b))
    gb_diff = np.mean(np.abs(g - b))
    color_divergence = (rg_diff + rb_diff + gb_diff) / 3.0

    if category in ["chest", "lungs", "brain"]:
        # Medical X-rays & MRIs are strictly monochromatic (divergence < 6.0)
        if color_divergence > 7.0:
            return False, (
                f"Modality Mismatch: {category.upper()} screening expects a monochromatic grayscale "
                f"radiograph/MRI. The uploaded image contains high color divergence ({color_divergence:.1f}), "
                f"indicating a non-radiological photo or graphic."
            )

    # 3. Dermatoscopic Skin Chrominance Verification (for Skin Module)
    elif category == "skin":
        ycrcb = cv2.cvtColor(arr, cv2.COLOR_RGB2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        # Skin color cluster in YCrCb: Cr in [130, 180], Cb in [75, 135]
        skin_mask = (cr >= 130) & (cr <= 180) & (cb >= 75) & (cb <= 135)
        skin_coverage = np.mean(skin_mask) * 100.0
        
        if skin_coverage < 35.0:
            return False, (
                f"Non-Dermatoscopic Image: The uploaded file does not contain human skin tissue "
                f"(detected skin tone coverage: {skin_coverage:.1f}%, required: >= 35%). "
                f"The skin screening module requires an epiluminescence dermatoscopy scan of a skin lesion."
            )

    # 4. Retinal Fundus Verification (for Eye Module)
    elif category == "eye":
        if color_divergence < 1.5:
            return False, (
                "Modality Mismatch: Eye screening expects a color retinal fundus photograph, "
                "but the uploaded image is completely grayscale."
            )

    return True, "Valid clinical scan profile."


def validate_image(uploaded_file, category: str = "chest"):
    """
    Validates uploaded image file size, format, readable dimensions, and clinical modality.
    Returns: (is_valid: bool, error_message: str, is_conforming: bool, modality_message: str, PIL.Image object)
    """
    if uploaded_file is None:
        return False, "No file uploaded.", False, "", None
        
    allowed_extensions = {".jpg", ".jpeg", ".png"}
    file_ext = Path(uploaded_file.name).suffix.lower()
    if file_ext not in allowed_extensions:
        return False, f"Unsupported file type '{file_ext}'. Please upload a medical image (.jpg, .jpeg, .png).", False, "", None
        
    file_size_mb = uploaded_file.size / (1024 * 1024)
    if file_size_mb > 25.0:
        return False, f"File too large ({file_size_mb:.1f} MB). Maximum allowed size is 25 MB.", False, "", None
        
    try:
        image = Image.open(uploaded_file)
        image.verify()
        image = Image.open(uploaded_file).convert("RGB")
        
        width, height = image.size
        if width < 32 or height < 32:
            return False, f"Image resolution ({width}x{height}) is too small for feature extraction.", False, "", None
            
        # Check clinical modality conformance
        is_conforming, modality_msg = check_modality_conformance(image, category)
        
        return True, "", is_conforming, modality_msg, image
    except Exception as e:
        return False, f"Corrupted or unreadable image file: {e}", False, "", None


def get_triage_info(category: str, raw_class: str, confidence: float, num_classes: int = 2, is_conforming: bool = True):
    """
    Retrieves triage severity, color code, and clinical recommendation.
    Incorporates Out-of-Distribution (OOD) uncertainty safeguards:
    If the image failed modality verification or confidence is near random guessing,
    it flags the result as Inconclusive/OOD rather than asserting a false diagnosis.
    """
    # If image failed optical modality check
    if not is_conforming:
        return {
            "level": "Invalid Non-Medical Input",
            "color": "#DC2626", # Red
            "icon": "🚫",
            "is_uncertain": True,
            "action": (
                "The uploaded image does not match the clinical modality for this screening module. "
                "Deep learning models trained under closed-world assumptions produce arbitrary predictions on non-clinical data. "
                "Please upload a genuine medical scan or select a test sample."
            )
        }

    # Uncertainty / OOD detection threshold
    uncertainty_threshold = 62.0 if num_classes == 2 else 35.0
    
    if confidence < uncertainty_threshold:
        return {
            "level": "Inconclusive / OOD",
            "color": "#64748B", # Slate Grey
            "icon": "❓",
            "is_uncertain": True,
            "action": (
                f"High model uncertainty (Confidence: {confidence}% is near random chance). "
                f"The network was unable to extract definitive pathological features. "
                f"Ensure the scan is a genuine, properly oriented clinical image and consult a physician."
            )
        }

    cat_triage = TRIAGE_GUIDELINES.get(category, {})
    triage = cat_triage.get(raw_class, {
        "level": "Evaluation Required",
        "color": "#6B7280",
        "icon": "🔍",
        "is_uncertain": False,
        "action": "Clinical examination recommended by a qualified healthcare provider."
    }).copy()
    triage["is_uncertain"] = False
    return triage


def get_sample_test_images(category: str, max_samples=4):
    """
    Fetches actual test images from the benchmark test partition for user testing.
    """
    test_dir = DATASETS_DIR / category / "test"
    if not test_dir.exists():
        return []
        
    all_imgs = [p for p in test_dir.rglob("*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not all_imgs:
        return []
        
    random.seed(42)
    selected = random.sample(all_imgs, min(len(all_imgs), max_samples))
    return [{"path": p, "class": p.parent.name, "name": p.name} for p in selected]
