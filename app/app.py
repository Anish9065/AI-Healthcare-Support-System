"""
AI-Enabled Multi-Disease Healthcare Support System Using YOLOv8
Production Streamlit Clinical Screening Application
"""

import os
import sys
from pathlib import Path
import streamlit as st
from PIL import Image
import pandas as pd
import altair as alt

# Set page configuration
st.set_page_config(
    page_title="AI Healthcare Support System | YOLOv8",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Resolve local paths
APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
EVAL_DIR = PROJECT_DIR / "evaluation"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from model_loader import load_screening_model, run_inference, MODEL_PATHS
from utils import validate_image, get_triage_info, get_sample_test_images

# Module configuration
MODULES = {
    "eye": {
        "title": "Eye Screening",
        "subtitle": "Diabetic Retinopathy Detection & Severity Grading",
        "modality": "Color Digital Fundus Photography",
        "icon": "👁️",
        "classes": 5,
        "eval_acc": "68.73%"
    },
    "brain": {
        "title": "Brain Screening",
        "subtitle": "Intracranial Tumor Classification",
        "modality": "Axial / Coronal / Sagittal Cranial MRI",
        "icon": "🧠",
        "classes": 4,
        "eval_acc": "87.06%"
    },
    "skin": {
        "title": "Skin Screening",
        "subtitle": "Pigmented Skin Lesion & Melanoma Screening",
        "modality": "Epiluminescence Dermatoscopy",
        "icon": "🔬",
        "classes": 7,
        "eval_acc": "74.63%"
    },
    "lungs": {
        "title": "Lung Screening",
        "subtitle": "Pulmonary Tuberculosis Detection",
        "modality": "PA Chest Radiograph (CXR)",
        "icon": "🫁",
        "classes": 2,
        "eval_acc": "92.70%"
    },
    "chest": {
        "title": "Chest Screening",
        "subtitle": "Pediatric Pneumonia Detection",
        "modality": "Pediatric AP Chest Radiograph",
        "icon": "🩺",
        "classes": 2,
        "eval_acc": "89.42%"
    }
}

# -------------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/caduceus.png", width=64)
    st.title("AI Healthcare System")
    st.caption("Deep Learning Medical Triage Prototype")
    st.markdown("---")

    st.subheader("⚙️ System Status")
    for key, mod in MODULES.items():
        weights_exist = MODEL_PATHS[key].exists()
        status_icon = "🟢" if weights_exist else "🔴"
        st.write(f"{status_icon} **{mod['title']}**: {mod['eval_acc']} Test Acc")

    st.markdown("---")
    st.subheader("⚡ Edge Viability")
    st.markdown("""
    - **Backbone**: YOLOv8n-cls
    - **Inference Latency**: ~3.9 - 7.5 ms
    - **Model Footprint**: 2.8 MB each
    - **Modality Isolation**: Strict 5-pipeline separation
    """)

    st.markdown("---")
    st.info(
        "💡 **Rural Healthcare Mission:** Designed to assist community health workers "
        "and primary clinics in low-resource environments with preliminary triage before tertiary referral."
    )

# -------------------------------------------------------------
# MAIN HEADER
# -------------------------------------------------------------
st.title("🩺 AI-Enabled Multi-Disease Healthcare Support System")
st.markdown(
    "**Deep Learning Computer Vision Decision-Support Platform for Rural & Underserved Communities**  \n"
    "*Powered by Ultralytics YOLOv8 Transfer Learning & Modality-Isolated Neural Ensembles*"
)
st.markdown("---")

# Navigation Tabs
tabs = st.tabs([
    "👁️ Eye Screening",
    "🧠 Brain Screening",
    "🔬 Skin Screening",
    "🫁 Lung Screening",
    "🩺 Chest Screening",
    "📊 Benchmarks & Evaluation",
    "ℹ️ Clinical Disclaimer"
])


def render_screening_module(category: str):
    """Renders single disease screening interface"""
    info = MODULES[category]
    st.subheader(f"{info['icon']} {info['title']}: {info['subtitle']}")
    st.caption(f"**Target Imaging Modality:** {info['modality']} | **Model:** YOLOv8n-cls ({info['classes']} Classes)")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("### 1. Ingest Medical Scan")
        uploaded_file = st.file_uploader(
            f"Upload {info['modality']} (.jpg, .jpeg, .png)",
            type=["jpg", "jpeg", "png"],
            key=f"uploader_{category}"
        )

        # Sample test image loader
        sample_imgs = get_sample_test_images(category, max_samples=4)
        selected_sample_path = None
        if sample_imgs:
            st.markdown("##### *Or select a benchmark test image:*")
            cols_samples = st.columns(len(sample_imgs))
            for idx, s in enumerate(sample_imgs):
                with cols_samples[idx]:
                    if st.button(f"Test #{idx+1}\n({s['class']})", key=f"btn_{category}_{idx}"):
                        selected_sample_path = s["path"]

        image_to_process = None
        is_modality_conforming = True
        modality_status_msg = ""
        
        if uploaded_file:
            is_valid, err_msg, is_modality_conforming, modality_status_msg, pil_img = validate_image(uploaded_file, category=category)
            if not is_valid:
                st.error(f"❌ Upload Error: {err_msg}")
            else:
                image_to_process = pil_img
                st.image(image_to_process, caption="Uploaded File Preview", use_container_width=True)
                if not is_modality_conforming:
                    st.error(f"🚫 **Clinical Input Rejection:** {modality_status_msg}")
                    st.warning("⚠️ **Notice:** Medical AI models operating under a closed-world assumption cannot diagnose non-clinical imagery. Running analysis on this image will yield arbitrary results.")
                else:
                    st.success("✅ **Verified Clinical Scan:** Image optical characteristics conform to the expected medical modality.")
        elif selected_sample_path:
            image_to_process = Image.open(selected_sample_path).convert("RGB")
            st.image(image_to_process, caption=f"Selected Benchmark Sample ({selected_sample_path.name})", use_container_width=True)
            st.success("✅ **Verified Clinical Scan:** Benchmark test partition sample.")

    with col2:
        st.markdown("### 2. Clinical Analysis & Triage")
        if image_to_process is not None:
            analyze_btn = st.button(f"🔍 Run YOLOv8 Screening Analysis", key=f"run_{category}", type="primary", use_container_width=True)
            
            if analyze_btn:
                with st.spinner("Extracting multi-scale convolutional visual features..."):
                    try:
                        model = load_screening_model(category)
                        res = run_inference(model, image_to_process, category)
                        triage = get_triage_info(
                            category=category,
                            raw_class=res["raw_class"],
                            confidence=res["confidence"],
                            num_classes=info["classes"],
                            is_conforming=is_modality_conforming
                        )

                        # Check for Out-of-Distribution / High Uncertainty
                        if triage.get("is_uncertain", False):
                            st.markdown(
                                f"""
                                <div style="background-color: #FEF2F2; border-left: 6px solid #DC2626; padding: 16px; border-radius: 8px; margin-bottom: 20px;">
                                    <h3 style="color: #991B1B; margin: 0 0 8px 0;">{triage['icon']} {triage['level']}</h3>
                                    <p style="font-size: 1.05rem; margin: 0; color: #1E293B;"><b>Model Raw Output:</b> {res['display_class']} (Confidence: {res['confidence']}%)</p>
                                    <p style="font-size: 0.95rem; margin: 6px 0 0 0; color: #7F1D1D;"><b>Safety Alert:</b> {triage['action']}</p>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                        else:
                            # Display Standard Triage Badge
                            st.markdown(
                                f"""
                                <div style="background-color: {triage['color']}22; border-left: 6px solid {triage['color']}; padding: 16px; border-radius: 8px; margin-bottom: 20px;">
                                    <h3 style="color: {triage['color']}; margin: 0 0 8px 0;">{triage['icon']} Primary Finding: {res['display_class']}</h3>
                                    <p style="font-size: 1.1rem; margin: 0;"><b>Calibrated Model Confidence:</b> {res['confidence']}%</p>
                                    <p style="font-size: 1.0rem; margin: 4px 0 0 0;"><b>Triage Priority:</b> <span style="font-weight: 700; color: {triage['color']};">{triage['level']}</span></p>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                        # Recommended Action
                        st.markdown("#### 📋 Recommended Clinical Protocol")
                        st.info(f"**Action Required:** {triage['action']}")

                        # Probability Distribution Bar Chart
                        st.markdown("#### 📊 Full Softmax Probability Vector")
                        df_probs = pd.DataFrame(
                            list(res["distribution"].items()),
                            columns=["Pathology / Finding", "Probability (%)"]
                        ).sort_values(by="Probability (%)", ascending=True)

                        chart = alt.Chart(df_probs).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
                            x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 100])),
                            y=alt.Y("Pathology / Finding:N", sort="-x", axis=alt.Axis(title=None)),
                            color=alt.Color("Probability (%):Q", scale=alt.Scale(scheme="blues")),
                            tooltip=["Pathology / Finding", "Probability (%)"]
                        ).properties(height=240)

                        st.altair_chart(chart, use_container_width=True)

                        # Inference metadata
                        st.caption(f"⏱️ Model Inference Latency: **{res['inference_speed_ms']} ms** | Model Architecture: YOLOv8n-cls")

                    except Exception as e:
                        st.error(f"Inference Pipeline Error: {e}")
        else:
            st.info("👈 Please upload an image or select a benchmark sample to begin screening.")


# Render Screening Tabs
with tabs[0]:
    render_screening_module("eye")

with tabs[1]:
    render_screening_module("brain")

with tabs[2]:
    render_screening_module("skin")

with tabs[3]:
    render_screening_module("lungs")

with tabs[4]:
    render_screening_module("chest")

# -------------------------------------------------------------
# BENCHMARKS TAB
# -------------------------------------------------------------
with tabs[5]:
    st.subheader("📊 Experimental Evaluation on Untouched Test Partitions")
    st.markdown(
        "Every metric below is derived from genuinely trained YOLOv8 models evaluated on strictly "
        "independent test splits containing **5,418 total images**."
    )

    comp_file = EVAL_DIR / "model_comparison.json"
    if comp_file.exists():
        import json
        with open(comp_file) as f:
            comp_data = json.load(f)
        df_comp = pd.DataFrame(comp_data)
        st.dataframe(
            df_comp[[
                "category", "title", "num_classes", "test_samples",
                "accuracy", "precision_macro", "recall_macro", "f1_macro",
                "avg_latency_ms", "model_size_mb"
            ]].rename(columns={
                "category": "Domain",
                "title": "Disease Target",
                "num_classes": "Classes",
                "test_samples": "Test Scans",
                "accuracy": "Top-1 Accuracy",
                "precision_macro": "Precision (Macro)",
                "recall_macro": "Recall (Macro)",
                "f1_macro": "F1-Score (Macro)",
                "avg_latency_ms": "Latency (ms)",
                "model_size_mb": "Weights Size"
            }),
            use_container_width=True
        )

    st.markdown("### 🔬 Test Partition Confusion Matrices")
    cols_cm = st.columns(3)
    cm_categories = ["brain", "chest", "lungs", "eye", "skin"]
    for idx, c in enumerate(cm_categories):
        cm_p = EVAL_DIR / c / "confusion_matrix.png"
        if cm_p.exists():
            with cols_cm[idx % 3]:
                st.image(str(cm_p), caption=f"{c.upper()} Confusion Matrix", use_container_width=True)

# -------------------------------------------------------------
# DISCLAIMER TAB
# -------------------------------------------------------------
with tabs[6]:
    st.subheader("⚠️ Statutory Research & Educational Prototype Notice")
    st.warning("""
    ### IMPORTANT MEDICAL DISCLAIMER
    1. **Not a Diagnostic Medical Device:** This software is an academic engineering demonstration developed exclusively for educational and deep learning research purposes. It is **NOT** approved by the FDA, CE, CDSCO, or any statutory medical authority.
    2. **Clinical Decision Support Only:** The output probabilities generated by this system must **never** be used as the sole basis for clinical diagnosis, treatment initiation, or withholding of medical care.
    3. **Professional Consultation Mandatory:** All predictions must be reviewed and correlated with clinical symptoms and confirmatory lab tests by a qualified, board-certified healthcare professional (Ophthalmologist, Radiologist, Dermatologist, Pulmonologist, or General Physician).
    4. **Limitation of Liability:** The authors, researchers, and developers assume no liability for diagnostic misclassifications, clinical decisions, or outcomes arising from the use of this software.
    """)
