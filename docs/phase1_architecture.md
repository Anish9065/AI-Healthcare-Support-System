# Phase 1: Architecture and Dataset Specification
## Project: AI-Enabled Multi-Disease Healthcare Support System for Rural and Underserved Communities Using YOLOv8

### 1. Executive Summary & Clinical Context
In rural primary healthcare centers (PHCs) and underserved community outposts across developing regions, access to certified medical specialists—such as ophthalmologists, radiologists, and dermatologists—is severely constrained. Patients often travel hundreds of kilometers for preliminary screening, leading to delayed diagnoses of critical, treatable conditions such as Diabetic Retinopathy, Brain Tumors, Malignant Melanoma, Pulmonary Tuberculosis, and Bacterial/Viral Pneumonia.

This system provides a multi-disease triage and decision-support architecture using state-of-the-art YOLOv8 classification networks (`yolov8n-cls`). To uphold clinical validity and algorithmic integrity, **unrelated medical modalities are never mixed into a single monolithic network**. Instead, the platform deploys five specialized, independently trained deep convolutional vision models coordinated through an intelligent modality-routing Streamlit application.

---

### 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph UI_Layer ["Client & Clinical Presentation Layer (Streamlit)"]
        UI[Medical Staff Interface / Web Dashboard]
        Upload[Secure Medical Image Ingestion & Format Validator]
        ModSelect[Modality Selector: Eye | Brain | Skin | Lungs | Chest]
        Report[Triage Report Generator & Clinical Referral Engine]
    end

    subgraph Pipeline_Router ["Modality Router & Preprocessing Pipeline"]
        Router{Route by Modality}
        PreEye[Retina Fundus Pipeline: Aspect-Ratio Crop + CLAHE Normalization]
        PreBrain[Brain MRI Pipeline: Bone/Air Noise Filter + Slice Centering]
        PreSkin[Dermatoscopy Pipeline: Vignette Correction + Center Standardization]
        PreLungs[Lung CXR Pipeline: Parenchymal Equalization + Channel Alignment]
        PreChest[Chest CXR Pipeline: Pediatric Bone Contrast Adjust + Channel Alignment]
    end

    subgraph Inference_Engine ["Independent YOLOv8-cls Neural Engines (Ultralytics)"]
        M1[("Model 1: Eye\n(yolov8n-cls\n5 Classes)")]
        M2[("Model 2: Brain\n(yolov8n-cls\n4 Classes)")]
        M3[("Model 3: Skin\n(yolov8n-cls\n7 Classes)")]
        M4[("Model 4: Lungs\n(yolov8n-cls\n2 Classes)")]
        M5[("Model 5: Chest\n(yolov8n-cls\n2 Classes)")]
    end

    subgraph PostProcessing ["Confidence Calibration & Triage Logic"]
        Softmax[Softmax Probability Vector & Top-1 Extraction]
        RiskLevel[Clinical Triage Classification: Routine | Priority | Urgent]
        Disclaimer[Statutory Educational & Research Disclaimer Engine]
    end

    UI --> Upload --> ModSelect --> Router
    Router -->|Retinal Fundus| PreEye --> M1
    Router -->|Cranial MRI| PreBrain --> M2
    Router -->|Dermatoscope| PreSkin --> M3
    Router -->|TB Radiograph| PreLungs --> M4
    Router -->|Pneumonia CXR| PreChest --> M5

    M1 & M2 & M3 & M4 & M5 --> Softmax --> RiskLevel --> Disclaimer --> Report
    Report --> UI
```

---

### 3. Detailed Dataset Specifications

| Healthcare Domain | Clinical Target | Source Dataset & Citation | Modality | Raw Size / Images | Class Breakdown | Evaluation Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Eyes** | Diabetic Retinopathy (DR) | **APTOS 2019 Blindness Detection** (Aravind Eye Hospital / Kaggle) | Color Fundus Photography | ~9.5 GB raw / 3,662 train images | **0**: No DR<br>**1**: Mild<br>**2**: Moderate<br>**3**: Severe<br>**4**: Proliferative DR | Quadratic Weighted Kappa & Multiclass Macro-F1 |
| **2. Brain** | Intracranial Tumor Classification | **Brain Tumor MRI Dataset** (Masoud Nickparvar / Figshare) | Axial, Coronal, Sagittal T1/T2/CE-MRI | ~250 MB / 7,023 images (5,712 train, 1,311 test) | **Glioma**<br>**Meningioma**<br>**Pituitary**<br>**No Tumor** | Class-wise Precision, Recall, and Confusion Matrix |
| **3. Skin** | Pigmented Skin Lesions / Skin Cancer | **HAM10000** (ViDIR Group, Med. Univ. of Vienna / Cliff Rosendahl) | Epiluminescence Dermatoscopy | ~2.6 GB / 10,015 images | **akiec** (Actinic Keratoses)<br>**bcc** (Basal Cell Carcinoma)<br>**bkl** (Benign Keratosis)<br>**df** (Dermatofibroma)<br>**mel** (Melanoma)<br>**nv** (Melanocytic Nevi)<br>**vasc** (Vascular Lesions) | Macro-averaged F1 and Melanoma Sensitivity |
| **4. Lungs** | Pulmonary Tuberculosis (TB) | **TB Chest X-ray Database** (Tawsifur Rahman et al., Qatar Univ.) | Posterior-Anterior (PA) Radiographs | ~663 MB / 4,200 images (3,500 Normal, 700 TB) | **Normal**<br>**Tuberculosis** | Sensitivity / Recall on TB-positive scans |
| **5. Chest** | Pediatric Bacterial/Viral Pneumonia | **Chest X-Ray Images (Pneumonia)** (Kermany et al., Cell 2018) | Pediatric Anterior-Posterior Radiographs | ~1.15 GB / 5,863 images (5,216 train, 624 test) | **Normal**<br>**Pneumonia** | High Sensitivity to prevent false-negative discharge |

---

### 4. Deep Learning Model Selection: YOLOv8-cls

#### Architectural Rationale
Ultralytics YOLOv8 introduces an anchor-free, highly optimized deep convolutional backbone suitable for computer vision tasks:
1. **Backbone**: Modified CSPDarknet53 utilizing **C2f** (Cross-Stage Partial with 2 Convolutions) modules, which combine high-level semantic representation with low-level gradient shortcuts without parameter inflation.
2. **Feature Aggregation**: Spatial Pyramid Pooling Fast (**SPPF**) layer aggregates multiscale receptive field context ($5 \times 5, 9 \times 9, 13 \times 13$) into fixed-size latent embeddings.
3. **Classification Head**: Decoupled head replacing detection bounding-box regressors with Global Average Pooling (GAP) followed by a linear projection layer directly into the $K$ classes of each medical domain.
4. **Model Variant Chosen (`yolov8n-cls`)**:
   - **Parameter Count**: ~1.45 Million parameters.
   - **FLOPs**: ~3.3 GFLOPs at $224 \times 224$ resolution.
   - **Disk Footprint**: ~5.0 MB per checkpoint file (`.pt`).
   - **Inference Speed**: ~1.5 ms on Nvidia T4 GPU; ~15-25 ms on standard Intel/AMD quad-core laptop CPUs.
   - **Edge Viability**: Enables deployment on sub-$100 micro-workstations or battery-powered mobile clinic laptops without requiring internet or cloud GPU resources.

---

### 5. Data Governance, Integrity & Partitioning Rules
1. **No Monolithic Mixing**: Eye, Brain, Skin, Lung, and Chest datasets must reside in independent directory structures and train independent `.pt` checkpoints.
2. **Patient-Level Leakage Prevention**:
   - In **HAM10000**, multiple images often originate from the same `lesion_id`. Splits must group by `lesion_id` to guarantee that no patient lesion appears in both train and validation/test folds.
3. **Sacred Test Splits**:
   - For Pneumonia and Brain Tumor datasets with official test splits, the test sets remain untouched until final evaluation.
   - For Chest X-ray (Pneumonia), the provided validation set has only 16 images; an 80/20 stratified split is extracted from the 5,216 training set for true validation, preserving the 624 test images.
4. **Subset Scaling for Resource Constraints**:
   - For student and rapid-prototyping environments on Colab T4 (free tier with 15 GB disk / 12 GB RAM), automated scripts will support an exact stratified 30% subset mode while ensuring reproducible random seeds (`seed=42`).
