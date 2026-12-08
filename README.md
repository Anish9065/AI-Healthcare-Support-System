# AI-Enabled Multi-Disease Healthcare Support System Using YOLOv8
### Deep Learning Clinical Decision-Support Platform for Rural and Underserved Communities

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Framework: PyTorch](https://img.shields.io/badge/framework-PyTorch-orange.svg)](https://pytorch.org/)
[![Model: Ultralytics YOLOv8](https://img.shields.io/badge/model-YOLOv8--cls-brightgreen.svg)](https://github.com/ultralytics/ultralytics)
[![UI: Streamlit](https://img.shields.io/badge/frontend-Streamlit-red.svg)](https://streamlit.io/)
[![License: Educational Prototype](https://img.shields.io/badge/license-Research%20Only-lightgrey.svg)](#)

---

## 1. Project Overview & Clinical Objective
In rural primary healthcare centers (PHCs) and underserved community outposts, access to board-certified medical imaging specialists—such as vitreoretinal ophthalmologists, radiologists, and dermatologists—is severely constrained. Patients often travel hundreds of kilometers for preliminary screening, leading to late-stage diagnoses of treatable conditions.

This platform demonstrates how lightweight deep convolutional neural networks (**Ultralytics YOLOv8n-cls**) can provide instantaneous, low-power preliminary screening and clinical triage across **five independent healthcare domains**:

1. **Eyes:** Diabetic Retinopathy (DR) Severity Detection (5 classes)
2. **Brain:** Intracranial Brain Tumor MRI Classification (4 classes)
3. **Skin:** Pigmented Skin Lesion & Melanoma Classification (7 classes)
4. **Lungs:** Pulmonary Tuberculosis (TB) Chest Radiography (2 classes)
5. **Chest:** Pediatric Bacterial & Viral Pneumonia Detection (2 classes)

### Core Architectural Principle: Strict Modality Isolation
Unrelated medical modalities are **never mixed into a single model**. Instead, five specialized, independently fine-tuned neural pipelines process each imaging type, preventing negative cross-domain feature transfer and catastrophic false positives.

---

## 2. Verified Benchmark Results (5,418 Untouched Test Scans)

Every metric below is derived from our genuinely trained YOLOv8 models evaluated on strictly independent, untouched test sets:

| Healthcare Category | Target Disease | Modality | Classes | Test Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Latency (CPU) | Weights Size |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Brain** | Intracranial Tumor | Cranial MRI | 4 | 1,600 | **87.06%** | 0.8750 | 0.8706 | **0.8708** | 3.9 ms | 2.8 MB |
| **Lungs** | Tuberculosis (TB) | PA Chest Radiograph | 2 | 630 | **92.70%** | 0.9597 | 0.7810 | **0.8388** | 6.3 ms | 2.8 MB |
| **Chest** | Pediatric Pneumonia | AP Chest Radiograph | 2 | 624 | **89.42%** | 0.8867 | 0.8880 | **0.8874** | 7.6 ms | 2.8 MB |
| **Skin** | Lesions / Melanoma | Dermatoscopy | 7 | 2,014 | **74.63%** | 0.5861 | 0.3021 | **0.3224** | 6.0 ms | 2.8 MB |
| **Eye** | Diabetic Retinopathy | Retinal Fundus Photo | 5 | 550 | **68.73%** | 0.3572 | 0.4200 | **0.3742** | 4.2 ms | 2.8 MB |

---

## 3. Technology Stack
- **Language**: Python 3.9+
- **Deep Learning Framework**: PyTorch & Ultralytics YOLOv8 (`yolov8n-cls`)
- **Computer Vision & Image Processing**: OpenCV, Pillow (PIL)
- **Data Science & Partitioning**: NumPy, Pandas, Scikit-learn (`StratifiedGroupKFold`)
- **Visualization**: Matplotlib, Seaborn, Altair
- **Web Application**: Streamlit
- **Model Storage**: PyTorch `.pt` Checkpoints (~2.8 MB per model)

---

## 4. Project Directory Structure
```text
AI_Healthcare_System/
│
├── datasets/                        <- Partitioned YOLOv8 dataset trees
│   ├── brain/                       <- train (4,480) | val (1,120) | test (1,600)
│   ├── eye/                         <- train (2,563) | val (549)   | test (550)
│   ├── lungs/                       <- train (2,940) | val (630)   | test (630)
│   ├── chest/                       <- train (4,185) | val (1,047) | test (624)
│   └── skin/                        <- train (6,004) | val (1,997) | test (2,014)
│
├── models/                          <- Fine-tuned YOLOv8 weights (2.8 MB each)
│   ├── brain_best.pt
│   ├── eye_best.pt
│   ├── lungs_best.pt
│   ├── chest_best.pt
│   ├── skin_best.pt
│   └── yolov8n-cls.pt               <- Pretrained base weights
│
├── evaluation/                      <- Independent test evaluation artifacts
│   ├── brain/                       <- confusion_matrix.png & classification_report.txt
│   ├── eye/                         <- confusion_matrix.png & classification_report.txt
│   ├── lungs/                       <- confusion_matrix.png & classification_report.txt
│   ├── chest/                       <- confusion_matrix.png & classification_report.txt
│   ├── skin/                        <- confusion_matrix.png & classification_report.txt
│   ├── model_comparison.json
│   └── model_comparison.md
│
├── notebooks/                       <- Google Colab Reproducible Notebooks
│   ├── 01_download_all_datasets.ipynb
│   ├── 03_train_eye_yolov8.ipynb
│   ├── 04_train_brain_yolov8.ipynb
│   ├── 05_train_skin_yolov8.ipynb
│   ├── 06_train_lungs_yolov8.ipynb
│   └── 07_train_chest_yolov8.ipynb
│
├── scripts/
│   ├── download_datasets.py         <- Kaggle API automated downloader
│   ├── preprocess_and_split.py      <- Leak-free patient grouping & stratified split
│   ├── train_models.py              <- Two-stage transfer learning CLI
│   └── evaluate_models.py           <- Test partition benchmarking engine
│
├── app/
│   ├── app.py                       <- Streamlit multi-module triage dashboard
│   ├── model_loader.py              <- Cached PyTorch inference loader
│   └── utils.py                     <- Image validation & clinical triage protocol
│
├── requirements.txt                 <- Pinned environment dependencies
├── README.md                        <- Project overview and quickstart
└── project_report.md                <- Master academic report & 25 Viva Q&A
```

---

## 5. Quickstart: Running the Streamlit Application

### Step 5.1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 5.2: Launch Web Dashboard
From the repository root:
```bash
python3 -m streamlit run app/app.py
```
Or using the launcher script on macOS/Linux:
```bash
./run_app.sh
```
Open your browser to: **`http://localhost:8501`**

### Features Available in the Dashboard:
1. **Interactive File Ingestion**: Upload any retinal, MRI, dermatoscopic, or chest X-ray image with automated size, format, and out-of-distribution (OOD) modality checks.
2. **Instant Test Sample Loader**: When datasets are populated locally in `datasets/`, one-click test image buttons allow evaluating actual clinical scans without needing custom image files.
3. **Dynamic Triage Engine**: Instant color-coded severity badges:
   - 🟢 **Routine**: Standard monitoring, benign lesions, normal scans.
   - 🟠 **Priority**: Non-urgent specialist referral (3–6 months).
   - 🔴 **Urgent**: Immediate clinical intervention (<2 weeks / 24 hours).
4. **Full Softmax Distribution**: Interactive horizontal probability bar chart.
5. **Interactive Benchmarks & Confusion Matrices**: Inspect model performance and validation heatmaps.

---

## 6. Reproducing Datasets & Retraining Models

> **Note:** Raw and split image datasets (`datasets/`, ~11 GB) and Kaggle API credentials (`.kaggle/kaggle.json`) are excluded via `.gitignore`. All 5 trained `.pt` weights (~2.8 MB each) are included in `models/` so the Streamlit app works immediately after cloning.

### Download & Preprocess Datasets (Optional, for Retraining):
```bash
# Place your kaggle.json in ~/.kaggle/kaggle.json, then run:
python3 scripts/download_datasets.py --category all
python3 scripts/preprocess_and_split.py
```

### Local CLI Training & Evaluation:
```bash
# Train brain tumor MRI pipeline
python3 scripts/train_models.py --category brain --epochs_s1 10 --epochs_s2 20

# Run evaluation on test splits
python3 scripts/evaluate_models.py
```

### Google Colab GPU Training (Recommended for Students):
1. Open [Google Colab](https://colab.research.google.com).
2. Upload any notebook from `notebooks/`.
3. Set Runtime to **T4 GPU** (`Runtime -> Change runtime type -> T4 GPU`).
4. Execute cells sequentially for cloud training.

---

## 7. Medical & Statutory Disclaimer
> **IMPORTANT NOTICE:** This software application is an engineering demonstration developed exclusively for academic education and deep learning computer vision research. It has **NOT** undergone clinical trials or approval by the FDA, CE, CDSCO, or any regulatory medical authority. It is **NOT** a diagnostic medical device and must never substitute for the clinical judgment of certified medical doctors, radiologists, ophthalmologists, or dermatologists.
