import json
from pathlib import Path

notebooks_dir = Path("AI_Healthcare_System/notebooks")
notebooks_dir.mkdir(parents=True, exist_ok=True)

configs = [
    {
        "cat": "brain",
        "title": "Brain Tumor MRI Classification Using YOLOv8",
        "file": "04_train_brain_yolov8.ipynb",
        "classes": ["glioma", "meningioma", "notumor", "pituitary"],
        "dataset_name": "Brain Tumor MRI Dataset (7,200 images)"
    },
    {
        "cat": "eye",
        "title": "Diabetic Retinopathy Detection Using YOLOv8",
        "file": "03_train_eye_yolov8.ipynb",
        "classes": ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"],
        "dataset_name": "APTOS 2019 Blindness Detection (3,662 images)"
    },
    {
        "cat": "lungs",
        "title": "Tuberculosis Detection Using YOLOv8",
        "file": "06_train_lungs_yolov8.ipynb",
        "classes": ["Normal", "Tuberculosis"],
        "dataset_name": "TB Chest Radiography Database (4,200 images)"
    },
    {
        "cat": "chest",
        "title": "Pediatric Pneumonia Detection Using YOLOv8",
        "file": "07_train_chest_yolov8.ipynb",
        "classes": ["NORMAL", "PNEUMONIA"],
        "dataset_name": "Chest X-Ray Images (Pneumonia) (5,856 images)"
    },
    {
        "cat": "skin",
        "title": "Skin Lesion Classification Using YOLOv8 (HAM10000)",
        "file": "05_train_skin_yolov8.ipynb",
        "classes": ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
        "dataset_name": "HAM10000 Dataset (10,015 images, grouped by lesion_id)"
    }
]

for cfg in configs:
    cat = cfg["cat"]
    title = cfg["title"]
    classes_str = ", ".join(cfg["classes"])
    num_classes = len(cfg["classes"])
    dataset_name = cfg["dataset_name"]

    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# " + title + "\n",
                    "## AI-Enabled Multi-Disease Healthcare Screening System\n",
                    "\n",
                    "**Category:** " + cat.upper() + "\n",
                    "**Dataset:** " + dataset_name + "\n",
                    "**Classes (" + str(num_classes) + "):** " + classes_str + "\n",
                    "**Architecture:** Ultralytics YOLOv8 Classification (`yolov8n-cls`)\n",
                    "**Methodology:** Two-Stage Transfer Learning (Backbone Freeze -> Full Network Fine-Tuning)"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Step 1: Install Dependencies and Verify Hardware Accelerator"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Check GPU\n",
                    "!nvidia-smi\n",
                    "\n",
                    "# Install Ultralytics and dependencies\n",
                    "!pip install -q ultralytics scikit-learn seaborn matplotlib\n",
                    "\n",
                    "import os\n",
                    "from pathlib import Path\n",
                    "from ultralytics import YOLO\n",
                    "import matplotlib.pyplot as plt"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Step 2: Define Dataset Paths & Class Information"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "DATA_DIR = Path('/content/AI_Healthcare_System/datasets/" + cat + "')\n",
                    "assert (DATA_DIR / 'train').exists(), f'Training directory not found at {DATA_DIR}/train'\n",
                    "print(f'Verified dataset path: {DATA_DIR}')\n",
                    "print(f'Classes: {sorted([p.name for p in (DATA_DIR / \"train\").iterdir() if p.is_dir()])}')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Step 3: Stage 1 - Initial Transfer Learning (Classification Head Only)\n",
                    "In Stage 1, we freeze the pretrained feature extraction backbone (`freeze=9`, layers 0-8) and train only the newly initialized classification head for 15 epochs with learning rate `lr0=0.001`."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Load pretrained ImageNet YOLOv8-cls\n",
                    "model_stage1 = YOLO('yolov8n-cls.pt')\n",
                    "\n",
                    "results_s1 = model_stage1.train(\n",
                    "    data=str(DATA_DIR),\n",
                    "    epochs=15,\n",
                    "    imgsz=224,\n",
                    "    batch=32,\n",
                    "    lr0=0.001,\n",
                    "    freeze=9,  # Freeze backbone feature extractor\n",
                    "    patience=5,\n",
                    "    device=0,\n",
                    "    project='runs_" + cat + "',\n",
                    "    name='stage1_head',\n",
                    "    exist_ok=True\n",
                    ")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Step 4: Stage 2 - Full Network Fine-Tuning\n",
                    "In Stage 2, we load the best checkpoint from Stage 1, unfreeze all layers (`freeze=0`), and train end-to-end with a 10x smaller learning rate (`lr0=0.0001`) to subtly adapt high-level convolutional filters to medical domain features."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "stage1_best_path = Path('runs_" + cat + "/stage1_head/weights/best.pt')\n",
                    "model_stage2 = YOLO(str(stage1_best_path))\n",
                    "\n",
                    "results_s2 = model_stage2.train(\n",
                    "    data=str(DATA_DIR),\n",
                    "    epochs=35,\n",
                    "    imgsz=224,\n",
                    "    batch=32,\n",
                    "    lr0=0.0001,  # 10x lower learning rate to preserve learned visual representations\n",
                    "    freeze=0,   # Unfreeze all layers\n",
                    "    patience=10,\n",
                    "    device=0,\n",
                    "    project='runs_" + cat + "',\n",
                    "    name='stage2_finetune',\n",
                    "    exist_ok=True\n",
                    ")\n",
                    "\n",
                    "# Copy best weights to final models directory\n",
                    "!mkdir -p /content/AI_Healthcare_System/models\n",
                    "!cp runs_" + cat + "/stage2_finetune/weights/best.pt /content/AI_Healthcare_System/models/" + cat + "_best.pt\n",
                    "print(f'Best model saved to /content/AI_Healthcare_System/models/" + cat + "_best.pt')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Step 5: Independent Evaluation on Test Split\n",
                    "We evaluate the fine-tuned model on the untouched test partition to compute top-1 accuracy and loss."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "final_model = YOLO('/content/AI_Healthcare_System/models/" + cat + "_best.pt')\n",
                    "metrics = final_model.val(data=str(DATA_DIR), split='test')\n",
                    "print(f'Test Top-1 Accuracy: {metrics.top1:.4f}')\n",
                    "print(f'Test Top-5 Accuracy: {metrics.top5:.4f}')"
                ]
            }
        ],
        "metadata": {
            "language_info": {"name": "python"}
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    out_path = notebooks_dir / cfg["file"]
    with open(out_path, "w") as f:
        json.dump(nb, f, indent=2)
    print("Created notebook:", out_path)
