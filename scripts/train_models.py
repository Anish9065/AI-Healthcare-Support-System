#!/usr/bin/env python3
"""
YOLOv8 Two-Stage Transfer Learning and Fine-Tuning Pipeline
AI-Enabled Multi-Disease Healthcare Support System Using YOLOv8

This script implements rigorous two-stage transfer learning:
  - Stage 1: Feature Extraction Frozen (Backbone layers 0-8 frozen, classification head trained).
             Learning rate: lr0 = 0.001, patience = 5.
  - Stage 2: Full Fine-Tuning (All layers unfrozen, end-to-end subtle feature adaptation).
             Learning rate: lr0 = 0.0001, patience = 10.
"""

import os
import sys
import shutil
import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent.parent
BASE_DATA_DIR = PROJECT_DIR / "datasets"
MODELS_DIR = PROJECT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = ["brain", "eye", "lungs", "chest", "skin"]


def get_optimal_device():
    """Detect available accelerator: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return 0
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_category(category, base_model_path, epochs_s1=10, epochs_s2=20, batch_size=32, imgsz=224, device=None):
    """
    Execute two-stage training for a specific healthcare category.
    """
    if device is None:
        device = get_optimal_device()
        
    data_dir = BASE_DATA_DIR / category
    if not (data_dir / "train").exists():
        print(f"[ERROR] Processed data not found at {data_dir}. Run preprocess_and_split.py first!")
        return None

    print("\n" + "=" * 70)
    print(f"STARTING TWO-STAGE YOLOv8 TRAINING FOR: {category.upper()}")
    print(f"  Data Directory: {data_dir}")
    print(f"  Device: {device} | Image Size: {imgsz}x{imgsz} | Batch Size: {batch_size}")
    print("=" * 70)

    # -------------------------------------------------------------
    # STAGE 1: Initial Transfer Learning (Classification Head Only)
    # -------------------------------------------------------------
    print(f"\n[STAGE 1] Feature Extractor Frozen (Backbone freeze=9, lr0=0.001)")
    print(f"Loading pretrained weights from: {base_model_path}")
    model_s1 = YOLO(str(base_model_path))

    project_name = f"runs_{category}"
    results_s1 = model_s1.train(
        data=str(data_dir),
        epochs=epochs_s1,
        imgsz=imgsz,
        batch=batch_size,
        lr0=0.001,
        lrf=0.01,
        freeze=9,           # Freezes layers 0-8 (backbone), trains layer 9 (head)
        patience=5,
        device=device,
        project=project_name,
        name="stage1_head",
        exist_ok=True,
        verbose=True
    )

    stage1_best = Path(project_name) / "stage1_head" / "weights" / "best.pt"
    if not stage1_best.exists():
        stage1_best = Path(results_s1.save_dir) / "weights" / "best.pt"
    print(f"[OK] Stage 1 finished. Best checkpoint: {stage1_best}")

    # -------------------------------------------------------------
    # STAGE 2: Deep Fine-Tuning (Full Network Adaptation)
    # -------------------------------------------------------------
    print(f"\n[STAGE 2] Full Network Fine-Tuning (Unfrozen, lr0=0.0001)")
    print(f"Loading best Stage 1 weights: {stage1_best}")
    model_s2 = YOLO(str(stage1_best))

    results_s2 = model_s2.train(
        data=str(data_dir),
        epochs=epochs_s2,
        imgsz=imgsz,
        batch=batch_size,
        lr0=0.0001,         # 10x smaller learning rate to prevent catastrophic forgetting
        lrf=0.01,
        freeze=0,           # All layers trainable
        patience=10,
        device=device,
        project=project_name,
        name="stage2_finetune",
        exist_ok=True,
        verbose=True
    )

    stage2_best = Path(project_name) / "stage2_finetune" / "weights" / "best.pt"
    if not stage2_best.exists():
        stage2_best = Path(results_s2.save_dir) / "weights" / "best.pt"

    # Save to models/ directory
    final_dest = MODELS_DIR / f"{category}_best.pt"
    shutil.copy2(stage2_best, final_dest)
    print(f"\n[SUCCESS] Final fine-tuned model saved to: {final_dest}")
    return final_dest


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 classification models with two-stage transfer learning.")
    parser.add_argument("--category", choices=["all", "brain", "eye", "lungs", "chest", "skin"], default="brain",
                        help="Medical category to train (default: brain)")
    parser.add_argument("--epochs_s1", type=int, default=5, help="Stage 1 head epochs (default: 5)")
    parser.add_argument("--epochs_s2", type=int, default=10, help="Stage 2 fine-tuning epochs (default: 10)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--imgsz", type=int, default=224, help="Input image dimension (default: 224)")
    parser.add_argument("--device", type=str, default=None, help="Device (0 for GPU, cpu, or mps)")
    args = parser.parse_args()

    base_model = MODELS_DIR / "yolov8n-cls.pt"
    if not base_model.exists():
        base_model = Path("yolov8n-cls.pt")

    cats_to_train = CATEGORIES if args.category == "all" else [args.category]
    for cat in cats_to_train:
        train_category(
            category=cat,
            base_model_path=base_model,
            epochs_s1=args.epochs_s1,
            epochs_s2=args.epochs_s2,
            batch_size=args.batch,
            imgsz=args.imgsz,
            device=args.device
        )


if __name__ == "__main__":
    main()
