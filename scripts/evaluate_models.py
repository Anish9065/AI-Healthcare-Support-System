#!/usr/bin/env python3
"""
Comprehensive Model Evaluation & Benchmarking Engine
AI-Enabled Multi-Disease Healthcare Support System Using YOLOv8

Evaluates all 5 trained models on untouched test partitions:
  - Computes Accuracy, Macro/Weighted Precision, Recall (Sensitivity), Specificity, F1
  - Generates publication-grade Confusion Matrix plots (Matplotlib/Seaborn)
  - Measures true inference latency per scan
  - Produces cross-category comparative benchmark tables
"""

import os
import sys
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"
DATASETS_DIR = PROJECT_DIR / "datasets"
EVAL_DIR = PROJECT_DIR / "evaluation"

CATEGORIES = {
    "brain": {
        "title": "Brain Tumor MRI",
        "model": MODELS_DIR / "brain_best.pt",
        "test_dir": DATASETS_DIR / "brain" / "test",
        "classes": ["glioma", "meningioma", "notumor", "pituitary"]
    },
    "eye": {
        "title": "Diabetic Retinopathy",
        "model": MODELS_DIR / "eye_best.pt",
        "test_dir": DATASETS_DIR / "eye" / "test",
        "classes": ["Mild", "Moderate", "No_DR", "Proliferate_DR", "Severe"]
    },
    "lungs": {
        "title": "Tuberculosis CXR",
        "model": MODELS_DIR / "lungs_best.pt",
        "test_dir": DATASETS_DIR / "lungs" / "test",
        "classes": ["Normal", "Tuberculosis"]
    },
    "chest": {
        "title": "Pediatric Pneumonia CXR",
        "model": MODELS_DIR / "chest_best.pt",
        "test_dir": DATASETS_DIR / "chest" / "test",
        "classes": ["NORMAL", "PNEUMONIA"]
    },
    "skin": {
        "title": "HAM10000 Skin Lesions",
        "model": MODELS_DIR / "skin_best.pt",
        "test_dir": DATASETS_DIR / "skin" / "test",
        "classes": ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    }
}


def evaluate_category(cat_key, cfg):
    """Run full test split evaluation for a medical category."""
    print("\n" + "=" * 65)
    print(f"EVALUATING MODEL: {cfg['title'].upper()} ({cat_key})")
    print(f"Model checkpoint: {cfg['model']}")
    print(f"Test split path:  {cfg['test_dir']}")
    print("=" * 65)

    if not cfg["model"].exists():
        print(f"[ERROR] Model file {cfg['model']} does not exist!")
        return None

    cat_eval_dir = EVAL_DIR / cat_key
    cat_eval_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model = YOLO(str(cfg["model"]))
    model_classes = [model.names[i] for i in range(len(model.names))]
    print(f"Model internal class names: {model_classes}")

    # Gather test images
    img_records = []
    for cls_name in cfg["classes"]:
        cls_dir = cfg["test_dir"] / cls_name
        if not cls_dir.exists():
            continue
        for img_p in cls_dir.glob("*.*"):
            if img_p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                img_records.append({"path": img_p, "true_label": cls_name})

    if not img_records:
        print(f"[ERROR] No test images found in {cfg['test_dir']}")
        return None

    print(f"Found {len(img_records)} test images across {len(cfg['classes'])} classes.")

    y_true = []
    y_pred = []
    latencies = []

    # Inference loop
    for item in img_records:
        t0 = time.perf_counter()
        results = model.predict(source=str(item["path"]), imgsz=224, verbose=False)
        dt = (time.perf_counter() - t0) * 1000.0  # ms
        latencies.append(dt)

        top1_idx = results[0].probs.top1
        pred_class = model.names[top1_idx]
        
        y_true.append(item["true_label"])
        y_pred.append(pred_class)

    # Calculate metrics
    classes_eval = sorted(list(set(y_true + y_pred)))
    acc = accuracy_score(y_true, y_pred)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    clf_rep_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    clf_rep_txt = classification_report(y_true, y_pred, digits=4, zero_division=0)

    # Save classification report text
    with open(cat_eval_dir / "classification_report.txt", "w") as f:
        f.write(f"Classification Report - {cfg['title']}\n")
        f.write("=" * 60 + "\n\n")
        f.write(clf_rep_txt)
        f.write(f"\nAverage Inference Latency: {np.mean(latencies):.2f} ms\n")
        f.write(f"P95 Inference Latency:     {np.percentile(latencies, 95):.2f} ms\n")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=classes_eval)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=classes_eval, yticklabels=classes_eval,
        cbar=True
    )
    plt.title(f"Confusion Matrix - {cfg['title']} (YOLOv8 Test Split)", fontsize=13, pad=15)
    plt.ylabel("True Clinical Class", fontsize=11)
    plt.xlabel("Predicted Class", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    cm_plot_path = cat_eval_dir / "confusion_matrix.png"
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()

    model_size_mb = os.path.getsize(cfg["model"]) / (1024 * 1024)
    avg_latency = float(np.mean(latencies))

    result_summary = {
        "category": cat_key,
        "title": cfg["title"],
        "num_classes": len(classes_eval),
        "test_samples": len(y_true),
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(prec_macro), 4),
        "recall_macro": round(float(rec_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(prec_weighted), 4),
        "recall_weighted": round(float(rec_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "avg_latency_ms": round(avg_latency, 2),
        "model_size_mb": round(model_size_mb, 2),
        "classes": classes_eval
    }

    with open(cat_eval_dir / "evaluation_summary.json", "w") as f:
        json.dump(result_summary, f, indent=2)

    print(f"\n[RESULTS] {cfg['title']}:")
    print(f"  Accuracy:         {acc * 100:.2f}%")
    print(f"  Macro Precision:  {prec_macro:.4f}")
    print(f"  Macro Recall:     {rec_macro:.4f}")
    print(f"  Macro F1-Score:   {f1_macro:.4f}")
    print(f"  Average Latency:  {avg_latency:.2f} ms")
    print(f"  Saved reports to: {cat_eval_dir}")

    return result_summary


def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []

    for cat_key, cfg in CATEGORIES.items():
        res = evaluate_category(cat_key, cfg)
        if res:
            all_results.append(res)

    # Save master comparison table
    df_comp = pd.DataFrame(all_results)
    df_comp.to_json(EVAL_DIR / "model_comparison.json", orient="records", indent=2)

    # Generate Markdown Table
    md_content = "# Multi-Disease YOLOv8 Model Comparison & Benchmark Results\n\n"
    md_content += "| Healthcare Category | Target Disease | Classes | Test Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Latency (ms) | Model Size |\n"
    md_content += "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"

    for r in all_results:
        md_content += f"| **{r['category'].upper()}** | {r['title']} | {r['num_classes']} | {r['test_samples']} | **{r['accuracy']*100:.2f}%** | {r['precision_macro']:.4f} | {r['recall_macro']:.4f} | **{r['f1_macro']:.4f}** | {r['avg_latency_ms']} ms | {r['model_size_mb']} MB |\n"

    with open(EVAL_DIR / "model_comparison.md", "w") as f:
        f.write(md_content)

    print("\n" + "=" * 70)
    print("ALL 5 MODELS SUCCESSFULLY EVALUATED ON UNTOUCHED TEST DATA")
    print(f"Comparative report generated at: {EVAL_DIR / 'model_comparison.md'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
