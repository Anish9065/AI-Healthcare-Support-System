#!/usr/bin/env python3
"""
Automated Kaggle Dataset Downloader and Extractor
AI-Enabled Multi-Disease Healthcare Support System Using YOLOv8

This script downloads and extracts public datasets across all 5 clinical categories:
  1. Eye   - APTOS 2019 Diabetic Retinopathy (Gaussian 224x224 / 5 classes)
  2. Brain - Brain Tumor MRI Dataset (4 classes: Glioma, Meningioma, Pituitary, No Tumor)
  3. Skin  - HAM10000 Skin Cancer Dataset (7 classes)
  4. Lungs - Tuberculosis (TB) Chest X-ray Database (2 classes: Normal, TB)
  5. Chest - Chest X-Ray Images (Pneumonia) (2 classes: Normal, Pneumonia)
"""

import os
import sys
import zipfile
import argparse
from pathlib import Path

# Resolve base project directory
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
WORKSPACE_KAGGLE = PROJECT_DIR / ".kaggle"

# Set Kaggle config dir if present in workspace
if WORKSPACE_KAGGLE.exists() and (WORKSPACE_KAGGLE / "kaggle.json").exists():
    os.environ["KAGGLE_CONFIG_DIR"] = str(WORKSPACE_KAGGLE)

DATASET_CONFIG = {
    "brain": {
        "name": "Brain Tumor MRI Dataset",
        "type": "dataset",
        "id": "masoudnickparvar/brain-tumor-mri-dataset",
        "raw_dir": str(PROJECT_DIR / "datasets" / "brain" / "raw"),
        "notes": "4 classes: Glioma, Meningioma, Pituitary, No Tumor"
    },
    "eye": {
        "name": "APTOS 2019 Diabetic Retinopathy (224x224)",
        "type": "dataset",
        "id": "sovitrath/diabetic-retinopathy-224x224-gaussian-filtered",
        "raw_dir": str(PROJECT_DIR / "datasets" / "eye" / "raw"),
        "notes": "5 classes: No_DR, Mild, Moderate, Severe, Proliferate_DR"
    },
    "lungs": {
        "name": "Tuberculosis (TB) Chest X-ray Database",
        "type": "dataset",
        "id": "tawsifurrahman/tuberculosis-tb-chest-xray-dataset",
        "raw_dir": str(PROJECT_DIR / "datasets" / "lungs" / "raw"),
        "notes": "2 classes: Normal, Tuberculosis"
    },
    "chest": {
        "name": "Chest X-Ray Images (Pneumonia)",
        "type": "dataset",
        "id": "paultimothymooney/chest-xray-pneumonia",
        "raw_dir": str(PROJECT_DIR / "datasets" / "chest" / "raw"),
        "notes": "2 classes: Normal, Pneumonia"
    },
    "skin": {
        "name": "HAM10000 Skin Cancer MNIST",
        "type": "dataset",
        "id": "kmader/skin-cancer-mnist-ham10000",
        "raw_dir": str(PROJECT_DIR / "datasets" / "skin" / "raw"),
        "notes": "7 classes with metadata CSV and image parts 1 & 2"
    }
}


def get_authenticated_api():
    """Authenticate and return KaggleApi instance"""
    try:
        import kaggle
        api = kaggle.KaggleApi()
        api.authenticate()
        return api
    except Exception as e:
        print(f"[ERROR] Failed to authenticate with Kaggle: {e}")
        return None


def download_and_extract(api, cat_key, cfg):
    """Download and extract a dataset using Kaggle Python API"""
    target_path = Path(cfg["raw_dir"])
    target_path.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 60)
    print(f"--> Category: {cfg['name']} [{cat_key}]")
    print(f"    Dataset ID: {cfg['id']}")
    print(f"    Destination: {target_path}")
    print("=" * 60)
    
    try:
        print(f"[*] Downloading and extracting {cfg['id']} ... (this may take a few minutes)")
        api.dataset_download_files(cfg["id"], path=str(target_path), unzip=True, quiet=False)
        print(f"[OK] Download and extraction complete for {cat_key}!")
        
        # Check for nested zips (e.g., HAM10000 part 1 and 2)
        nested_zips = list(target_path.glob("*.zip"))
        for nz in nested_zips:
            print(f"    Extracting nested archive: {nz.name} ...")
            with zipfile.ZipFile(nz, 'r') as zf:
                zf.extractall(target_path)
            print(f"    [OK] Extracted {nz.name}")
            
        verify_category(target_path, cat_key)
        return True
    except Exception as e:
        print(f"[FAIL] Download failed for {cat_key}: {e}")
        return False


def verify_category(target_path, cat_key):
    """Count files and images in directory"""
    img_exts = {".jpg", ".jpeg", ".png"}
    all_files = list(target_path.rglob("*"))
    images = [f for f in all_files if f.suffix.lower() in img_exts]
    print(f"[Verification] {cat_key.upper()}:")
    print(f"  - Total files: {len(all_files)}")
    print(f"  - Total images: {len(images)}")


def main():
    parser = argparse.ArgumentParser(description="Download medical imaging datasets for Multi-Disease YOLOv8.")
    parser.add_argument("--category", choices=["all", "brain", "eye", "lungs", "chest", "skin"], default="all",
                        help="Which dataset to download (default: all)")
    args = parser.parse_args()
    
    api = get_authenticated_api()
    if not api:
        sys.exit(1)
        
    categories = list(DATASET_CONFIG.keys()) if args.category == "all" else [args.category]
    print(f"Authenticated as Kaggle user: {api.get_config_value('username') or 'authenticated'}")
    print(f"Categories to download: {categories}")
    
    success_count = 0
    for cat in categories:
        cfg = DATASET_CONFIG[cat]
        if download_and_extract(api, cat, cfg):
            success_count += 1
            
    print("\n" + "#" * 60)
    print(f"DOWNLOAD SUMMARY: {success_count} / {len(categories)} categories downloaded successfully.")
    print("#" * 60)


if __name__ == "__main__":
    main()
