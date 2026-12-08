# Phase 2: Complete Dataset Acquisition Guide
## AI-Enabled Multi-Disease Healthcare Support System Using YOLOv8

This guide provides step-by-step instructions for downloading and extracting all 5 medical imaging datasets from Kaggle to your local machine or Google Colab environment.

---

### 1. Kaggle API Authentication Setup

Kaggle requires an authenticated API key (`kaggle.json`) to programmatically download datasets.

#### Step 1.1: Generate Your Kaggle API Token
1. Open your browser and navigate to [https://www.kaggle.com](https://www.kaggle.com).
2. Log into your Kaggle account.
3. Click on your profile picture in the top-right corner and select **Settings**.
4. Scroll down to the **API** section.
5. Click **Create New Token**.
6. A file named `kaggle.json` containing your username and key will automatically download:
   ```json
   {"username":"YOUR_KAGGLE_USERNAME","key":"YOUR_KAGGLE_KEY"}
   ```

#### Step 1.2: Place Credentials Securely

**On macOS / Linux / Google Colab:**
```bash
mkdir -p ~/.kaggle
cp /path/to/downloaded/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

**On Windows (PowerShell):**
```powershell
New-Item -ItemType Directory -Force -Path "$HOME\.kaggle"
Copy-Item "C:\path\to\kaggle.json" "$HOME\.kaggle\kaggle.json"
```

---

### 2. Mandatory Step for Dataset 1 (APTOS 2019 Blindness Detection)

Because APTOS 2019 is a **Kaggle Competition Dataset**, the Kaggle API will return a `403 Forbidden` error unless you accept the competition rules:

1. Visit: [https://www.kaggle.com/c/aptos2019-blindness-detection/rules](https://www.kaggle.com/c/aptos2019-blindness-detection/rules)
2. Log in with the same Kaggle account as your API key.
3. Click **I Understand and Accept** at the bottom of the page.

---

### 3. Individual Kaggle CLI Download Commands

If you prefer to download individual datasets manually, execute the corresponding command below from the project root:

#### 1. Eye: Diabetic Retinopathy (APTOS 2019)
```bash
mkdir -p AI_Healthcare_System/datasets/eye/raw
kaggle competitions download -c aptos2019-blindness-detection -p AI_Healthcare_System/datasets/eye/raw/
unzip -q AI_Healthcare_System/datasets/eye/raw/train_images.zip -d AI_Healthcare_System/datasets/eye/raw/train_images/
```

#### 2. Brain: Brain Tumor MRI Dataset
```bash
mkdir -p AI_Healthcare_System/datasets/brain/raw
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p AI_Healthcare_System/datasets/brain/raw/ --unzip
```

#### 3. Skin: HAM10000 Skin Lesion Dataset
```bash
mkdir -p AI_Healthcare_System/datasets/skin/raw
kaggle datasets download -d kmader/skin-cancer-mnist-ham10000 -p AI_Healthcare_System/datasets/skin/raw/ --unzip
# Extract nested image archives
mkdir -p AI_Healthcare_System/datasets/skin/raw/all_images
unzip -q -o AI_Healthcare_System/datasets/skin/raw/HAM10000_images_part_1.zip -d AI_Healthcare_System/datasets/skin/raw/all_images/
unzip -q -o AI_Healthcare_System/datasets/skin/raw/HAM10000_images_part_2.zip -d AI_Healthcare_System/datasets/skin/raw/all_images/
```

#### 4. Lungs: Tuberculosis (TB) Chest X-ray Database
```bash
mkdir -p AI_Healthcare_System/datasets/lungs/raw
kaggle datasets download -d tawsifurrahman/tuberculosis-tb-chest-xray-dataset -p AI_Healthcare_System/datasets/lungs/raw/ --unzip
```

#### 5. Chest: Pneumonia Chest X-ray Dataset
```bash
mkdir -p AI_Healthcare_System/datasets/chest/raw
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p AI_Healthcare_System/datasets/chest/raw/ --unzip
```

---

### 4. Automated One-Command Python Script

We have provided a unified script `AI_Healthcare_System/scripts/download_datasets.py` that verifies your Kaggle token, downloads datasets, unzips archives, and validates image integrity:

```bash
# Download and extract all 5 datasets
python3 AI_Healthcare_System/scripts/download_datasets.py --category all

# Or download a specific category (e.g. brain or chest)
python3 AI_Healthcare_System/scripts/download_datasets.py --category brain
```

---

### 5. Google Colab Notebook Option

If running on Google Colab GPU (recommended for students):
1. Upload [01_download_all_datasets.ipynb](../notebooks/01_download_all_datasets.ipynb) to your Google Drive.
2. Open it in Google Colab and set Runtime to **T4 GPU** (`Runtime -> Change runtime type -> T4 GPU`).
3. Run Step 2 cell to interactively upload your `kaggle.json`.
4. The remaining cells will execute and populate `/content/AI_Healthcare_System/datasets/`.
