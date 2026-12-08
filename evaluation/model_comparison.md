# Multi-Disease YOLOv8 Model Comparison & Benchmark Results

| Healthcare Category | Target Disease | Classes | Test Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Latency (ms) | Model Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BRAIN** | Brain Tumor MRI | 4 | 1600 | **87.06%** | 0.8750 | 0.8706 | **0.8708** | 3.94 ms | 2.83 MB |
| **EYE** | Diabetic Retinopathy | 5 | 550 | **68.73%** | 0.3572 | 0.4200 | **0.3742** | 4.17 ms | 2.83 MB |
| **LUNGS** | Tuberculosis CXR | 2 | 630 | **92.70%** | 0.9597 | 0.7810 | **0.8388** | 6.34 ms | 2.83 MB |
| **CHEST** | Pediatric Pneumonia CXR | 2 | 624 | **89.42%** | 0.8867 | 0.8880 | **0.8874** | 7.56 ms | 2.83 MB |
| **SKIN** | HAM10000 Skin Lesions | 7 | 2014 | **74.63%** | 0.5861 | 0.3021 | **0.3224** | 6.03 ms | 2.84 MB |
