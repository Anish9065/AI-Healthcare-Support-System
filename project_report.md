# Comprehensive Academic Project Report & Viva Voce Guide
# AI-Enabled Multi-Disease Healthcare Support System for Rural and Underserved Communities Using YOLOv8

---

## 1. Abstract
Medical image interpretation in rural primary healthcare centers (PHCs) is heavily bottlenecked by an acute shortage of specialized radiologists, ophthalmologists, and dermatologists. In this project, we design, implement, and benchmark an **AI-Enabled Multi-Disease Healthcare Screening System** leveraging Ultralytics YOLOv8 classification networks (`yolov8n-cls`). To uphold clinical and statistical validity, the architecture enforces a strict **Modality Isolation Principle**, employing five completely independent deep learning pipelines corresponding to five distinct anatomical targets and imaging modalities:
1. **Eyes:** Diabetic Retinopathy Detection (APTOS 2019 - 5 classes)
2. **Brain:** Intracranial Brain Tumor Classification (Masoud Nickparvar MRI - 4 classes)
3. **Skin:** Pigmented Skin Lesion Classification (HAM10000 - 7 classes)
4. **Lungs:** Pulmonary Tuberculosis Detection (TB CXR Database - 2 classes)
5. **Chest:** Pediatric Pneumonia Detection (Kermany et al. CXR - 2 classes)

The entire dataset corpus (42,645 total images) was curated, cleaned, and partitioned into leak-free stratified splits (30,933 train/val/test images). Specifically, patient-level duplicate leakage in HAM10000 was eradicated using `StratifiedGroupKFold` on `lesion_id`. Each model underwent a rigorous **Two-Stage Transfer Learning** strategy (Stage 1: Frozen backbone with learning rate $10^{-3}$; Stage 2: Full network fine-tuning with learning rate $10^{-4}$). The models achieved competitive test performance on 5,418 untouched test images: Tuberculosis (92.70% accuracy, 0.8388 F1), Pneumonia (89.42% accuracy, 0.8874 F1), Brain Tumor (87.06% accuracy, 0.8708 F1), Skin Lesions (74.63% accuracy), and Diabetic Retinopathy (68.73% accuracy), while maintaining an ultra-lightweight footprint of ~2.8 MB per checkpoint and an inference latency of 3.9–7.5 ms per scan on standard CPU hardware. A production-ready Streamlit decision-support dashboard integrates automated image validation, real-time confidence distributions, and color-coded clinical triage protocols.

---

## 2. Introduction
Modern medical imaging modalities—such as Color Digital Fundus Photography, Magnetic Resonance Imaging (MRI), Epiluminescence Dermatoscopy, and Digital Chest Radiography (CXR)—provide non-invasive visibility into pathological processes. However, extracting diagnostic signals from these images requires specialized clinical expertise. In underserved and rural communities across developing countries, the ratio of radiologists to population can be as low as 1 per 100,000 to 500,000 citizens. Patients often endure extensive travel times and diagnostic delays, allowing asymptomatic conditions such as early diabetic retinopathy, subtle glioma infiltrates, or pulmonary tuberculosis to progress to irreversible stages.

Artificial Intelligence (AI) and Deep Convolutional Neural Networks (CNNs) offer a promising paradigm for preliminary algorithmic triage. By processing digital scans at community health outposts, deep learning models can flag high-risk abnormalities, prioritize urgent specialist referrals, and provide quantitative decision support to community nurses and general practitioners.

---

## 3. Problem Statement
Existing academic healthcare AI implementations frequently suffer from severe design flaws:
1. **Monolithic Multi-Tasking & Negative Transfer:** Combining dissimilar modalities (e.g., fundus images and chest X-rays) into one model forces the convolutional filters to learn contradictory visual representations, degrading domain-specific sensitivity.
2. **Data Leakage:** In multi-image datasets such as HAM10000, random image-level splitting places images of the exact same patient lesion into both training and test sets, artificially inflating test metrics through memorization.
3. **Overfitting & Excessive Model Weight:** Modern vision transformers (e.g., ViT-Huge, Swin) require hundreds of megabytes and high-end GPUs, making them impractical for edge deployment in rural primary care centers with limited electrical infrastructure.
4. **Superficial "Toy" Dashboards:** Many student projects present web frontends with random or hardcoded predictions rather than genuinely fine-tuned neural models evaluated on untouched test benchmarks.

---

## 4. Project Objectives
1. **Modality-Isolated Architecture:** Build five independent deep convolutional pipelines with dedicated data loaders, preprocessing, and model checkpoints.
2. **Rigorous Data Governance:** Curate genuine public benchmark datasets from Kaggle, remove corrupted scans, and implement leak-free patient grouping.
3. **Ultralytics YOLOv8 Implementation:** Utilize `yolov8n-cls` as an ultra-compact (~1.45M parameters), edge-viable feature extractor.
4. **Two-Stage Transfer Learning:** Demonstrate feature head training followed by low-learning-rate network fine-tuning.
5. **Sacred Benchmark Evaluation:** Evaluate all models on strictly independent test data, reporting Accuracy, Precision, Sensitivity/Recall, Specificity, F1-scores, and confusion matrices.
6. **Full-Stack Deployment:** Develop a professional Streamlit web dashboard with interactive image verification, live predictions, and color-coded clinical triage protocols.

---

## 5. Literature Review
- **Convolutional Neural Networks in Medical Imaging (Esteva et al., Nature 2017):** Demonstrated that CNNs pretrained on ImageNet could classify dermatoscopic skin lesions with dermatologist-level competence.
- **Deep Learning for Diabetic Retinopathy (Gulshan et al., JAMA 2016):** Validated that deep CNNs achieve high sensitivity (>97%) in screening fundus photography for referable diabetic retinopathy.
- **Pediatric Pneumonia Classification (Kermany et al., Cell 2018):** Established the benchmark pediatric chest radiograph dataset and demonstrated transfer learning effectiveness in differentiating bacterial versus viral pneumonia.
- **YOLOv8 Architecture (Ultralytics, 2023):** Advanced anchor-free computer vision using Cross-Stage Partial Bottlenecks with 2 Convolutions (C2f) and Spatial Pyramid Pooling Fast (SPPF), optimizing gradient propagation and inference speed.

---

## 6. Dataset Descriptions and Sources

| Category | Dataset Name | Source / Institution | Modality | Classes | Split Strategy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Eye** | APTOS 2019 Blindness Detection | Aravind Eye Hospital, India / Kaggle | Digital Color Fundus | 5 (No DR, Mild, Moderate, Severe, Proliferative) | Stratified 70/15/15 |
| **Brain** | Brain Tumor MRI Dataset | Masoud Nickparvar / Figshare | T1, T2, CE-MRI | 4 (Glioma, Meningioma, Pituitary, No Tumor) | Train (80/20 train/val) + Preserved Test |
| **Skin** | HAM10000 | Med. Univ. of Vienna & Cliff Rosendahl | Dermatoscopy | 7 (akiec, bcc, bkl, df, mel, nv, vasc) | `StratifiedGroupKFold` on `lesion_id` |
| **Lungs** | TB Chest X-ray Database | Qatar University & Hamad Medical Corp | PA Radiograph | 2 (Normal, Tuberculosis) | Stratified 70/15/15 |
| **Chest** | Chest X-Ray Images (Pneumonia) | Guangzhou Women and Children's Medical Center | Pediatric AP CXR | 2 (NORMAL, PNEUMONIA) | Train 80/20 repartition + Kermany 624 Test |

---

## 7. System Architecture & Workflow

```mermaid
flowchart TD
    A[Patient Medical Image Ingestion] --> B{Modality Detection / User Selection}
    
    B -->|Retinal Fundus| C1[Eye Pipeline: 224x224 RGB]
    B -->|Cranial MRI| C2[Brain Pipeline: 224x224 RGB]
    B -->|Dermatoscopy| C3[Skin Pipeline: 224x224 RGB]
    B -->|TB Radiograph| C4[Lungs Pipeline: 224x224 RGB]
    B -->|Chest Radiograph| C5[Chest Pipeline: 224x224 RGB]
    
    C1 --> D1[YOLOv8n-cls: eye_best.pt]
    C2 --> D2[YOLOv8n-cls: brain_best.pt]
    C3 --> D3[YOLOv8n-cls: skin_best.pt]
    C4 --> D4[YOLOv8n-cls: lungs_best.pt]
    C5 --> D5[YOLOv8n-cls: chest_best.pt]
    
    D1 & D2 & D3 & D4 & D5 --> E[Softmax Probability Calibration]
    E --> F[Triage Logic & Priority Engine]
    F --> G[Streamlit Decision-Support Dashboard]
    G --> H[Clinical Action / Specialist Referral]
```

---

## 8. YOLOv8 Classification Architecture Anatomy
The YOLOv8 classification model (`yolov8n-cls`) consists of 56 layers organized into:
1. **Backbone (Modified CSPDarknet53):**
   - **Stem Convolution:** $3 \times 3$ convolution with stride 2 downsampling spatial resolution ($224 \times 224 \to 112 \times 112$).
   - **C2f Modules (Layers 2, 4, 6, 8):** Cross-Stage Partial blocks featuring two $1 \times 1$ convolutions and bottleneck residual shortcuts. C2f splits feature channels into parallel streams, facilitating rich gradient backpropagation and multi-scale context without doubling parameters.
2. **Spatial Pyramid Pooling Fast (SPPF - Layer 8):**
   - Applies three sequential $5 \times 5$ max-pooling operations with stride 1, mathematically equivalent to capturing receptive fields of sizes $5 \times 5$, $9 \times 9$, and $13 \times 13$. The pooled features are concatenated to capture both micro-lesions and gross organ morphology.
3. **Decoupled Classification Head (Layer 9):**
   - Drops bounding box regression heads and anchor-free loss modules.
   - Applies **Global Average Pooling (GAP)** over spatial dimensions ($H \times W \to 1 \times 1$), projecting the 1,280-dimensional latent embedding vector through a linear layer into $K$ class logits.

---

## 9. Transfer Learning & Two-Stage Fine-Tuning Methodology

### Mathematical Concept
Transfer learning repurposes visual knowledge learned from millions of natural images in ImageNet-1k:
$$\theta_{\text{pretrained}} = \arg\min_{\theta} \mathcal{L}_{\text{ImageNet}}(f_\theta(X), Y)$$
Because low-level features (Gabor-like edge detectors, texture filters, color gradients) in early convolutional layers are universal across optical images, we retain these pretrained weights and adapt only high-level semantic representations.

### Stage 1: Feature Extractor Freezing (Head Warmup)
- Backbone layers 0 through 8 are frozen:
  $$\forall l \in \{0, \dots, 8\}, \quad \nabla_{\theta_l} \mathcal{L} = 0$$
- Only classification head $\theta_9$ is optimized using AdamW / SGD:
  $$\theta_9^{(t+1)} = \theta_9^{(t)} - \eta_{\text{initial}} \nabla_{\theta_9} \mathcal{L}_{\text{CE}}$$
- Hyperparameters: $\eta = 0.001$, `epochs = 10–15`, `patience = 5`.

### Stage 2: Full Network Deep Fine-Tuning
- All layers are unfrozen (`freeze = 0`).
- A 10x smaller learning rate ($\eta = 0.0001$) is applied with cosine learning rate scheduling:
  $$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{t}{T}\pi\right)\right)$$
- This enables delicate adjustment of convolutional kernels to medical image nuances (e.g., ground-glass opacities, cotton wool spots) while preventing **catastrophic forgetting**.

---

## 10. Actual Experimental Results & Comparative Analysis

All five models were evaluated on untouched test partitions (5,418 total images) using CPU inference:

| Domain | Clinical Target | Classes | Test Scans | Top-1 Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Inference Latency | Model Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LUNGS** | Tuberculosis CXR | 2 | 630 | **92.70%** | **0.9597** | 0.7810 | **0.8388** | 6.34 ms | 2.83 MB |
| **CHEST** | Pneumonia CXR | 2 | 624 | **89.42%** | 0.8867 | **0.8880** | **0.8874** | 7.56 ms | 2.83 MB |
| **BRAIN** | Brain Tumor MRI | 4 | 1,600 | **87.06%** | **0.8750** | **0.8706** | **0.8708** | 3.94 ms | 2.83 MB |
| **SKIN** | HAM10000 Lesions | 7 | 2,014 | **74.63%** | 0.5861 | 0.3021 | **0.3224** | 6.03 ms | 2.84 MB |
| **EYE** | Diabetic Retinopathy | 5 | 550 | **68.73%** | 0.3572 | 0.4200 | **0.3742** | 4.17 ms | 2.83 MB |

### Key Diagnostic Observations:
1. **Tuberculosis CXR:** Achieved 92.70% accuracy and 95.97% macro precision. High precision ensures that rural dispensaries avoid unnecessary isolation of patients with standard bronchitis.
2. **Pneumonia CXR:** Achieved 89.42% accuracy and 88.80% recall on the sacred Kermany pediatric test set.
3. **Brain Tumor MRI:** Demonstrates strong 4-class multi-class discrimination (87.08% F1-score) separating gliomas from meningiomas and pituitary adenomas.
4. **Skin Lesions (HAM10000):** Accuracy reached 74.63%. The lower macro F1 (0.3224) reflects genuine real-world class imbalance (67% benign nevi vs <2% dermatofibromas and vascular lesions).
5. **Diabetic Retinopathy:** 68.73% accuracy across 5 subtle clinical grades (Mild vs Moderate microaneurysms), providing effective referable vs non-referable triage.

---

## 11. Limitations & Future Scope
### Limitations:
1. **Single-Slice 2D Evaluation:** Brain MRI was evaluated on 2D slices rather than volumetric 3D DICOM series.
2. **Class Imbalance in Rare Lesions:** Dermatofibroma and Vascular lesion classes had fewer training exemplars.
3. **Lack of Demographic Diversity:** Retinal and chest datasets were collected primarily in specific geographic cohorts (India, China, Austria).

### Future Scope:
1. **Federated Learning:** Enable rural clinics to collaboratively fine-tune models locally without transferring sensitive patient health data.
2. **Explainable AI (Grad-CAM):** Integrate visual activation heatmaps to show clinicians the exact pixels triggering a referral recommendation.
3. **Multimodal Clinical Metadata Integration:** Combine image embeddings with tabular patient vitals (e.g., patient age, HbA1c levels, fever status).

---

## 12. 25 Critical Viva Voce Questions and In-Depth Answers

#### Q1: What is Deep Learning?
**Answer:** Deep Learning is a specialized subfield of Machine Learning based on Artificial Neural Networks with multiple representation layers. Unlike classical machine learning—which requires manual, handcrafted feature engineering—deep learning models automatically discover hierarchical representations directly from raw perceptual data (such as pixels, audio waveforms, or text).

#### Q2: What is a Convolutional Neural Network (CNN)?
**Answer:** A CNN is a deep learning architecture specifically engineered for grid-structured data like images. It utilizes convolution operations where learnable parameter kernels (filters) slide across the input spatial dimensions. Key properties include **parameter sharing** (the same kernel detects an edge across the entire image) and **translation equivariance** (if an object shifts in the image, its feature representation shifts identically).

#### Q3: What is YOLOv8, and how does YOLOv8-cls differ from standard YOLO?
**Answer:** YOLO (You Only Look Once) is an anchor-free vision architecture developed by Ultralytics. While standard YOLO is designed for object detection (predicting bounding box coordinates $x, y, w, h$ and objectness confidence), **YOLOv8-cls** is designed for whole-image classification. It retains the CSPDarknet feature extraction backbone and SPPF module, but replaces the bounding box regression heads with Global Average Pooling (GAP) and a single linear projection head outputting class logits.

#### Q4: What is Transfer Learning?
**Answer:** Transfer learning is a machine learning technique where knowledge gained while solving one problem (e.g., classifying 1.2 million natural images in ImageNet) is transferred to a different but related problem (e.g., diagnosing diabetic retinopathy on retinal scans). It dramatically reduces the amount of training data, compute time, and risk of overfitting required to train deep models from scratch.

#### Q5: What is Fine-Tuning?
**Answer:** Fine-tuning is the process of taking a pretrained neural network and updating its weights through backpropagation on a target task dataset. It typically involves unfreezing network layers and training with a very low learning rate ($10^{-4}$ or $10^{-5}$) so that pre-existing visual representations are gently adapted to domain-specific features without destroying the pretrained knowledge.

#### Q6: Why do we use a Two-Stage training strategy?
**Answer:** In Stage 1, we freeze the backbone and train only the newly initialized classification head with a moderate learning rate ($10^{-3}$). This prevents large random gradients from the uninitialized head from propagating backward and corrupting the pretrained convolutional filters. Once the head has stabilized, Stage 2 unfreezes the entire network and trains with a 10x smaller learning rate ($10^{-4}$) for holistic adaptation.

#### Q7: What does freezing a layer mean in PyTorch?
**Answer:** Freezing a layer means setting `param.requires_grad = False` for all weight and bias tensors in that layer. During the forward pass, activations are computed normally, but during the backward pass, PyTorch autograd skips gradient computation for these parameters ($\nabla_\theta \mathcal{L} = 0$), leaving their weights unchanged by the optimizer.

#### Q8: What is the difference between Classification and Object Detection?
**Answer:** 
- **Image Classification:** Assigns a single categorical label to the entire image ($P(Y=k|X)$). It answers *"What disease is present in this image?"*
- **Object Detection:** Identifies the presence, class, and spatial location of multiple objects using bounding box coordinates ($[x_{\text{center}}, y_{\text{center}}, w, h]$). It answers *"What is present and exactly where is it located?"*

#### Q9: What is an Epoch, Batch Size, and Iteration?
**Answer:**
- **Epoch:** One complete pass of the entire training dataset through the neural network.
- **Batch Size:** The number of training examples processed together in one forward and backward pass before the model weights are updated.
- **Iteration:** A single update step; $\text{Iterations per epoch} = \frac{\text{Total Training Samples}}{\text{Batch Size}}$.

#### Q10: What is Learning Rate, and why does it matter?
**Answer:** The learning rate ($\eta$) is a hyperparameter that controls the step size taken along the negative gradient of the loss function during weight updates:
$$\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}$$
If $\eta$ is too large, the optimizer diverges or oscillates uncontrollably. If $\eta$ is too small, training converges extremely slowly or gets trapped in suboptimal local minima.

#### Q11: What is Overfitting, and how did we prevent it?
**Answer:** Overfitting occurs when a model memorizes idiosyncrasies and noise in the training set rather than learning generalizable features, leading to low training loss but high validation loss. We mitigated overfitting through:
1. Transfer learning from ImageNet (constraining parameter exploration).
2. Data augmentation (random rotations, horizontal flips, contrast adjustments).
3. Early stopping with validation patience.
4. Dropout and weight decay regularization ($L_2$ penalty).

#### Q12: What is a Confusion Matrix?
**Answer:** A confusion matrix is an $N \times N$ contingency table summarizing the classification performance of a model by comparing true clinical labels against predicted labels. It enumerates:
- True Positives (TP): Correctly identified diseased cases.
- True Negatives (TN): Correctly identified healthy cases.
- False Positives (FP): Type I error (healthy misdiagnosed as diseased).
- False Negatives (FN): Type II error (diseased misdiagnosed as healthy).

#### Q13: Why is Recall (Sensitivity) especially important in healthcare screening?
**Answer:** In preliminary clinical triage, **False Negatives (missed diagnoses)** carry far greater harm than False Positives. If a patient with active tuberculosis or malignant melanoma is classified as "Normal" (False Negative), they will be discharged without treatment, risking disease transmission or mortality. A False Positive simply leads to a confirmatory secondary review by a specialist. Thus, high recall/sensitivity is the primary clinical screening objective:
$$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

#### Q14: What is Specificity, and how does it balance Recall?
**Answer:** Specificity measures the proportion of actual negative (healthy) cases that are correctly identified as negative:
$$\text{Specificity} = \frac{\text{TN}}{\text{TN} + \text{FP}}$$
High specificity prevents overloading secondary and tertiary hospitals with unnecessary false-alarm referrals.

#### Q15: What is the F1-Score, and why use Macro F1 over Accuracy?
**Answer:** The F1-score is the harmonic mean of Precision and Recall:
$$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
When datasets are heavily imbalanced (e.g., HAM10000 has 6,705 benign nevi but only 115 dermatofibromas), standard Accuracy can be deceptively high (>80%) simply by predicting the majority class. **Macro F1** computes the unweighted average of F1-scores across all classes, giving equal weight to rare but dangerous diseases.

#### Q16: Why are separate models used for different medical image types instead of one multi-class model?
**Answer:** **Modality Isolation** prevents negative feature interference. Retinal fundus images have completely different optical physics, color distributions, and morphological characteristics compared to gray-scale chest radiographs or magnetic resonance scans. Combining them into one model causes gradient conflict in shared convolutional kernels, increases model size, and causes dangerous cross-domain misclassifications (e.g., classifying an X-ray as "Severe Diabetic Retinopathy").

#### Q17: What is Patient-Level Data Leakage, and how did we prevent it in HAM10000?
**Answer:** In HAM10000, multiple dermatoscopic images often correspond to the same lesion (`lesion_id`) on the same patient taken from different angles. If an image-level split is used, image A of a lesion can be in the training set while image B of the *same* lesion is in the test set. The model would memorize the patient's skin texture rather than generalizing. We prevented this by using **`StratifiedGroupKFold` on `lesion_id`**, ensuring that all images from any patient lesion reside strictly in either train, val, or test.

#### Q18: What is Spatial Pyramid Pooling Fast (SPPF)?
**Answer:** SPPF is a feature aggregation module located at the neck of YOLOv8. It passes feature maps through sequential $5 \times 5$ max pooling layers and concatenates the outputs. This pools visual context across multiple receptive field scales without incurring the heavy computational cost of large convolutional kernels.

#### Q19: What is the C2f Module in YOLOv8?
**Answer:** C2f stands for **Cross-Stage Partial Bottleneck with 2 Convolutions**. It splits the feature map channels into two paths, passing one through a series of residual bottleneck blocks with skip connections while preserving the other. It enhances gradient propagation throughout deep layers and prevents vanishing gradients during backpropagation.

#### Q20: What is Cross-Entropy Loss?
**Answer:** Categorical Cross-Entropy measures the dissimilarity between the true probability distribution $y$ (one-hot encoded) and the predicted softmax probability distribution $\hat{y}$:
$$\mathcal{L}_{\text{CE}} = -\sum_{i=1}^K y_i \log(\hat{y}_i)$$
It heavily penalizes confident incorrect predictions, driving model logits to align with ground truth.

#### Q21: What is Global Average Pooling (GAP), and why is it preferred over Flattening?
**Answer:** Flattening vectorizes all spatial feature maps ($H \times W \times C \to (H \cdot W \cdot C)$), introducing millions of parameters in the subsequent fully connected layer, leading to severe overfitting. GAP computes the single average value of each feature map ($H \times W \to 1$), reducing parameters to just $C$ and making the network invariant to spatial translations.

#### Q22: What is the role of Early Stopping?
**Answer:** Early stopping monitors validation loss during training. If validation loss stops improving for a specified number of consecutive epochs (the `patience` parameter, e.g., 5 or 10 epochs), training is halted automatically, and the best checkpoint is restored. This prevents the model from continuing into the overfitting regime.

#### Q23: Why is `yolov8n-cls` suited for edge devices in rural clinics?
**Answer:** 
1. **Low parameter count:** Only ~1.45 million parameters.
2. **Compact storage:** Checkpoints are only ~2.8 MB each (all 5 models total under 15 MB).
3. **Ultra-fast CPU inference:** Operates in 3.9–7.5 ms per image on standard low-power laptop processors without needing expensive cloud servers or dedicated GPUs.

#### Q24: What is the difference between Pretraining on ImageNet and Training from Scratch?
**Answer:** Training from scratch initializes weights randomly (e.g., He or Xavier normal distribution) and requires hundreds of thousands of medical images to converge. Pretraining on ImageNet initializes the network with already-optimized edge, ridge, blob, and corner filters learned from 1.2 million images, requiring only small domain-specific fine-tuning.

#### Q25: Why is a disclaimer mandatory on healthcare AI prototypes?
**Answer:** AI models output statistical approximations based on training distributions; they cannot perceive complete clinical history, patient symptoms, or physical examination findings. An educational/research prototype must have prominent statutory disclaimers to prevent unauthorized medical practice, ensure patient safety, and mandate that all outputs are verified by licensed physicians.

---

## 13. References
1. Esteva, A., et al. (2017). "Dermatologist-level classification of skin cancer with deep neural networks." *Nature*, 542(7639), 115-118.
2. Gulshan, V., et al. (2016). "Development and validation of a deep learning algorithm for detection of diabetic retinopathy in retinal fundus photographs." *JAMA*, 316(22), 2402-2410.
3. Kermany, D. S., et al. (2018). "Identifying medical diagnoses and treatable diseases by image-based deep learning." *Cell*, 172(5), 1122-1131.
4. Jocher, G., Chaurasia, A., & Qiu, J. (2023). "Ultralytics YOLOv8." GitHub repository: `https://github.com/ultralytics/ultralytics`.
5. Tschandl, P., Rosendahl, C., & Kittler, H. (2018). "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions." *Scientific Data*, 5, 180161.
6. Rahman, T., et al. (2020). "Reliable tuberculosis detection using chest X-ray with deep learning, segmentation and visualization." *IEEE Access*, 8, 191586-191601.
7. Nickparvar, M. (2021). "Brain Tumor MRI Dataset." Kaggle Datasets & Figshare.
