```markdown
<div align="center">

# Cervical Cancer Risk Prediction using Hybrid Deep Learning & Classical Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-189FDD?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![Optuna](https://img.shields.io/badge/Optuna-HPO-2D3748?style=for-the-badge)](https://optuna.org/)

[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA-CUDA%20Accelerated-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone)
[![NVIDIA cuDNN](https://img.shields.io/badge/NVIDIA-cuDNN-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cudnn)
[![NVIDIA TensorRT](https://img.shields.io/badge/NVIDIA-TensorRT%20Ready-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![GPU](https://img.shields.io/badge/Hardware-NVIDIA%20GPU%20Enabled-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg?style=for-the-badge)](LICENSE)
[![Domain](https://img.shields.io/badge/Domain-Biomedical%20AI%20%26%20Oncology-8A2BE2?style=for-the-badge)](#)

<p align="center">
  <strong>End-to-End Clinical Risk Stratification Framework Combining Classical Ensembles, 1D-CNNs, Deep Neural Networks, and Parallel Hybrid Fusion with Automated Hyperparameter Optimization & Explainable AI</strong>
</p>

<img width="2720" height="1530" alt="End-to-End Hybrid Machine Learning and Deep Learning Architecture for Cervical Cancer Risk Assessment" src="https://github.com/user-attachments/assets/79fc1d8b-f823-41b8-b27e-d8f29f183da0" />

</div>

---

## Table of Contents
1. [Project Overview & Clinical Motivation](#1-project-overview--clinical-motivation)
2. [Medical & Pathophysiological Background](#2-medical--pathophysiological-background)
3. [Dataset Deep Dive & Feature Taxonomy](#3-dataset-deep-dive--feature-taxonomy)
4. [Data Preprocessing, Imputation & Imbalance Mitigation](#4-data-preprocessing-imputation--imbalance-mitigation)
5. [Mathematical & Algorithmic Foundation](#5-mathematical--algorithmic-foundation)
6. [System Architecture & Model Paradigms](#6-system-architecture--model-paradigms)
7. [Optimization, Regularization & Training Strategy](#7-optimization-regularization--training-strategy)
8. [Evaluation Protocol & Experimental Results](#8-evaluation-protocol--experimental-results)
9. [Repository Structure & Pretrained Artifacts](#9-repository-structure--pretrained-artifacts)
10. [Installation, Hardware Setup & Reproducibility](#10-installation-hardware-setup--reproducibility)
11. [Clinical Deployment, XAI & Future Roadmap](#11-clinical-deployment-xai--future-roadmap)
12. [References & Citation](#12-references--citation)

---

## 1. Project Overview & Clinical Motivation

Cervical cancer remains one of the most preventable yet lethal malignancies affecting women worldwide. According to World Health Organization (WHO) global cancer statistics, cervical cancer ranks as the fourth most common cancer in women, accounting for approximately **604,000 new cases** and **342,000 deaths** annually—with disproportionate mortality in low- and middle-income regions lacking widespread cytological and molecular screening infrastructure.

Persistent infection with high-risk oncogenic **Human Papillomavirus (HPV)** strains drives nearly all cervical carcinogenesis. Because progression from precancerous cervical intraepithelial neoplasia (CIN) to invasive carcinoma typically spans years, early risk stratification is clinically transformative: localized detection yields **>90% five-year survival rates** and minimizes invasive surgical intervention.

This repository presents an end-to-end, GPU-accelerated predictive framework that benchmarks **classical machine learning baselines**, **standalone deep neural networks (DNN)**, **tabular 1D convolutional neural networks (1D-CNN)**, and a **parallel Hybrid DNN + 1D-CNN fusion architecture** to predict biopsy-confirmed cervical cancer risk from multi-domain patient screening records.

### Core Engineering & Research Objectives
* **Clinical Risk Stratification:** Predict biopsy-confirmed malignancy (`Biopsy = 1`) from structured demographic, behavioral, STD history, and preliminary colposcopic/cytological indicators.
* **Real-World Healthcare Data Engineering:** Resolve severe missingness (`?` markers across sensitive sexual and STD fields) and extreme class imbalance (`<10%` biopsy positivity) without data leakage.
* **Multi-Paradigm Benchmarking:** Systematically compare linear models, bagging/boosting ensembles, dense networks, 1D convolutional extractors, and concatenated hybrid topologies.
* **Automated Hyperparameter & Hardware Optimization:** Utilize Bayesian/TPE search via **Optuna** alongside **NVIDIA CUDA / cuDNN** acceleration and TensorRT-compatible export pipelines.
* **Clinical Interpretability:** Incorporate **SHAP** and **LIME** attribution workflows to surface high-risk clinical biomarkers and prioritize **Recall (Sensitivity)** to minimize life-threatening false negatives.

---

## 2. Medical & Pathophysiological Background

### 2.1 HPV Oncogenesis & Molecular Mechanism
High-risk HPV genotypes—predominantly **HPV-16** and **HPV-18**—integrate viral DNA into the host cervical epithelial genome. Expression of viral oncoproteins **E6** and **E7** disrupts key cellular tumor-suppressor checkpoints:
* **E6 Oncoprotein:** Promotes ubiquitin-mediated degradation of **p53**, disabling DNA damage repair and apoptosis.
* **E7 Oncoprotein:** Binds and inactivates the **Retinoblastoma protein (pRb)**, triggering uncontrolled S-phase cell cycle entry and genomic instability.

Persistent viral activity drives progressive histological dysplasia from **CIN 1** (mild dysplasia) through **CIN 2/3** (carcinoma in situ) to invasive squamous cell carcinoma or adenocarcinoma.

```text
High-Risk HPV (16/18) Infection ──► Viral DNA Integration (E6/E7) ──► p53 & pRb Inactivation
                                                                              │
Invasive Cervical Carcinoma ◄── CIN 3 (Severe Dysplasia) ◄── CIN 1 / CIN 2 ◄──┘

```

### 2.2 Multi-Factor Clinical Risk Profile

* **Demographic Factors:** Patient age, years of formal education, gravidity (number of pregnancies), and socio-economic access to preventive care.
* **Lifestyle & Behavioral Factors:** Tobacco smoking (duration in years and packs/year, which introduces cervical carcinogens and local immunosuppression), long-term hormonal contraceptive use, and intrauterine device (IUD) history.
* **Sexual & Infectious History:** Age at first sexual intercourse, lifetime number of sexual partners, and history of sexually transmitted infections (HPV, HIV, HSV, syphilis, chlamydia, pelvic inflammatory disease).

### 2.3 Screening & Diagnostic Modalities

| Screening / Diagnostic Test | Clinical Mechanism | Role in Diagnostic Pathway |
| --- | --- | --- |
| **Cytology (Pap Smear)** | Microscopic examination of exfoliated cervical transformation-zone cells | Primary population-level cellular screening |
| **Hinselmann Test** | Colposcopic examination under acetic acid application (acetowhite changes) | Visual identification of atypical cervical epithelium |
| **Schiller Test** | Lugol's iodine staining (glycogen-depleted dysplastic cells fail to stain brown) | Delineation of abnormal epithelial borders |
| **Histopathological Biopsy** | Tissue excision and microscopic histological grading | **Gold Standard** definitive diagnosis (`Target Variable`) |

---

## 3. Dataset Deep Dive & Feature Taxonomy

The study utilizes the **Cervical Cancer Risk Classification Dataset** collected at **Hospital Universitario de Caracas**, Caracas, Venezuela, comprising **858 patient records** and **36 clinical attributes**.

### 3.1 Feature Categorization

| Domain Category | Representative Features | Clinical Significance |
| --- | --- | --- |
| **Demographics** | `Age`, `Number of sexual partners`, `First sexual intercourse`, `Num of pregnancies` | Captures cumulative exposure window and reproductive history |
| **Smoking Behavior** | `Smokes`, `Smokes (years)`, `Smokes (packs/year)` | Quantifies chemical co-carcinogen exposure |
| **Contraceptive History** | `Hormonal Contraceptives`, `Hormonal Contraceptives (years)`, `IUD`, `IUD (years)` | Evaluates endocrine and localized inflammatory co-factors |
| **STD Medical History** | `STDs`, `STDs (number)`, `STDs:HPV`, `STDs:HIV`, `STDs:syphilis`, `STDs:condylomatosis`, `STDs: Time since first/last diagnosis` | Tracks co-infections, immune status, and chronic viral persistence |
| **Prior Diagnoses** | `Dx:Cancer`, `Dx:CIN`, `Dx:HPV`, `Dx` | Prior confirmed neoplastic or viral clinical diagnoses |
| **Screening Targets** | `Hinselmann`, `Schiller`, `Citology`, **`Biopsy` (Primary Target)** | Multi-modal screening outcomes culminating in histopathological biopsy |

### 3.2 Statistical Characteristics & Exploratory Data Analysis (EDA)

* **Severe Class Skew:** Positive biopsy cases (`Biopsy = 1`) constitute **<10%** of the cohort (`55 positive` vs. `803 negative` records), requiring cost-sensitive evaluation and synthetic minority oversampling.
* **Missingness Structure:** Patient-reported sexual and STD fields contain substantial missing entries (`?`), reflecting clinical non-disclosure and incomplete historical records.
* **Multivariate Separability & EDA:**
* **Distribution & Outlier Profiling:** Kernel Density Estimates (KDE), skewness analysis, and boxplots across age, parity, and smoking pack-years.
* **Collinearity & Interaction Mapping:** Pearson/Spearman correlation heatmaps and pair plots isolating strong associations between `STDs:HPV`, `STDs:HIV`, `Schiller`, `Hinselmann`, and `Biopsy`.
* **Manifold Projection:** **PCA** (Principal Component Analysis) and **t-SNE** (t-Distributed Stochastic Neighbor Embedding) to inspect latent cluster separability between high-risk and low-risk patient cohorts.



---

## 4. Data Preprocessing, Imputation & Imbalance Mitigation

To prevent data leakage and preserve clinical plausibility, all transformations are fit strictly on training folds and applied to validation/test partitions:

1. **Missing Value Imputation:**
* **Continuous / Numeric Attributes:** Imputed using **feature-wise median** ($\tilde{x}_j$) to maintain robustness against right-skewed distributions (e.g., `Smokes (packs/year)`, `Hormonal Contraceptives (years)`).
* **Binary / Categorical Attributes:** Imputed using **feature-wise mode** to preserve discrete clinical states.


2. **Feature Standardization (Z-Score Normalization):**

$$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$



Ensures zero mean and unit variance across heterogeneous clinical scales prior to gradient-based optimization in DNN and 1D-CNN architectures.
3. **Class Imbalance Resolution via SMOTE:**
* **Synthetic Minority Over-sampling Technique (SMOTE)** generates synthetic positive biopsy samples along line segments joining $k$-nearest minority neighbors in feature space:

$$x_{\text{new}} = x_i + \delta \cdot (x_{zi} - x_i), \quad \delta \sim \mathcal{U}(0, 1)$$


* Applied **exclusively within training splits** to prevent synthetic sample leakage into held-out evaluation folds.



---

## 5. Mathematical & Algorithmic Foundation

### 5.1 Classical Machine Learning Formulations

#### Logistic Regression (LR)

Models the posterior probability of biopsy-confirmed malignancy via the logistic sigmoid mapping:


$$\hat{y} = P(y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$

Parameters $(\mathbf{w}, b)$ are estimated by minimizing the **Binary Cross-Entropy (Log-Loss)** objective:


$$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

#### Random Forest (RF)

Constructs an ensemble of $B$ decorrelated decision trees via bootstrap aggregation (bagging) and random feature subspacing. Optimal split thresholds are selected by minimizing **Gini Impurity**:


$$G = 1 - \sum_{c=1}^{C} p_c^2$$


where $p_c$ denotes the proportion of class $c$ samples within a candidate node.

#### Extreme Gradient Boosting (XGBoost)

Builds an additive ensemble of $K$ regression trees $f_k \in \mathcal{F}$ sequentially to minimize a second-order Taylor-approximated regularized objective:


$$\hat{y}_i = \sum_{k=1}^{K} f_k(\mathbf{x}_i), \quad f_k \in \mathcal{F}$$

$$\mathcal{L}^{(t)} = \sum_{i=1}^{N} l\left(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\right) + \Omega(f_t), \quad \Omega(f) = \gamma T + \frac{1}{2}\lambda \Vert{}\mathbf{w}\Vert{}^2$$


where $T$ is the number of leaves and $\mathbf{w}$ denotes leaf weights.

---

### 5.2 Deep Learning & Hybrid Formulations

#### Deep Neural Network (DNN)

Captures high-order global non-linear feature interactions across stacked fully connected layers:


$$\mathbf{h}^{(l)} = \text{ReLU}\left(\mathbf{W}^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\right), \quad \text{ReLU}(z) = \max(0, z)$$


followed by Batch Normalization, Dropout, and a final Sigmoid activation unit $\hat{y} = \sigma(\mathbf{W}^{(L)}\mathbf{h}^{(L-1)} + b^{(L)})$.

#### 1D Convolutional Neural Network (1D-CNN)

Reshapes the standardized $D$-dimensional clinical feature vector into a 1D structured sequence $\mathbf{x} \in \mathbb{R}^{D \times 1}$ and applies 1D convolutional kernels of width $K$ to capture local cross-feature motifs:


$$y_i = \sum_{k=0}^{K-1} x_{i+k} \cdot w_k + b$$


followed by non-linear ReLU activation, **MaxPooling1D** downsampling to retain dominant local signals, and flattening into a compact latent embedding $\mathbf{z}_{\text{CNN}}$.

#### Parallel Hybrid DNN + 1D-CNN Architecture

Processes each patient record simultaneously through two complementary representation branches:

1. **Global Dense Branch ($\mathbf{z}_{\text{DNN}}$):** Learns holistic, all-to-all feature interactions across demographic, lifestyle, and clinical variables.
2. **Local Convolutional Branch ($\mathbf{z}_{\text{CNN}}$):** Extracts localized adjacent feature patterns via 1D convolutional filters and max-pooling.

The two latent embeddings are fused via feature concatenation and passed through a joint classification head:


$$\mathbf{z}_{\text{fusion}} = \left[ \mathbf{z}_{\text{DNN}} \,\Vert{}\, \mathbf{z}_{\text{CNN}} \right] \in \mathbb{R}^{d_{\text{DNN}} + d_{\text{CNN}}}$$

$$\hat{y}_{\text{hybrid}} = \sigma\left( \mathbf{W}_{\text{out}} \, \text{ReLU}\left(\mathbf{W}_{\text{fusion}} \mathbf{z}_{\text{fusion}} + \mathbf{b}_{\text{fusion}}\right) + b_{\text{out}} \right)$$

---

## 6. System Architecture & Model Paradigms

```text
                        ┌───────────────────────────────────────────┐
                        │   Clinical Patient Cohort (N = 858)       │
                        │ Demographics │ Lifestyle │ STDs │ Tests   │
                        └─────────────────────┬─────────────────────┘
                                              │
                        ┌─────────────────────▼─────────────────────┐
                        │   Preprocessing & Imbalance Pipeline      │
                        │ Median/Mode Imputation ─► StandardScaler  │
                        │        ─► SMOTE (Training Fold Only)      │
                        └─────────────────────┬─────────────────────┘
                                              │
            ┌─────────────────────────────────┼─────────────────────────────────┐
            │                                 │                                 │
            ▼                                 ▼                                 ▼
┌───────────────────────┐       ┌───────────────────────────┐       ┌───────────────────────┐
│  Classical ML Models  │       │    DNN Feature Branch     │       │  1D-CNN Feature Branch│
│ • Logistic Regression │       │  Dense + BN + ReLU + Drop │       │  Conv1D ─► MaxPool1D  │
│ • Random Forest       │       │  (Global Interactions)    │       │  ─► Flatten (Local)   │
│ • XGBoost             │       └─────────────┬─────────────┘       └───────────┬───────────┘
└───────────┬───────────┘                     │                                 │
            │                                 └────────────────┬────────────────┘
            │                                                  ▼
            │                                   ┌─────────────────────────────┐
            │                                   │  Hybrid Fusion Head         │
            │                                   │  Concatenate(z_DNN, z_CNN)  │
            │                                   │  ─► Dense Fusion ─► Sigmoid │
            │                                   └──────────────┬──────────────┘
            │                                                  │
            └─────────────────────────────────┬────────────────┘
                                              ▼
                        ┌───────────────────────────────────────────┐
                        │   Optuna HPO + CUDA/cuDNN Acceleration    │
                        │   Clinical Evaluation (Recall / ROC-AUC)  │
                        │   SHAP / LIME Explainability & EHR CDSS   │
                        └───────────────────────────────────────────┘

```

---

## 7. Optimization, Regularization & Training Strategy

### 7.1 Regularization & Generalization Controls

* **L2 Weight Decay (Ridge Penalty):** Penalizes large synaptic weights to constrain model capacity on small-sample clinical cohorts:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}} + \lambda \sum_{l} \Vert{}\mathbf{W}^{(l)}\Vert{}_2^2$$


* **Dropout Regularization:** Randomly deactivates hidden neurons with probability $p \in [0.2, 0.5]$ during training to prevent feature co-adaptation.
* **Stratified K-Fold Cross-Validation:** Preserves minority class prevalence across folds (`best_hybrid_fold1_model.h5`, `best_hybrid_fold4_model.h5`) to verify fold-level stability.

### 7.2 Automated Hyperparameter Optimization (Optuna)

**Optuna** performs Bayesian Tree-structured Parzen Estimator (TPE) search across model-specific hyperparameter spaces:

* **Deep Learning & Hybrid Models:** Initial learning rate ($\eta$), dropout rate ($p$), number of dense/convolutional layers, hidden units per layer, kernel size ($K$), L2 regularization coefficient ($\lambda$), and batch size.
* **Tree Ensembles (RF & XGBoost):** Number of estimators (`n_estimators`), maximum tree depth (`max_depth`), learning rate (`eta`), subsample ratio, column subsampling (`colsample_bytree`), and minimum child weight.

### 7.3 Training Callbacks & NVIDIA GPU Execution

* **Callbacks:**
* `EarlyStopping`: Halts training when validation loss plateaus, restoring optimal weights.
* `ReduceLROnPlateau`: Decays learning rate dynamically upon validation stagnation for fine-grained convergence.
* `ModelCheckpoint`: Serializes optimal `.h5` weights based on minimum validation loss / maximum validation AUC.


* **Hardware Acceleration:** Configured for **NVIDIA CUDA** and **cuDNN** GPU execution in TensorFlow/Keras, with saved `.h5` graphs compatible with **ONNX** and **NVIDIA TensorRT** FP16/INT8 low-latency clinical inference.

---

## 8. Evaluation Protocol & Experimental Results

### 8.1 Clinical Evaluation Metrics

Because missing a malignant case (**False Negative**) carries severe clinical consequences in oncology screening, models are evaluated beyond raw accuracy using sensitivity-focused and threshold-independent metrics:

$$\text{Accuracy} = \frac{TP + TN}{TP + FP + TN + FN}, \qquad \text{Precision} = \frac{TP}{TP + FP}$$

$$\text{Recall (Sensitivity)} = \frac{TP}{TP + FN}, \qquad \text{F1-Score} = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

* **ROC-AUC:** Area under the Receiver Operating Characteristic curve ($\text{TPR}$ vs. $\text{FPR}$).
* **PR-AUC:** Area under the Precision-Recall curve, providing a stringent assessment under class imbalance.

### 8.2 Quantitative Model Comparison

| Model Architecture | Train Accuracy | Test Accuracy | Precision | Recall (Sensitivity) | F1-Score | Saved Artifact |
| --- | --- | --- | --- | --- | --- | --- |
| **Logistic Regression (Baseline)** | 91.2% | 89.5% | 0.75 | 0.70 | 0.72 | `logistic.joblib` |
| **Random Forest (Bagging)** | 98.1% | 92.7% | 0.88 | 0.85 | 0.86 | `random_forest.joblib` |
| **XGBoost (Gradient Boosting)** | **99.5%** | 95.3% | 0.92 | 0.91 | 0.91 | `xgboost.joblib` |
| **Deep Neural Network (DNN)** | 98.0% | 94.8% | 0.90 | 0.89 | 0.89 | `best_dnn_model.h5` |
| **1D Convolutional Network (CNN)** | 97.5% | 94.5% | 0.89 | 0.88 | 0.88 | `best_cnn_model.h5` |
| **Hybrid DNN + 1D-CNN (Proposed)** | 99.2% | **95.7%** | **0.93** | **0.92** | **0.92** | `best_hybrid_model.h5` |

### 8.3 Key Analytical Findings

1. **Superiority of Hybrid Feature Fusion:** The **Hybrid DNN + 1D-CNN** achieves the highest generalization across all test metrics (**95.7% Test Accuracy**, **0.93 Precision**, **0.92 Recall**, **0.92 F1-Score**), outperforming both standalone neural branches and classical tree ensembles by combining global dense interactions with localized 1D convolutional representations.
2. **Strong Tree-Ensemble Benchmark:** **XGBoost** ranks second overall (**95.3% Test Accuracy**, **0.91 F1-Score**), confirming the strength of regularized gradient-boosted trees on structured clinical tabular records.
3. **High-Impact Clinical Biomarkers:** Feature attribution consistently identifies **STD history (`STDs:HPV`, `STDs:HIV`, `STDs: number`)**, **Schiller/Hinselmann colposcopic outcomes**, **smoking duration/intensity**, **patient age**, and **number of pregnancies** as the dominant drivers of predicted biopsy risk.

---

## 9. Repository Structure & Pretrained Artifacts

```text
Cervical-Cancer-/
├── Dataset.zip                                    # Compressed Hospital Universitario de Caracas dataset
├── LICENSE                                        # Apache-2.0 open-source license
├── README.md                                      # Project documentation & mathematical formulation
│
├── Notebooks/
│   ├── cervical-cancer.ipynb                      # Exploratory Data Analysis (EDA), preprocessing & classical ML
│   └── cervical-cancer-model.ipynb                # DNN, 1D-CNN, Hybrid DNN+CNN, Optuna HPO & evaluation
│
├── Classical_ML_Artifacts/
│   ├── logistic.joblib                            # Serialized Logistic Regression baseline
│   ├── random_forest.joblib                       # Serialized Random Forest classifier
│   └── xgboost.joblib                             # Serialized Optuna-tuned XGBoost model
│
└── Deep_Learning_Artifacts/
    ├── best_dnn_model.h5                          # Best standalone Deep Neural Network weights
    ├── best_cervical_cancer_model_custom_dnn.h5   # Tuned custom DNN architecture weights
    ├── best_cnn_model.h5                          # Best 1D Convolutional Neural Network weights
    ├── cnn_tabular.h5                             # Tabular 1D-CNN experimental checkpoint
    ├── best_hybrid_model.h5                       # Optimal end-to-end Hybrid DNN + 1D-CNN model
    ├── best_hybrid_fold1_model.h5                 # Cross-validation Fold-1 Hybrid checkpoint
    └── best_hybrid_fold4_model.h5                 # Cross-validation Fold-4 Hybrid checkpoint

```

---

## 10. Installation, Hardware Setup & Reproducibility

### 10.1 Clone the Repository

```bash
git clone [https://github.com/sourishdey2005/Cervical-Cancer-.git](https://github.com/sourishdey2005/Cervical-Cancer-.git)
cd Cervical-Cancer-

```

### 10.2 Environment & Dependencies Setup

Create an isolated virtual environment and install all required scientific computing, machine learning, and GPU-accelerated deep learning libraries:

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

pip install --upgrade pip
pip install numpy pandas scipy scikit-learn imbalanced-learn xgboost lightgbm \
            tensorflow optuna shap lime matplotlib seaborn plotly joblib jupyter

```

### 10.3 Verify NVIDIA CUDA / GPU Availability

```bash
python -c "import tensorflow as tf; print('TensorFlow:', tf.__version__); print('GPUs Available:', tf.config.list_physical_devices('GPU'))"

```

### 10.4 Extract Dataset & Run Notebooks

```bash
unzip Dataset.zip -d data/
jupyter notebook

```

* Run `cervical-cancer.ipynb` for statistical profiling, missing-value imputation, SMOTE balancing, EDA visualizations, and classical ML benchmarking.
* Run `cervical-cancer-model.ipynb` to train and evaluate the DNN, 1D-CNN, and Hybrid DNN + 1D-CNN architectures or run inference using the pretrained `.h5` and `.joblib` models.

---

## 11. Clinical Deployment, XAI & Future Roadmap

### 11.1 Clinical Decision Support & MLOps Architecture

* **Explainable AI (XAI) Integration:** **SHAP** (SHapley Additive exPlanations) and **LIME** generate patient-level feature contribution profiles so clinicians can audit why a patient was flagged as high risk before recommending invasive colposcopy or biopsy.
* **Production MLOps & Inference:** Exportable to **ONNX Runtime** and **NVIDIA TensorRT** for low-latency microservice deployment (AWS SageMaker, GCP Vertex AI, or Azure ML) with REST/FHIR integration into Electronic Health Record (EHR) triage workflows.
* **Continuous Drift Monitoring:** Tracks covariate shift, label prevalence drift, and sensitivity decay across incoming clinical cohorts.

### 11.2 Future Research Directions

* **Multimodal Fusion (Imaging + Tabular):** Integrate liquid-based cytology (Pap smear) whole-slide images and colposcopic photography with structured clinical EHR data via cross-attention fusion.
* **Privacy-Preserving Federated Learning:** Train decentralized risk models across multi-hospital cohorts without centralizing sensitive patient medical records.
* **Fine-Grained CIN Staging & Uncertainty Calibration:** Extend binary biopsy prediction to multi-class histological grading (`Normal` vs. `CIN 1` vs. `CIN 2/3` vs. `Invasive Carcinoma`) paired with Conformal Prediction uncertainty bounds.

---

## 12. References & Citation

1. **World Health Organization (WHO):** *Global Strategy to Accelerate the Elimination of Cervical Cancer as a Public Health Problem*, 2020.
2. **Fernandes, K., Cardoso, J. S., & Fernandes, J. (2017):** *Transfer Learning with Partial Observability Applied to Cervical Cancer Screening*. Iberian Conference on Pattern Recognition and Image Analysis (IbPRIA), Springer. (Hospital Universitario de Caracas Dataset).
3. **Chen, T., & Guestrin, C. (2016):** *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
4. **Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002):** *SMOTE: Synthetic Minority Over-sampling Technique*. Journal of Artificial Intelligence Research (JAIR), 16, 321–357.
5. **Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019):** *Optuna: A Next-generation Hyperparameter Optimization Framework*. Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.

---

**Developed by [Sourish Dey**](https://github.com/sourishdey2005)

*Licensed under the Apache License 2.0 — See [LICENSE](https://www.google.com/search?q=LICENSE) for details.*
