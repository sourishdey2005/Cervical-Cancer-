```markdown
# Cervical Cancer Prediction using Machine Learning & Deep Learning

## 1. Project Overview

Cervical cancer remains a leading cause of cancer-related mortality among women globally. According to WHO (2020), cervical cancer ranks fourth among all cancers affecting women, with 604,000 new cases and 342,000 deaths annually. Persistent infection with high-risk Human Papillomavirus (HPV) strains is the primary cause of cervical carcinogenesis. Early detection is pivotal: it dramatically increases survival rates and reduces treatment complexity.

This project develops a predictive framework combining classical machine learning, deep neural networks, convolutional neural networks, and hybrid architectures to assess biopsy-confirmed cervical cancer risk using patient demographics, lifestyle factors, medical/STD history, and clinical screening outcomes.

### Objectives
* Predict biopsy-confirmed cervical cancer risk.
* Handle complex real-world healthcare data (missing values, class imbalance, and noisy features).
* Compare classical ML, deep learning (DNN, CNN), and hybrid models.
* Optimize performance through hyperparameter tuning and regularization.
* Provide model interpretability to highlight key risk factors.

---

## 2. Medical & Biological Background

### 2.1 Human Papillomavirus (HPV) & Pathogenesis
HPV is a DNA virus responsible for nearly all cervical cancer cases. High-risk strains (such as HPV 16 and 18) integrate into host genomes, disrupting tumor suppressor pathways (p53 and Rb). Persistent infection leads to cervical intraepithelial neoplasia (CIN), which can progress to invasive cancer. Early identification of high-risk HPV infections supports timely intervention through screening and vaccination.

### 2.2 Risk Factors
* **Demographic:** Age, education, parity, and socio-economic status.
* **Behavioral:** Smoking, contraceptive use, sexual activity, and number of sexual partners.
* **Medical History:** Previous STDs, abnormal cytology, and immunosuppression.
* **Genetic Predisposition:** Mutations affecting cell cycle regulation.

### 2.3 Diagnostic Tests
* **Pap Smear (Cytology):** Detects precancerous changes in cervical cells.
* **Hinselmann & Schiller Tests:** Colposcopic staining methods highlighting abnormal epithelium.
* **Biopsy:** Gold standard for histopathological confirmation of cervical lesions.

### 2.4 Importance of Early Detection
Early detection yields high survival rates (>90% for localized disease), reduces the need for invasive treatment, and helps prevent progression to advanced stages with poor prognosis.

---

## 3. Dataset Deep Dive

### 3.1 Overview
The dataset contains **858 patient records** collected from Hospital Universitario de Caracas, with **Biopsy** as the target variable (definitive diagnosis):

| Feature Category | Examples |
| :--- | :--- |
| **Demographics** | Age, education, number of pregnancies |
| **Lifestyle** | Smoking, contraceptive use |
| **STD History** | HPV, HIV, syphilis |
| **Medical Tests** | Cytology, Hinselmann, Schiller, Biopsy |

### 3.2 Statistical Analysis
* **Descriptive Statistics:** Mean, median, and standard deviation across numeric variables.
* **Class Imbalance:** Positive biopsy outcomes represent less than 10% of the samples.
* **Feature Correlations:** STD history and smoking show strong correlation with biopsy outcomes.

### 3.3 Missingness & Bias
* **Missing Values:** Median imputation for numeric features and mode imputation for categorical features to preserve clinically plausible values.
* **Class Imbalance:** Addressed using SMOTE (Synthetic Minority Over-sampling Technique) on training data.

### 3.4 Exploratory Data Analysis (EDA)
* **Distributions & Outliers:** Histograms, KDE plots, and boxplots to examine skewness and outliers.
* **Relationships & Multicollinearity:** Pair plots and correlation heatmaps to inspect feature interactions and collinearity.
* **Dimensionality Reduction:** PCA and t-SNE to visualize separability between high-risk and low-risk patients.

---

## 4. Mathematical & Algorithmic Foundation

### 4.1 Classical Machine Learning

* **Logistic Regression (LR)**
  * Binary classification using the sigmoid function:
    $$\hat{y} = \sigma(w^T x + b) = \frac{1}{1 + e^{-(w^T x + b)}}$$
  * Loss function (Binary Cross-Entropy):
    $$L = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$
  * Serves as an interpretable baseline where coefficients indicate feature direction and strength.

* **Random Forest (RF)**
  * Ensemble of decision trees that reduces variance through bagging.
  * Node impurity measured via Gini Impurity:
    $$G = 1 - \sum_{i=1}^{C} p_i^2$$
  * Captures non-linear relationships and handles missing data and noisy features robustly.

* **XGBoost**
  * Gradient boosting framework minimizing regularized objective loss using additive trees:
    $$\hat{y}_i = \sum_{k=1}^{K} f_k(x_i), \quad f_k \in \mathcal{F}$$
  * Uses tree regularization to control model complexity and prevent overfitting.

### 4.2 Deep Learning & Hybrid Architecture

* **Deep Neural Networks (DNN)**
  * Stacked dense layers with non-linear activations:
    $$h^{(l)} = \text{ReLU}\left(W^{(l)} h^{(l-1)} + b^{(l)}\right)$$
  * Uses a sigmoid output unit for binary probability estimation, trained with Adam and learning rate scheduling.

* **Convolutional Neural Networks (CNN)**
  * Treats tabular feature vectors as 1D sequences with 1D convolution operations:
    $$y_i = \sum_{k=0}^{K-1} x_{i+k} w_k$$
  * Applies MaxPooling to reduce dimensionality while retaining dominant signals.

* **Hybrid DNN + CNN**
  * Parallel DNN and CNN branches extract complementary global and local feature representations, which are concatenated before final classification.

### 4.3 Regularization Techniques

* **L2 Regularization (Ridge Penalty):**
  $$L = L_0 + \lambda \sum w^2$$
* **Dropout:** Randomly drops units during training to prevent co-adaptation and improve generalization.

---

## 5. Optimization, Tuning & Evaluation Metrics

### Hyperparameter Tuning & Training Callbacks
* **Optuna:** Automated search over learning rate, dropout rate, number of layers, hidden units, tree depth (`max_depth`), and number of estimators.
* **Callbacks:** `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint` to prevent overfitting and save best weights.

### Evaluation Metrics
* **Accuracy:**
  $$\text{Accuracy} = \frac{TP + TN}{TP + FP + TN + FN}$$
* **Precision:**
  $$\text{Precision} = \frac{TP}{TP + FP}$$
* **Recall (Sensitivity):**
  $$\text{Recall} = \frac{TP}{TP + FN}$$
* **F1-Score:**
  $$\text{F1-Score} = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
* **ROC-AUC & PR-AUC:** Threshold-independent performance across false positive rates and precision-recall trade-offs (especially informative under class imbalance).
* **Confusion Matrix:** Tracks `TP`, `TN`, `FP`, and `FN`—minimizing false negatives (`FN`) is critical in clinical screening so high-risk patients are not missed.

---

## 6. Results & Interpretation

| Model | Train Accuracy | Test Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Reg. | 91.2% | 89.5% | 0.75 | 0.70 | 0.72 |
| Random Forest | 98.1% | 92.7% | 0.88 | 0.85 | 0.86 |
| XGBoost | 99.5% | 95.3% | 0.92 | 0.91 | 0.91 |
| DNN | 98.0% | 94.8% | 0.90 | 0.89 | 0.89 |
| CNN | 97.5% | 94.5% | 0.89 | 0.88 | 0.88 |
| Hybrid DNN+CNN | 99.2% | 95.7% | 0.93 | 0.92 | 0.92 |

* **Key Takeaways:** Hybrid DNN+CNN and XGBoost capture non-linear feature interactions effectively, with STD history, smoking, age, and number of pregnancies emerging as major risk indicators.

---

## 7. Repository Structure

```text
Cervical-Cancer-Prediction/
├── Dataset.zip
├── LICENSE
├── README.md
├── cervical-cancer.ipynb
├── cervical-cancer-model.ipynb
├── logistic.joblib
├── random_forest.joblib
├── xgboost.joblib
├── best_dnn_model.h5
├── best_cervical_cancer_model_custom_dnn.h5
├── best_cnn_model.h5
├── cnn_tabular.h5
├── best_hybrid_model.h5
├── best_hybrid_fold1_model.h5
└── best_hybrid_fold4_model.h5

```

---

## 8. Installation & Usage

### 1. Clone the Repository

```bash
git clone [https://github.com/sourishdey2005/Cervical-Cancer-.git](https://github.com/sourishdey2005/Cervical-Cancer-.git)
cd Cervical-Cancer-

```

### 2. Install Dependencies

```bash
pip install pandas numpy seaborn matplotlib plotly scikit-learn xgboost lightgbm tensorflow optuna joblib

```

### 3. Run the Notebooks

```bash
jupyter notebook

```

Open `cervical-cancer.ipynb` or `cervical-cancer-model.ipynb` to reproduce preprocessing, training, evaluation, and inference with the saved `.joblib` and `.h5` models.

---

## 9. Deployment & Future Research Directions

### Deployment Considerations

* **MLOps Pipeline:** End-to-end flow covering data preprocessing, model training, validation, monitoring, and EHR (Electronic Health Record) integration.
* **Cloud & Monitoring:** Deployable on AWS SageMaker, GCP AI Platform, or Azure ML, with continuous monitoring for data/concept drift, class imbalance shifts, and performance degradation.
* **Explainability:** Use SHAP and LIME to generate local and global feature explanations for clinical decision support.

### Future Research Directions

* **Multimodal Learning:** Combine structured clinical/tabular records with imaging (such as Pap smear or colposcopy images).
* **Federated Learning:** Train models across multiple hospitals without sharing raw patient data.
* **Transfer Learning & Early Progression:** Apply pretrained CNNs to histopathological imagery and model progression across CIN stages (`CIN1` → `CIN3`).

---

## 10. References

1. World Health Organization (WHO): *Cervical Cancer Statistics*, 2020.
2. *Cervical Cancer Risk Classification Dataset* (Hospital Universitario de Caracas / Kaggle).
3. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*.
4. *Optuna: A Next-generation Hyperparameter Optimization Framework*.
5. *TensorFlow / Keras Documentation*.

```

```
