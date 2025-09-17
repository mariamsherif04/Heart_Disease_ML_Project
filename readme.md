# 🫀 Comprehensive Machine Learning Pipeline for Heart Disease Prediction

This repository contains a full machine learning pipeline built on the **Heart Disease UCI Dataset**. It covers the end-to-end process of data preprocessing, feature engineering, model training and evaluation, clustering analysis, hyperparameter optimization, and app deployment via Streamlit and Ngrok.

---

## 🔍 General Description

This project aims to analyze, predict, and visualize heart disease risks using both supervised and unsupervised machine learning techniques. A clean, interactive interface is developed using **Streamlit** and optionally deployed via **Ngrok** for real-time usage.

---

## Objectives

- ✅ Clean and preprocess the dataset
- ✅ Apply PCA for dimensionality reduction
- ✅ Perform feature selection using multiple techniques
- ✅ Train classification models (Logistic Regression, Decision Tree, Random Forest, SVM)
- ✅ Apply unsupervised learning (K-Means, Hierarchical Clustering)
- ✅ Tune model hyperparameters (GridSearchCV, RandomizedSearchCV)
- ✅ Deploy the final model with a **Streamlit UI** [Bonus]
- ✅ Use **Ngrok** for public access [Bonus]
- ✅ Host the project on **GitHub**

---

## Tools & Technologies

- **Language**: Python
- **Libraries**: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, TensorFlow/Keras (optional)
- **Dimensionality Reduction**: PCA
- **Feature Selection**: RFE, Chi-Square Test, Feature Importance
- **Supervised Models**: Logistic Regression, Decision Tree, Random Forest, SVM
- **Unsupervised Models**: K-Means, Hierarchical Clustering
- **Optimization**: GridSearchCV, RandomizedSearchCV
- **Deployment**: Streamlit [Bonus], Ngrok [Bonus], GitHub

---

## Pipeline Steps

### 1. Data Preprocessing
- Load and clean data
- Handle missing values
- One-hot encode categorical features
- Scale numerical features
- Perform EDA using visualizations

### 2. Dimensionality Reduction (PCA)
- Reduce feature space while preserving variance
- Visualize explained variance

### 3. Feature Selection
- Use Random Forest/XGBoost feature importance
- Apply RFE and Chi-Square tests
- Select optimal predictors

### 4. Supervised Learning (Classification)
- Train & evaluate:
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - SVM
- Metrics: Accuracy, Precision, Recall, F1-score, ROC & AUC

### 5. Unsupervised Learning (Clustering)
- K-Means (with Elbow method)
- Hierarchical Clustering (dendrogram analysis)
- Compare clustering with actual disease labels

### 6. Hyperparameter Tuning
- Use GridSearchCV & RandomizedSearchCV
- Save and export best models

### 7. Model Export
- Save final model pipeline using `joblib` or `pickle`

### 8. Streamlit UI
- Create interactive UI for health input and predictions
- Include data visualizations

### 9. Ngrok Deployment
- Deploy the app locally
- Share via Ngrok public link

---
## Model Performance Summary

| Model                | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---------------------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.8689   | 0.8750    | 0.8750 | 0.8750   | 0.9192  |
| Decision Tree       | 0.7705   | 0.7647    | 0.8125 | 0.7879   | 0.7683  |
| Random Forest       | 0.8852   | 0.9032    | 0.8750 | 0.8889   | 0.9483  |
| SVM                 | 0.8525   | 0.9259    | 0.7813 | 0.8475   | 0.9407  |

---

## 📝 Remarks

### Random Forest
- **Best overall performer** across all metrics.
- Highest **accuracy (88.5%)**, **F1 score**, and **ROC AUC (94.8%)**.
- Very high **precision (90.3%)**, meaning low false positive rate.
- Highly recommended as the **final model for deployment**.

### Logistic Regression
- Very **balanced model** with equal precision, recall, and F1 score.
- Strong **baseline model**, interpretable and stable.
- Slightly behind Random Forest in overall performance.

### SVM (Support Vector Machine)
- **Highest precision (92.6%)**, very good at avoiding false positives.
- Slightly **lower recall (78.1%)**, which may lead to more false negatives.
- Strong ROC AUC (94.1%), but not as balanced as Random Forest.

### Decision Tree
- **Lowest performing model** among the four.
- While recall is decent (81.3%), it has relatively low precision and ROC AUC.
- Tends to **overfit** on small datasets.
- Better suited when used inside ensemble methods like **Random Forest**.



