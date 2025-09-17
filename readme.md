# Machine Learning Pipeline for Heart Disease Prediction

This repository contains a complete machine learning pipeline built on the **Heart Disease UCI Dataset**. It covers the end-to-end process of data preprocessing, feature engineering, model training and evaluation, clustering analysis, hyperparameter optimization, and application deployment using Streamlit and Ngrok.



## General Description

The project analyzes, predicts, and visualizes heart disease risks using both supervised and unsupervised machine learning techniques. A clean, interactive interface is developed using **Streamlit**, with optional deployment via **Ngrok** for real-time usage.



## Objectives

* Clean and preprocess the dataset
* Apply PCA for dimensionality reduction
* Perform feature selection using multiple techniques
* Train classification models (Logistic Regression, Decision Tree, Random Forest, SVM)
* Apply unsupervised learning (K-Means, Hierarchical Clustering)
* Tune model hyperparameters (GridSearchCV, RandomizedSearchCV)
* Deploy the final model with a **Streamlit UI** \[Bonus]
* Use **Ngrok** for public access \[Bonus]
* Host the project on **GitHub**

---

## Tools & Technologies

* **Language**: Python
* **Libraries**: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, TensorFlow/Keras (optional)
* **Dimensionality Reduction**: PCA
* **Feature Selection**: RFE, Chi-Square Test, Feature Importance
* **Supervised Models**: Logistic Regression, Decision Tree, Random Forest, SVM
* **Unsupervised Models**: K-Means, Hierarchical Clustering
* **Optimization**: GridSearchCV, RandomizedSearchCV
* **Deployment**: Streamlit \[Bonus], Ngrok \[Bonus], GitHub

---

## Pipeline Steps

### 1. Data Preprocessing

* Load and clean data
* Handle missing values
* One-hot encode categorical features
* Scale numerical features
* Perform exploratory data analysis (EDA) with visualizations

### 2. Dimensionality Reduction (PCA)

* Reduce feature space while preserving variance
* Visualize explained variance

### 3. Feature Selection

* Use Random Forest/XGBoost feature importance
* Apply RFE and Chi-Square tests
* Select optimal predictors

### 4. Supervised Learning (Classification)

* Train and evaluate:

  * Logistic Regression
  * Decision Tree
  * Random Forest
  * SVM
* Metrics: Accuracy, Precision, Recall, F1-score, ROC & AUC

### 5. Unsupervised Learning (Clustering)

* K-Means (with Elbow method)
* Hierarchical Clustering (dendrogram analysis)
* Compare clustering with actual disease labels

### 6. Hyperparameter Tuning

* Use GridSearchCV & RandomizedSearchCV
* Save and export best models

### 7. Model Export

* Save final model pipeline using `joblib` or `pickle`

### 8. Streamlit UI

* Create an interactive UI for health input and predictions
* Include data visualizations

### 9. Ngrok Deployment

* Deploy the app locally
* Share via Ngrok public link



## Model Performance Summary

| Model               | Accuracy | Precision | Recall | F1 Score | ROC AUC |
| ------------------- | -------- | --------- | ------ | -------- | ------- |
| Logistic Regression | 0.8689   | 0.8750    | 0.8750 | 0.8750   | 0.9192  |
| Decision Tree       | 0.7705   | 0.7647    | 0.8125 | 0.7879   | 0.7683  |
| Random Forest       | 0.8852   | 0.9032    | 0.8750 | 0.8889   | 0.9483  |
| SVM                 | 0.8525   | 0.9259    | 0.7813 | 0.8475   | 0.9407  |



## Remarks

### Random Forest

* **Best overall performer** across all metrics.
* Highest accuracy (88.5%), F1 score, and ROC AUC (94.8%).
* Very high precision (90.3%), indicating a low false positive rate.
* Recommended as the final model for deployment.

### Logistic Regression

* Balanced model with equal precision, recall, and F1 score.
* Strong baseline model, interpretable and stable.
* Slightly behind Random Forest in overall performance.

### SVM (Support Vector Machine)

* Highest precision (92.6%), effective at minimizing false positives.
* Slightly lower recall (78.1%), leading to more false negatives.
* Strong ROC AUC (94.1%) but less balanced than Random Forest.

### Decision Tree

* Lowest performing model among the four.
* While recall is decent (81.3%), precision and ROC AUC are relatively low.
* Tends to overfit on small datasets.
* Better suited when used inside ensemble methods such as Random Forest.
