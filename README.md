# Credit Risk Modelling – Probability of Default (PD)

## Overview
This project demonstrates the full-cycle development of Probability of Default (PD) models using both traditional statistical and machine learning approaches. The objective is to assess and compare model performance, interpretability, and practical applicability in a credit risk context.

Two models were developed:
- **Champion model:** Logistic Regression (interpretable, regulatory-aligned)
- **Challenger model:** LightGBM (non-linear, higher predictive power)

The project follows a structured modelling workflow including data preparation, feature engineering, feature selection, model development, validation, and interpretability analysis.

---

## Data
The dataset is Home Credit Default Risk dataset from kaggle, which represents a retail credit portfolio with customer-level data.
Dataset: kaggle.com/competitions/home-credit-default-risk/data

Key characteristics:
- Mixed numerical and categorical variables  
- Missing values and outliers present  
- Binary target variable indicating default (1 = default, 0 = non-default)  

---

## Methodology

### 1. EDA & Data Cleaning & Preprocessing
- Explored data comprehensively
- Handled missing values and outliers
- Standardised variable formats
- Performed train/test split for out-of-sample validation

---

### 2. Feature Engineering & Selection

#### Logistic Regression (Champion Model)
- Applied Weight of Evidence (WoE) transformation for feature engineering  
- Evaluated variable predictive power using Information Value (IV)  
- Assessed multicollinearity using Variance Inflation Factor (VIF)  
- Selected features balancing statistical significance and interpretability  

#### LightGBM (Challenger Model)
- Performed feature selection using feature importance metrics  
- Applied SHAP values to refine feature relevance and understand variable contribution  

---

### 3. Model Development

#### Logistic Regression (Champion Model)
- Built as benchmark model aligned with traditional credit risk modelling practices  
- Focused on interpretability and stability  

#### LightGBM (Challenger Model)
- Captured non-linear relationships and feature interactions  
- Tuned hyperparameters using Bayesian Optimization  

---

### 4. Model Validation
- Evaluated model performance using:
  - ROC-AUC  
  - KS statistic
  - Confusion matrix
  - Precision / Recall
- Compared performance on training and test datasets  
- Assessed potential overfitting and model robustness  

**Performance summary:**
- Logistic Regression (Champion): ROC-AUC = 0.73 
- LightGBM (Challenger): ROC-AUC = 0.75

---

### 5. Model Interpretability
- Logistic Regression: interpreted via model coefficients and WoE-transformed variables  
- LightGBM: applied SHAP analysis to explain feature contributions and enhance interpretability  

---

## Key Insights
- Logistic Regression provides strong interpretability and aligns with regulatory expectations  
- LightGBM improves predictive performance by capturing non-linear effects  
- There is a clear trade-off between interpretability and predictive power, requiring judgement depending on use case  

---

## Tools & Technologies
- Python (Pandas, NumPy, Scikit-learn, LightGBM, SHAP, Matplotlib, Scikit-optimize, scorecardpy)  
- Jupyter Notebook  

---


## Disclaimer
This project is for educational and demonstration purposes only and does not represent production models or real business decisions.
