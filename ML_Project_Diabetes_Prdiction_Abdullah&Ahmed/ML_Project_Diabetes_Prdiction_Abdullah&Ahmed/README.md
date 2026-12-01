# Predicting Diabetes from CDC Health Indicators

Members: Muhammad Abdullah Shafi, Muhammad Ahmed
Course / Instructor: Sir Mudassar

## Overview
A low-cost diabetes **screening** model that flags people likely to have
prediabetes/diabetes using only simple survey answers (no blood tests).
It is a binary classification problem on the CDC BRFSS 2015 dataset
(UCI id 891, about 254k respondents, 21 features).

## How to Run
1. Python 3.9+ is recommended.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Open `ML_Project.ipynb` in Jupyter or Google Colab and choose
   **Run all**. The dataset is downloaded automatically through `ucimlrepo`,
   so an internet connection is needed on the first run.
4. A fixed random seed (`RANDOM_STATE = 42`) makes the results reproducible.

## Workflow
Data loading → EDA → Preprocessing → Stratified 70/30 split → Baseline →
8 ML models → Hyperparameter tuning → Evaluation → Threshold tuning →
Error analysis → Feature importance → Conclusion

**Preprocessing (no data leakage):** removed 24,206 duplicate rows before the
split, added 3 engineered features, and learned BMI winsorizing (1st-99th
percentile) and standard scaling on the training data only, inside a
Pipeline. Class imbalance is handled with a stratified split and class
weights (no synthetic data).

**Models:** Dummy baseline, Logistic Regression, Decision Tree, Random Forest,
Linear SVM, KNN, Gaussian Naive Bayes, Gradient Boosting (HistGB), XGBoost.
Logistic Regression, Random Forest, Gradient Boosting and XGBoost were tuned
with RandomizedSearchCV (3-fold stratified CV, ROC-AUC scoring).

## Key Results (test set)
| Model | Recall | Precision | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Baseline (Dummy) | 0.000 | 0.000 | 0.500 | 0.153 |
| Logistic Regression (Tuned) | 0.763 | 0.321 | 0.812 | 0.424 |
| **XGBoost (Tuned), best** | 0.790 | 0.317 | **0.818** | **0.443** |

The best model was selected by cross-validation, not by the test set.

**Screening threshold:** lowering the threshold to 0.4153 (maximum F2 on
out-of-fold training predictions) raises recall from 0.790 to **0.865**, at
the cost of precision (0.286) and specificity (0.610).

## Main Findings
- Accuracy is misleading: the dummy model scores about 85% but detects no
  diabetic. We focus on recall, F1, ROC-AUC and PR-AUC.
- All real models reach a similar AUC of about 0.81-0.82, so the limit comes
  from the information in the data, not the algorithm. Tuning changed AUC by
  less than 0.001.
- Most important features: **GenHlth, BMI, Age, CardioRiskCount**.
- The model misses more diabetics among younger people and those reporting
  good health. It is a screening aid, not a diagnostic tool.

## Limitations
Self-reported 2015 US survey data; no blood glucose or family history;
prediabetes and diabetes are merged into one class.

## Dataset
CDC Diabetes Health Indicators, UCI Machine Learning Repository (id 891).
See `Dataset/Dataset_Information.txt`.
