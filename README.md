# Breast Cancer Classification — ML Assignment 2

## a. Problem Statement

Breast cancer diagnosis relies on interpreting features extracted from digitized
images of breast mass tissue (from fine needle aspirate, FNA). The goal of this
project is to build and compare multiple supervised classification models that
predict whether a tumor is **Malignant** or **Benign** based on 30 numeric
features computed from cell nuclei characteristics, and to deploy an interactive
Streamlit application that lets a user upload test data, choose a model, and view
its predictions and evaluation metrics.

This is a **binary classification** problem.

## b. Dataset Description

- **Name:** Breast Cancer Wisconsin (Diagnostic) Data Set
- **Source:** UCI Machine Learning Repository (accessed via `sklearn.datasets.load_breast_cancer`, which bundles the original UCI data)
- **Instances:** 569 (≥ 500 required ✅)
- **Features:** 30 numeric features (≥ 12 required ✅) — mean, standard error, and
  "worst" (largest) value of 10 real-valued measurements per cell nucleus:
  radius, texture, perimeter, area, smoothness, compactness, concavity,
  concave points, symmetry, and fractal dimension.
- **Target variable:** `target` — `0 = Malignant`, `1 = Benign`
- **Class balance:** 212 malignant, 357 benign
- **Train/Test split:** 80% / 20%, stratified by class (random_state=42)

## c. GitHub Repository Link

https://github.com/SUMEDHARAMACHANDRUNI03/ml-assignment-2

## d. Models Used

All 5 models were trained on the **same** dataset and the **same** 80/20
stratified train/test split, with features standardized using `StandardScaler`
(fit on training data only).

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9123 | 0.9157 | 0.9559 | 0.9028 | 0.9286 | 0.8174 |
| kNN | 0.9561 | 0.9788 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| Naive Bayes | 0.9298 | 0.9868 | 0.9444 | 0.9444 | 0.9444 | 0.8492 |
| Random Forest (Ensemble) | 0.9561 | 0.9932 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |

*(Regenerate this table by running `model/train_models.py`, which writes the
same numbers to `model/metrics_comparison.csv`.)*

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Best overall performer on this dataset. The 30 features are largely linearly separable after standardization, so a simple linear decision boundary generalizes very well — highest accuracy (0.9825), F1 (0.9861), and MCC (0.9623) of all models. |
| Decision Tree | Weakest performer (Accuracy 0.9123, MCC 0.8174). A single unpruned tree overfits the training data and is sensitive to small variations in feature splits, hurting generalization compared to the ensemble and linear models. |
| kNN | Solid performance (Accuracy 0.9561) since standardized features put all measurements on comparable scales, which distance-based methods depend on. Slightly behind Logistic Regression, likely due to some class overlap in the feature space near decision boundaries. |
| Naive Bayes | Reasonable accuracy (0.9298) but its independence assumption between features is violated here (e.g., radius, perimeter, and area are highly correlated), which caps its precision/recall compared to models that can account for feature correlation. Still achieves a strong AUC (0.9868), showing good ranking ability even if the default threshold isn't optimal. |
| Random Forest (Ensemble) | Strong and stable performance (Accuracy 0.9561, AUC 0.9932) — the ensemble of 200 trees averages out the overfitting problem seen in the single Decision Tree, and ties kNN on most metrics while being more robust to noise. |
| **Overall Winner for your dataset?** | **Logistic Regression** — highest Accuracy, Precision, Recall, F1, and MCC among all 5 models, with a near-perfect AUC (0.9954). This suggests the classes are close to linearly separable once features are standardized. |

## Project Structure

```
project-folder/
│-- app.py                     # Streamlit app
│-- requirements.txt
│-- README.md
│-- test_data.csv              # held-out test split (features + target)
│-- model/
│   │-- train_models.py        # trains all 5 models + saves artifacts
│   │-- logistic_regression.pkl
│   │-- decision_tree.pkl
│   │-- knn.pkl
│   │-- naive_bayes.pkl
│   │-- random_forest.pkl
│   │-- scaler.pkl             # fitted StandardScaler
│   │-- feature_names.json
│   └-- metrics_comparison.csv
```

## How to Run Locally

```bash
pip install -r requirements.txt
python model/train_models.py     # regenerates models + test_data.csv (optional, already included)
streamlit run app.py
```

## Streamlit App Features

- CSV upload of test data (`test_data.csv`)
- Model selection dropdown (5 models)
- Display of evaluation metrics (Accuracy, AUC, Precision, Recall, F1, MCC)
- Confusion matrix heatmap and full classification report
- Side-by-side comparison table across all 5 models on the uploaded data

## Live App

🚀 **Deployed Application:** https://ml-assignment-2-w722abggk7h3zdughwdz9s.streamlit.app/

The interactive Streamlit application is now live and ready to use! You can upload test data, select a classification model, and view predictions along with detailed evaluation metrics.
> `https://<your-app-name>.streamlit.app`
