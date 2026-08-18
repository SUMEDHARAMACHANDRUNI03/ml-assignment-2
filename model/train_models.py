"""
train_models.py
----------------
Trains 5 classification models on the Breast Cancer Wisconsin (Diagnostic)
dataset, evaluates them with 6 metrics, and saves:
  - trained model objects (model/*.pkl)
  - a fitted StandardScaler (model/scaler.pkl)
  - the test split as CSV (test_data.csv) -- used for Streamlit app upload
  - a metrics comparison table (model/metrics_comparison.csv)

Dataset: Breast Cancer Wisconsin (Diagnostic)
  - Source: UCI Machine Learning Repository / scikit-learn built-in loader
  - Instances: 569
  - Features: 30 numeric features (mean/se/worst of 10 cell nuclei measurements)
  - Target: diagnosis - Malignant (0) / Benign (1)
"""

import pandas as pd
import numpy as np
import pickle
import json
import os

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
)

RANDOM_STATE = 42
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ---------------------------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------------------------
data = load_breast_cancer(as_frame=True)
X = data.data.copy()
y = data.target.copy()  # 0 = malignant, 1 = benign

print(f"Dataset shape: {X.shape[0]} instances, {X.shape[1]} features")
print(f"Class balance:\n{y.value_counts()}")

# ---------------------------------------------------------------------------
# 2. Train / test split (stratified)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Save the RAW (unscaled) test split as test_data.csv -- this is what gets
# uploaded to the Streamlit app. Scaling is applied inside the app/pipeline.
test_df = X_test.copy()
test_df["target"] = y_test.values
test_df.to_csv(os.path.join(ROOT, "test_data.csv"), index=False)
print(f"Saved test_data.csv with {test_df.shape[0]} rows")

# ---------------------------------------------------------------------------
# 3. Scale features (fit on train only)
# ---------------------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

with open(os.path.join(HERE, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)

# ---------------------------------------------------------------------------
# 4. Define models
# ---------------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "kNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Random Forest (Ensemble)": RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE
    ),
}

# ---------------------------------------------------------------------------
# 5. Train, evaluate, save
# ---------------------------------------------------------------------------
results = []
filename_map = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest (Ensemble)": "random_forest.pkl",
}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        "ML Model Name": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "AUC": round(roc_auc_score(y_test, y_proba), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1": round(f1_score(y_test, y_pred), 4),
        "MCC": round(matthews_corrcoef(y_test, y_pred), 4),
    }
    results.append(metrics)
    print(metrics)

    with open(os.path.join(HERE, filename_map[name]), "wb") as f:
        pickle.dump(model, f)

# ---------------------------------------------------------------------------
# 6. Save comparison table
# ---------------------------------------------------------------------------
results_df = pd.DataFrame(results)
results_df.to_csv(os.path.join(HERE, "metrics_comparison.csv"), index=False)

with open(os.path.join(HERE, "feature_names.json"), "w") as f:
    json.dump(list(X.columns), f)

print("\n=== Final Comparison Table ===")
print(results_df.to_string(index=False))
print("\nAll models, scaler, and metrics saved to model/ directory.")
