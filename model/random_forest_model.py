"""
Random Forest Model
---
Trains a Random Forest ensemble classifier on the Breast Cancer Wisconsin dataset.
"""

import pandas as pd
import numpy as np
import pickle
import json
import os

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
)

RANDOM_STATE = 42
HERE = os.path.dirname(os.path.abspath(__file__))

# Load dataset
data = load_breast_cancer(as_frame=True)
X = data.data.copy()
y = data.target.copy()

print("=" * 70)
print("RANDOM FOREST MODEL - Breast Cancer Classification")
print("=" * 70)
print(f"\nDataset: {X.shape[0]} instances, {X.shape[1]} features")
print(f"Class distribution:\n{y.value_counts()}\n")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model (200 trees)
model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
mcc = matthews_corrcoef(y_test, y_pred)

print("Model Performance (n_estimators=200):")
print(f"  Accuracy:  {accuracy:.4f}")
print(f"  AUC:       {auc:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1 Score:  {f1:.4f}")
print(f"  MCC:       {mcc:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Malignant", "Benign"]))

# Feature importance
print("\nTop 10 Important Features:")
feature_importance = pd.Series(model.feature_importances_, index=X.columns)
print(feature_importance.sort_values(ascending=False).head(10))

# Save model
with open(os.path.join(HERE, "random_forest.pkl"), "wb") as f:
    pickle.dump(model, f)
print(f"\n✓ Model saved to: random_forest.pkl")
