"""
Streamlit App - Breast Cancer Classification Demo
---------------------------------------------------
Upload the provided test_data.csv, pick a model from the dropdown, and see
its predictions, evaluation metrics, and confusion matrix / classification
report on your uploaded data.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os

import matplotlib.pyplot as plt
import seaborn as sns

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

st.set_page_config(page_title="Breast Cancer Classifier Demo", layout="wide")

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest (Ensemble)": "random_forest.pkl",
}


@st.cache_resource
def load_artifacts():
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "feature_names.json")) as f:
        feature_names = json.load(f)
    models = {}
    for name, fname in MODEL_FILES.items():
        with open(os.path.join(MODEL_DIR, fname), "rb") as f:
            models[name] = pickle.load(f)
    return scaler, feature_names, models


scaler, feature_names, models = load_artifacts()

st.title("🔬 Breast Cancer Classification — Model Comparison App")
st.markdown(
    """
This app demonstrates **5 classification models** trained on the
**Breast Cancer Wisconsin (Diagnostic)** dataset (30 features, 569 instances,
binary target: `0 = Malignant`, `1 = Benign`).

**Instructions:** Upload `test_data.csv` (provided in the repo) below, choose a
model, and view its predictions, evaluation metrics, and confusion matrix.
"""
)

# ---------------------------------------------------------------------------
# Sidebar - model selection
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Configuration")
selected_model_name = st.sidebar.selectbox("Select a model", list(models.keys()))
selected_model = models[selected_model_name]

st.sidebar.markdown("---")
st.sidebar.markdown("**Models available:**")
for m in models.keys():
    st.sidebar.markdown(f"- {m}")

# ---------------------------------------------------------------------------
# File upload
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader("📁 Upload test data (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("📄 Uploaded Data Preview")
    st.dataframe(df.head())

    has_target = "target" in df.columns
    missing_features = [c for c in feature_names if c not in df.columns]

    if missing_features:
        st.error(
            f"Uploaded CSV is missing required feature columns: {missing_features[:5]}"
            f"{' ...' if len(missing_features) > 5 else ''}"
        )
    else:
        X_input = df[feature_names]
        X_scaled = scaler.transform(X_input)

        y_pred = selected_model.predict(X_scaled)
        y_proba = selected_model.predict_proba(X_scaled)[:, 1]

        result_df = df.copy()
        result_df["Prediction"] = np.where(y_pred == 1, "Benign (1)", "Malignant (0)")
        result_df["Probability (Benign)"] = np.round(y_proba, 4)

        st.subheader(f"🔎 Predictions — {selected_model_name}")
        st.dataframe(result_df[["Prediction", "Probability (Benign)"]].head(20))

        # -------------------------------------------------------------
        # Metrics (only possible if ground-truth 'target' column present)
        # -------------------------------------------------------------
        if has_target:
            y_true = df["target"]

            acc = accuracy_score(y_true, y_pred)
            auc = roc_auc_score(y_true, y_proba)
            prec = precision_score(y_true, y_pred)
            rec = recall_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred)
            mcc = matthews_corrcoef(y_true, y_pred)

            st.subheader("📊 Evaluation Metrics")
            col1, col2, col3, col4, col5, col6 = st.columns(6)
            col1.metric("Accuracy", f"{acc:.4f}")
            col2.metric("AUC", f"{auc:.4f}")
            col3.metric("Precision", f"{prec:.4f}")
            col4.metric("Recall", f"{rec:.4f}")
            col5.metric("F1 Score", f"{f1:.4f}")
            col6.metric("MCC", f"{mcc:.4f}")

            # Confusion matrix
            st.subheader("🧩 Confusion Matrix")
            cm = confusion_matrix(y_true, y_pred)
            fig, ax = plt.subplots(figsize=(4, 3.2))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Malignant (0)", "Benign (1)"],
                yticklabels=["Malignant (0)", "Benign (1)"],
                ax=ax,
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

            # Classification report
            st.subheader("📋 Classification Report")
            report = classification_report(
                y_true, y_pred, target_names=["Malignant (0)", "Benign (1)"], output_dict=True
            )
            st.dataframe(pd.DataFrame(report).transpose().round(4))
        else:
            st.info(
                "No `target` column found in the uploaded CSV — showing predictions only. "
                "Upload `test_data.csv` (which includes the target column) to see full metrics."
            )

        # -------------------------------------------------------------
        # Compare all models side-by-side (if target present)
        # -------------------------------------------------------------
        if has_target:
            st.subheader("🏆 All-Models Comparison on Uploaded Data")
            comparison_rows = []
            for name, m in models.items():
                yp = m.predict(X_scaled)
                ypr = m.predict_proba(X_scaled)[:, 1]
                comparison_rows.append(
                    {
                        "Model": name,
                        "Accuracy": round(accuracy_score(y_true, yp), 4),
                        "AUC": round(roc_auc_score(y_true, ypr), 4),
                        "Precision": round(precision_score(y_true, yp), 4),
                        "Recall": round(recall_score(y_true, yp), 4),
                        "F1": round(f1_score(y_true, yp), 4),
                        "MCC": round(matthews_corrcoef(y_true, yp), 4),
                    }
                )
            comp_df = pd.DataFrame(comparison_rows).set_index("Model")
            st.dataframe(comp_df.style.highlight_max(axis=0, color="lightgreen"))
else:
    st.info("👆 Upload `test_data.csv` from the repository to get started.")

st.markdown("---")
st.caption(
    "ML Assignment 2 — Machine Learning | M.Tech (AIML/DSE), BITS Pilani WILP"
)
