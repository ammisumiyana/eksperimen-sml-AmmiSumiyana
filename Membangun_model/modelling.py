"""
modelling.py
============
Melatih model Random Forest menggunakan MLflow autolog.
Menyimpan artefak ke MLflow Tracking UI (localhost).

Author  : Ammii
Program : MSML — Kriteria 2 (Basic)
"""

import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report,
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Config ─────────────────────────────────────────────────────────────────────
TRACKING_URI    = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Heart-Disease-Classification"
DATA_DIR        = "heart_disease_preprocessing"

# ── MLflow setup ───────────────────────────────────────────────────────────────
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)


def load_data(data_dir: str):
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test  = pd.read_csv(os.path.join(data_dir, "test.csv"))
    X_train, y_train = train.drop("target", axis=1), train["target"]
    X_test,  y_test  = test.drop("target",  axis=1), test["target"]
    print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def main():
    X_train, X_test, y_train, y_test = load_data(DATA_DIR)

    # Enable autolog
    mlflow.sklearn.autolog()

    with mlflow.start_run(run_name="RandomForest_autolog") as run:
        print(f"MLflow Run ID: {run.info.run_id}")

        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        print("\n=== Evaluation Metrics ===")
        print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
        print(f"Precision : {precision_score(y_test, y_pred, average='weighted'):.4f}")
        print(f"Recall    : {recall_score(y_test, y_pred, average='weighted'):.4f}")
        print(f"F1-Score  : {f1_score(y_test, y_pred, average='weighted'):.4f}")

        print(f"\nRun saved at: {TRACKING_URI}/#/experiments/")
        print("✅ Training complete!")


if __name__ == "__main__":
    main()
