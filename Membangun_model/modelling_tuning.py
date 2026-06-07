"""
modelling_tuning.py
===================
Melatih model dengan Hyperparameter Tuning (RandomizedSearchCV).
Menggunakan MANUAL LOGGING (bukan autolog) + minimal 2 artefak tambahan.
Menyimpan ke DagsHub untuk Advanced level.

Author  : Ammii
Program : MSML — Kriteria 2 (Advanced)
"""

import os
import json
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import dagshub
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── DagsHub / MLflow config ────────────────────────────────────────────────────
DAGSHUB_USER    = os.getenv("DAGSHUB_USER", "ammii")
DAGSHUB_REPO    = os.getenv("DAGSHUB_REPO", "MSML-HeartDisease")
EXPERIMENT_NAME = "Heart-Disease-Tuning-Advanced"
DATA_DIR        = "heart_disease_preprocessing"

# Init DagsHub (will use DAGSHUB_USER_TOKEN secret from environment)
dagshub.init(repo_owner=DAGSHUB_USER, repo_name=DAGSHUB_REPO, mlflow=True)


# ── Helpers ────────────────────────────────────────────────────────────────────
def load_data(data_dir: str):
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test  = pd.read_csv(os.path.join(data_dir, "test.csv"))
    X_train, y_train = train.drop("target", axis=1), train["target"]
    X_test,  y_test  = test.drop("target",  axis=1), test["target"]
    return X_train, X_test, y_train, y_test


def plot_confusion_matrix(y_true, y_pred, run_id: str) -> str:
    """Artifact 1 — Confusion Matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"])
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
    plt.tight_layout()
    path = f"confusion_matrix_{run_id[:8]}.png"
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_roc_curve(y_true, y_prob, run_id: str) -> str:
    """Artifact 2 — ROC Curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#2196F3", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    path = f"roc_curve_{run_id[:8]}.png"
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_feature_importance(model, feature_names, run_id: str) -> str:
    """Artifact 3 — Feature Importance bar chart."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]   # top-15
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(len(indices)), importances[indices], color="#42A5F5")
    ax.set_xticks(range(len(indices)))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=45, ha="right")
    ax.set_title("Feature Importance (Top 15)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Importance Score")
    plt.tight_layout()
    path = f"feature_importance_{run_id[:8]}.png"
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


def save_classification_report(y_true, y_pred, run_id: str) -> str:
    """Artifact 4 — Classification report JSON."""
    report = classification_report(y_true, y_pred, output_dict=True)
    path = f"classification_report_{run_id[:8]}.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    return path


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    X_train, X_test, y_train, y_test = load_data(DATA_DIR)
    feature_names = X_train.columns.tolist()

    mlflow.set_experiment(EXPERIMENT_NAME)

    # Hyperparameter search space
    param_dist = {
        "n_estimators"     : [50, 100, 200, 300],
        "max_depth"        : [5, 10, 15, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf" : [1, 2, 4],
        "max_features"     : ["sqrt", "log2", None],
        "bootstrap"        : [True, False],
    }

    base_model = RandomForestClassifier(random_state=42, n_jobs=-1)
    search = RandomizedSearchCV(
        base_model, param_dist,
        n_iter=30, cv=5, scoring="f1_weighted",
        random_state=42, n_jobs=-1, verbose=1,
    )
    print("Running RandomizedSearchCV…")
    search.fit(X_train, y_train)

    best_model  = search.best_estimator_
    best_params = search.best_params_
    cv_score    = search.best_score_
    print(f"Best CV F1 : {cv_score:.4f}")
    print(f"Best params: {best_params}")

    # Evaluate on test set
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted")
    rec  = recall_score(y_test, y_pred, average="weighted")
    f1   = f1_score(y_test, y_pred, average="weighted")
    auc  = roc_auc_score(y_test, y_prob)
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring="accuracy")

    # ── MLflow MANUAL logging ──────────────────────────────────────────────────
    with mlflow.start_run(run_name="RF_HyperparamTuning_Advanced") as run:
        run_id = run.info.run_id
        print(f"\nMLflow Run ID : {run_id}")

        # Log hyperparameters
        mlflow.log_params(best_params)
        mlflow.log_param("n_iter_search", 30)
        mlflow.log_param("cv_folds", 5)
        mlflow.log_param("scoring_metric", "f1_weighted")
        mlflow.log_param("random_state", 42)

        # Log metrics (same as autolog + extras)
        mlflow.log_metric("accuracy",          acc)
        mlflow.log_metric("precision_weighted", prec)
        mlflow.log_metric("recall_weighted",    rec)
        mlflow.log_metric("f1_score_weighted",  f1)
        mlflow.log_metric("roc_auc",            auc)
        mlflow.log_metric("best_cv_f1",         cv_score)
        mlflow.log_metric("cv_accuracy_mean",   cv_scores.mean())
        mlflow.log_metric("cv_accuracy_std",    cv_scores.std())
        mlflow.log_metric("train_size",         len(X_train))
        mlflow.log_metric("test_size",          len(X_test))
        mlflow.log_metric("n_features",         X_train.shape[1])

        # Log model
        mlflow.sklearn.log_model(best_model, "random_forest_best")

        # Log extra artifacts
        cm_path   = plot_confusion_matrix(y_test, y_pred, run_id)
        roc_path  = plot_roc_curve(y_test, y_prob, run_id)
        fi_path   = plot_feature_importance(best_model, feature_names, run_id)
        rep_path  = save_classification_report(y_test, y_pred, run_id)

        mlflow.log_artifact(cm_path,  "artifacts/plots")
        mlflow.log_artifact(roc_path, "artifacts/plots")
        mlflow.log_artifact(fi_path,  "artifacts/plots")
        mlflow.log_artifact(rep_path, "artifacts/reports")

        # Cleanup temp files
        for p in [cm_path, roc_path, fi_path, rep_path]:
            if os.path.exists(p): os.remove(p)

        print(f"\n{'='*50}")
        print("TRAINING RESULTS")
        print(f"{'='*50}")
        print(f"Accuracy  : {acc:.4f}")
        print(f"Precision : {prec:.4f}")
        print(f"Recall    : {rec:.4f}")
        print(f"F1-Score  : {f1:.4f}")
        print(f"ROC-AUC   : {auc:.4f}")
        print(f"CV Mean   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"{'='*50}")
        print("✅ All artifacts logged to DagsHub MLflow!")


if __name__ == "__main__":
    main()
