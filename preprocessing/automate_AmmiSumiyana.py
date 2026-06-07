"""
automate_AmmiSumiyana.py
=================
Automated preprocessing pipeline untuk Heart Disease UCI dataset.
Mengkonversi tahapan eksperimen notebook menjadi fungsi otomatis.

Author  : AmmiSumiyana
Program : MSML - Pijak
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import logging

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── 1. Data Loading ────────────────────────────────────────────────────────────
def load_data(filepath: str) -> pd.DataFrame:
    """Load raw dataset dari filepath yang diberikan."""
    logger.info(f"Loading data from: {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Dataset loaded — shape: {df.shape}")
    return df


# ── 2. EDA / Validation ────────────────────────────────────────────────────────
def validate_data(df: pd.DataFrame) -> None:
    """Menampilkan ringkasan dataset dan missing values."""
    logger.info("=== Data Validation ===")
    logger.info(f"Shape       : {df.shape}")
    logger.info(f"Dtypes:\n{df.dtypes}")
    missing = df.isnull().sum()
    if missing.any():
        logger.warning(f"Missing values detected:\n{missing[missing > 0]}")
    else:
        logger.info("No missing values found.")
    logger.info(f"Class distribution:\n{df['target'].value_counts()}")


# ── 3. Handle Missing Values ───────────────────────────────────────────────────
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values: median untuk numerik, modus untuk kategorik."""
    logger.info("Handling missing values…")
    df = df.copy()

    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    if "target" in numerical_cols:
        numerical_cols.remove("target")

    # Numerical → median
    if numerical_cols:
        num_imputer = SimpleImputer(strategy="median")
        df[numerical_cols] = num_imputer.fit_transform(df[numerical_cols])
        logger.info(f"Numerical imputed (median): {numerical_cols}")

    # Categorical → most_frequent
    if categorical_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])
        logger.info(f"Categorical imputed (mode): {categorical_cols}")

    return df


# ── 4. Encode Categorical Features ────────────────────────────────────────────
def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode semua kolom bertipe object."""
    logger.info("Encoding categorical features…")
    df = df.copy()
    le = LabelEncoder()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col].astype(str))
        logger.info(f"  Encoded: {col}")
    return df


# ── 5. Feature Scaling ─────────────────────────────────────────────────────────
def scale_features(
    df: pd.DataFrame, target_col: str = "target"
) -> tuple[pd.DataFrame, pd.Series, StandardScaler]:
    """StandardScaler pada fitur; kembalikan (X_scaled, y, scaler)."""
    logger.info("Scaling features with StandardScaler…")
    X = df.drop(columns=[target_col])
    y = df[target_col]

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    logger.info(f"Scaling complete — X shape: {X_scaled.shape}")
    return X_scaled, y, scaler


# ── 6. Train-Test Split ────────────────────────────────────────────────────────
def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Stratified train-test split."""
    logger.info(f"Splitting data — test_size={test_size}, random_state={random_state}")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


# ── 7. Save Preprocessed Data ─────────────────────────────────────────────────
def save_preprocessed(
    X_train, X_test, y_train, y_test, scaler, output_dir: str
) -> None:
    """Simpan train/test CSV dan scaler ke output_dir."""
    os.makedirs(output_dir, exist_ok=True)

    train_df = X_train.copy()
    train_df["target"] = y_train.values
    train_path = os.path.join(output_dir, "train.csv")
    train_df.to_csv(train_path, index=False)
    logger.info(f"Train data saved → {train_path}")

    test_df = X_test.copy()
    test_df["target"] = y_test.values
    test_path = os.path.join(output_dir, "test.csv")
    test_df.to_csv(test_path, index=False)
    logger.info(f"Test data saved  → {test_path}")

    scaler_path = os.path.join(output_dir, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    logger.info(f"Scaler saved     → {scaler_path}")


# ── Main Pipeline ──────────────────────────────────────────────────────────────
def run_preprocessing_pipeline(
    raw_filepath: str,
    output_dir: str = "heart_disease_preprocessing",
    target_col: str = "target",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Jalankan seluruh pipeline preprocessing secara otomatis.

    Parameters
    ----------
    raw_filepath : str  — path ke file CSV raw
    output_dir   : str  — direktori output hasil preprocessing
    target_col   : str  — nama kolom target
    test_size    : float — proporsi data test
    random_state : int   — seed untuk reprodusibilitas

    Returns
    -------
    (X_train, X_test, y_train, y_test)
    """
    logger.info("=" * 55)
    logger.info("  AUTOMATED PREPROCESSING PIPELINE — START")
    logger.info("=" * 55)

    df = load_data(raw_filepath)
    validate_data(df)
    df = handle_missing_values(df)
    df = encode_categorical(df)
    X_scaled, y, scaler = scale_features(df, target_col=target_col)
    X_train, X_test, y_train, y_test = split_data(
        X_scaled, y, test_size=test_size, random_state=random_state
    )
    save_preprocessed(X_train, X_test, y_train, y_test, scaler, output_dir)

    logger.info("=" * 55)
    logger.info("  PREPROCESSING COMPLETE ✓")
    logger.info(f"  Output saved to: {output_dir}/")
    logger.info("=" * 55)

    return X_train, X_test, y_train, y_test


# ── Entry Point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    RAW_FILE = "../heart_disease_raw.csv"
    OUTPUT_DIR = "heart_disease_preprocessing"

    X_train, X_test, y_train, y_test = run_preprocessing_pipeline(
        raw_filepath=RAW_FILE,
        output_dir=OUTPUT_DIR,
    )

    print("\n✅ Preprocessing selesai!")
    print(f"   Train samples : {len(X_train)}")
    print(f"   Test samples  : {len(X_test)}")
    print(f"   Features      : {X_train.shape[1]}")
