"""
preprocess.py — Data cleaning, feature engineering, and train/test splitting
for the CICIDS 2017 dataset.
"""

import os
import glob
import json
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "..", "models")


def load_all_csvs(dataset_dir: str = DATASET_DIR) -> pd.DataFrame:
    """Load and concatenate all CICIDS CSV files."""
    csv_files = sorted(glob.glob(os.path.join(dataset_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {dataset_dir}")
    frames = []
    for f in csv_files:
        print(f"  Loading {os.path.basename(f)} ...")
        df = pd.read_csv(f, encoding="utf-8", low_memory=False)
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    print(f"Total records loaded: {len(combined):,}")
    return combined


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Strip column names and labels, clean infinities, drop NaNs & duplicates."""
    df.columns = df.columns.str.strip()
    if "Label" in df.columns:
        df["Label"] = df["Label"].astype(str).str.strip()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    rate_cols = [c for c in ["Flow Bytes/s", "Flow Packets/s"] if c in df.columns]
    if rate_cols:
        df[rate_cols] = df[rate_cols].fillna(0.0)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    print(f"Records after cleaning: {len(df):,}")
    return df


def balance_classes(df: pd.DataFrame, max_per_class: int, label_col: str = "Label", random_state: int = 42) -> pd.DataFrame:
    """Cap majority classes to at most `max_per_class` rows while preserving rare classes."""
    parts = []
    for _, grp in df.groupby(label_col, sort=False):
        if len(grp) > max_per_class:
            parts.append(grp.sample(n=max_per_class, random_state=random_state))
        else:
            parts.append(grp)
    return pd.concat(parts, ignore_index=True)


def encode_labels(df: pd.DataFrame, label_col: str = "Label") -> tuple[pd.DataFrame, LabelEncoder]:
    """Encode the attack label column to integers."""
    le = LabelEncoder()
    df[label_col] = le.fit_transform(df[label_col].astype(str))
    print(f"Classes: {list(le.classes_)}")
    return df, le


def split_and_scale(
    df: pd.DataFrame,
    label_col: str = "Label",
    test_size: float = 0.2,
    random_state: int = 42,
    existing_scaler=None,
):
    """Split into train/test and apply StandardScaler (reusing `existing_scaler` if provided)."""
    feat_path = os.path.join(MODELS_DIR, "feature_names.json")
    if os.path.exists(feat_path):
        with open(feat_path) as f:
            expected_cols = json.load(f)["feature_columns"]
        X = df[expected_cols].copy()
    else:
        X = df.drop(columns=[label_col]).select_dtypes(include=[np.number])

    y = df[label_col]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if existing_scaler is not None and getattr(existing_scaler, "n_features_in_", None) == X_train_raw.shape[1]:
        scaler = existing_scaler
        X_train = pd.DataFrame(scaler.transform(X_train_raw), columns=X.columns)
    else:
        scaler = StandardScaler()
        X_train = pd.DataFrame(scaler.fit_transform(X_train_raw), columns=X.columns)

    X_test = pd.DataFrame(scaler.transform(X_test_raw), columns=X.columns)
    return X_train, X_test, X_test_raw.reset_index(drop=True), y_train, y_test, scaler


def run(max_per_class: int | None = None, force_refit_scaler: bool = False):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR,  exist_ok=True)

    print("=== Loading Data ===")
    df = load_all_csvs()

    print("\n=== Cleaning ===")
    df = clean(df)

    if max_per_class is not None:
        print(f"\n=== Sampling up to {max_per_class:,} rows per class ===")
        df = balance_classes(df, max_per_class=max_per_class)
        print(f"Records after class cap: {len(df):,}")

    print("\n=== Encoding Labels ===")
    df, le = encode_labels(df)

    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    existing_scaler = None
    if not force_refit_scaler and os.path.exists(scaler_path):
        existing_scaler = joblib.load(scaler_path)
        print("\n=== Splitting & Scaling (preserving existing models/scaler.pkl) ===")
    else:
        print("\n=== Splitting & Scaling (fitting new StandardScaler) ===")

    X_train, X_test, X_test_raw, y_train, y_test, scaler = split_and_scale(
        df, existing_scaler=existing_scaler
    )

    # Save processed splits
    X_train.to_csv(   os.path.join(RESULTS_DIR, "X_train.csv"),    index=False)
    X_test.to_csv(    os.path.join(RESULTS_DIR, "X_test.csv"),     index=False)
    X_test_raw.to_csv(os.path.join(RESULTS_DIR, "X_test_raw.csv"), index=False)
    y_train.to_csv(   os.path.join(RESULTS_DIR, "y_train.csv"),    index=False)
    y_test.to_csv(    os.path.join(RESULTS_DIR, "y_test.csv"),     index=False)

    if existing_scaler is None or force_refit_scaler:
        joblib.dump(scaler, scaler_path)
    joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.pkl"))

    print("\n✅ Preprocessing complete. Artifacts saved to results/ and models/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess CICIDS2017 CSVs for supervised models.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap on rows per class.")
    parser.add_argument("--refit-scaler", action="store_true", help="Force refitting models/scaler.pkl.")
    args = parser.parse_args()
    run(max_per_class=args.max_per_class, force_refit_scaler=args.refit_scaler)

