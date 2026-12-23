"""
train_classifiers.py — Train Random Forest, XGBoost, and LightGBM classifiers
on the preprocessed splits in results/ without modifying models/scaler.pkl or
models/autoencoder.keras.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def train_and_save():
    """Load preprocessed training splits and save trained classifiers."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    X_train = pd.read_csv(os.path.join(RESULTS_DIR, "X_train.csv")).to_numpy(dtype=np.float32)
    y_train = pd.read_csv(os.path.join(RESULTS_DIR, "y_train.csv")).squeeze()

    n_classes = int(y_train.nunique())
    print(f"Training classifiers on {len(X_train):,} rows across {n_classes} classes...")

    models = {
        "random_forest.pkl": RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            n_jobs=-1,
            random_state=42,
        ),
        "xgboost.pkl": XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            n_jobs=-1,
            random_state=42,
            eval_metric="mlogloss",
        ),
        "lightgbm.pkl": LGBMClassifier(
            n_estimators=200,
            max_depth=8,
            num_leaves=31,
            learning_rate=0.03,
            min_child_samples=5,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        ),
    }

    for filename, clf in models.items():
        print(f"  Training {filename} ...")
        clf.fit(X_train, y_train)
        out_path = os.path.join(MODELS_DIR, filename)
        joblib.dump(clf, out_path)
        print(f"  ✔ Saved {out_path}")


if __name__ == "__main__":
    train_and_save()
