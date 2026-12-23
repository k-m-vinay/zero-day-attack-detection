"""
detect.py — Zero-day attack detection using ensemble + autoencoder anomaly scoring.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


class ZeroDayDetector:
    """
    Combines a supervised classifier with an autoencoder anomaly detector.

    A sample is flagged as a potential zero-day if:
      - The classifier confidence is below `conf_threshold`, OR
      - The autoencoder reconstruction error exceeds `ae_threshold`.
    """

    def __init__(
        self,
        classifier_name: str = "random_forest.pkl",
        ae_threshold: float | None = None,
        conf_threshold: float = 0.7,
    ):
        self.clf = joblib.load(os.path.join(MODELS_DIR, classifier_name))
        self.scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
        self.le     = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
        self.ae     = tf.keras.models.load_model(
            os.path.join(MODELS_DIR, "autoencoder.keras"),
            compile=False,
        )
        feat_path = os.path.join(MODELS_DIR, "feature_names.json")
        if os.path.exists(feat_path):
            with open(feat_path) as f:
                self.feature_names = json.load(f)["feature_columns"]
        else:
            self.feature_names = None

        if ae_threshold is None:
            thresh_path = os.path.join(MODELS_DIR, "autoencoder_threshold_5pct.npy")
            ae_threshold = float(np.load(thresh_path)) if os.path.exists(thresh_path) else 0.05
        self.ae_threshold   = ae_threshold
        self.conf_threshold = conf_threshold

    def preprocess(self, X: pd.DataFrame) -> np.ndarray:
        X_clean = X.copy()
        X_clean.columns = X_clean.columns.str.strip()
        if self.feature_names is not None:
            X_num = X_clean[self.feature_names].apply(pd.to_numeric, errors="coerce")
        else:
            X_num = X_clean.select_dtypes(include=[np.number])
        X_num = X_num.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return self.scaler.transform(X_num).astype(np.float32)

    def reconstruction_error(self, X_scaled: np.ndarray) -> np.ndarray:
        recon = self.ae.predict(X_scaled, verbose=0)
        return np.mean(np.power(X_scaled - recon, 2), axis=1)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        X_scaled = self.preprocess(X)

        # Classifier predictions & confidence
        proba     = self.clf.predict_proba(X_scaled)
        pred_idx  = np.argmax(proba, axis=1)
        confidence = np.max(proba, axis=1)
        pred_labels = self.le.inverse_transform(pred_idx)

        # Autoencoder anomaly score
        ae_errors = self.reconstruction_error(X_scaled)

        # Zero-day flag
        is_zero_day = (confidence < self.conf_threshold) | (ae_errors > self.ae_threshold)

        result = pd.DataFrame({
            "predicted_label":  pred_labels,
            "confidence":       confidence,
            "ae_recon_error":   ae_errors,
            "is_zero_day":      is_zero_day,
        })
        return result


def run_demo():
    """Quick demo: load unscaled test sample and run detection."""
    RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
    raw_test_path = os.path.join(RESULTS_DIR, "X_test_raw.csv")
    fallback_clean_path = os.path.join(RESULTS_DIR, "dashboard_test_100_clean.csv")
    sample_path = raw_test_path if os.path.exists(raw_test_path) else fallback_clean_path
    X_raw = pd.read_csv(sample_path)
    sample = X_raw.sample(min(500, len(X_raw)), random_state=42)

    detector = ZeroDayDetector()
    results  = detector.predict(sample)

    print(results.head(20).to_string(index=False))
    zero_days = results[results["is_zero_day"]]
    print(f"\n🚨 Potential zero-day samples: {len(zero_days)} / {len(results)}")


if __name__ == "__main__":
    run_demo()

