"""
evaluate.py — Evaluate all trained models and save metrics/plots to results/.
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, f1_score, accuracy_score,
)
import tensorflow as tf

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "..", "models")


def load_splits():
    X_test  = pd.read_csv(os.path.join(RESULTS_DIR, "X_test.csv"))
    y_test  = pd.read_csv(os.path.join(RESULTS_DIR, "y_test.csv")).squeeze()
    return X_test, y_test


def evaluate_classifier(name: str, model, X_test, y_test):
    X_arr  = X_test.to_numpy(dtype=np.float32) if hasattr(X_test, "to_numpy") else X_test
    y_pred = model.predict(X_arr)
    acc    = accuracy_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred, average="weighted")
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm     = confusion_matrix(y_test, y_pred)

    print(f"\n── {name} ──")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1-score : {f1:.4f}")

    # Save confusion matrix plot
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(f"{name} — Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, f"{name.replace(' ', '_')}_cm.png"), dpi=150)
    plt.close(fig)

    return {"model": name, "accuracy": acc, "f1_weighted": f1, "report": report}


def evaluate_autoencoder(X_test, threshold_percentile: float = 95.0):
    """Flag samples as anomalous when reconstruction error > threshold."""
    model = tf.keras.models.load_model(
        os.path.join(MODELS_DIR, "autoencoder.keras"),
        compile=False,
    )
    X_np  = X_test.values.astype(np.float32)
    recon = model.predict(X_np, verbose=0)
    mse   = np.mean(np.power(X_np - recon, 2), axis=1)
    thresh_path = os.path.join(MODELS_DIR, "autoencoder_threshold_5pct.npy")
    if os.path.exists(thresh_path):
        threshold = float(np.load(thresh_path))
    else:
        threshold = float(np.percentile(mse, threshold_percentile))
    anomaly_flags = (mse > threshold).astype(int)

    print(f"\n── Autoencoder ──")
    print(f"  Reconstruction error threshold: {threshold:.6f}")
    print(f"  Anomalies detected: {anomaly_flags.sum():,} / {len(anomaly_flags):,}")

    # Plot error distribution
    fig, ax = plt.subplots(figsize=(10, 4))
    clipped_mse = np.clip(mse, 0, np.percentile(mse, 99))
    ax.hist(clipped_mse, bins=100, color="steelblue", edgecolor="none")
    ax.axvline(threshold, color="red", linestyle="--", label=f"Threshold ({threshold:.4f})")
    ax.set_title("Autoencoder Reconstruction Error Distribution (clipped at 99th pct)")
    ax.set_xlabel("MSE")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "autoencoder_error_dist.png"), dpi=150)
    plt.close(fig)

    return {"model": "Autoencoder", "threshold": threshold,
            "anomalies_detected": int(anomaly_flags.sum())}


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    X_test, y_test = load_splits()
    summary = []

    for name, fname in [
        ("Random Forest", "random_forest.pkl"),
        ("XGBoost",       "xgboost.pkl"),
        ("LightGBM",      "lightgbm.pkl"),
    ]:
        model = joblib.load(os.path.join(MODELS_DIR, fname))
        result = evaluate_classifier(name, model, X_test, y_test)
        summary.append(result)

    ae_result = evaluate_autoencoder(X_test)
    summary.append(ae_result)

    # Save summary
    with open(os.path.join(RESULTS_DIR, "evaluation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n✅ Evaluation complete. Results saved to results/")


if __name__ == "__main__":
    run()

