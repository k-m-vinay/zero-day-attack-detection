"""
synthetic_pipeline.py — Reproducible 5-feature synthetic network-flow anomaly
detection pipeline (Isolation Forest, One-Class SVM, Autoencoder MLPRegressor,
and calibrated Hybrid detector) matching the project report configuration.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

RANDOM_SEED = 42
TRAIN_COUNT = 1500
CALIBRATION_COUNT = 400
TEST_NORMAL_COUNT = 600
TEST_BURST_COUNT = 120
TEST_SPARSE_COUNT = 120
TOTAL_TEST_COUNT = TEST_NORMAL_COUNT + TEST_BURST_COUNT + TEST_SPARSE_COUNT

MAX_UPLOAD_BYTES = 256 * 1024 * 1024  # 256 MiB
BATCH_SIZE = 8192

FEATURE_SPECS = [
    ("Duration (ms)", "duration_ms"),
    ("Packets", "packet_count"),
    ("Bytes per packet", "bytes_per_packet"),
    ("Interarrival (ms)", "interarrival_ms"),
    ("Inbound share", "inbound_share"),
]
FEATURE_LABELS = [spec[0] for spec in FEATURE_SPECS]
FEATURE_KEYS = [spec[1] for spec in FEATURE_SPECS]

HEADER_ALIASES: dict[str, str] = {}
for label, key in FEATURE_SPECS:
    HEADER_ALIASES[label.lower()] = label
    HEADER_ALIASES[key.lower()] = label
HEADER_ALIASES["inbound share (0 to 1)"] = "Inbound share"
HEADER_ALIASES["packets"] = "Packets"
HEADER_ALIASES["duration"] = "Duration (ms)"


def _generate_normal(rng: np.random.Generator, n: int) -> np.ndarray:
    packets = np.clip(rng.normal(50.0, 14.0, size=n), 18.0, 100.0).round()
    interarrival = np.clip(rng.normal(2.2, 0.65, size=n), 0.7, 5.5)
    duration = np.clip(packets * interarrival * rng.normal(1.0, 0.08, size=n), 25.0, 320.0)
    bytes_per_pkt = np.clip(rng.normal(500.0, 95.0, size=n), 180.0, 950.0)
    inbound = np.clip(rng.normal(0.50, 0.10, size=n), 0.10, 0.90)
    return np.column_stack([duration, packets, bytes_per_pkt, interarrival, inbound])


def _generate_burst(rng: np.random.Generator, n: int) -> np.ndarray:
    packets = np.clip(rng.normal(60.0, 12.0, size=n), 25.0, 110.0).round()
    interarrival = np.clip(rng.normal(1.15, 0.30, size=n), 0.4, 2.5)
    duration = np.clip(packets * interarrival * rng.normal(0.90, 0.08, size=n), 15.0, 180.0)
    bytes_per_pkt = np.clip(rng.normal(590.0, 110.0, size=n), 150.0, 1100.0)
    inbound = np.clip(rng.normal(0.36, 0.11, size=n), 0.05, 0.95)
    return np.column_stack([duration, packets, bytes_per_pkt, interarrival, inbound])


def _generate_sparse(rng: np.random.Generator, n: int) -> np.ndarray:
    packets = np.clip(rng.normal(10.0, 4.0, size=n), 4.0, 28.0).round()
    interarrival = np.clip(rng.normal(8.0, 4.0, size=n), 2.5, 28.0)
    duration = np.clip(packets * interarrival * rng.normal(1.0, 0.10, size=n), 30.0, 380.0)
    bytes_per_pkt = np.clip(rng.normal(480.0, 110.0, size=n), 150.0, 1000.0)
    inbound = np.clip(rng.normal(0.52, 0.12, size=n), 0.05, 0.95)
    return np.column_stack([duration, packets, bytes_per_pkt, interarrival, inbound])


def _calibration_percentiles(cal_raw: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Map each raw anomaly score to its empirical percentile rank in calibration."""
    sorted_cal = np.sort(cal_raw)
    idx = np.searchsorted(sorted_cal, values, side="right")
    return idx / float(len(sorted_cal))


@dataclass
class SyntheticBundle:
    scaler: StandardScaler
    iso_forest: IsolationForest
    oc_svm: OneClassSVM
    autoencoder: MLPRegressor
    iso_cal_raw: np.ndarray
    svm_cal_raw: np.ndarray
    ae_cal_raw: np.ndarray
    hybrid_alert_threshold: float
    hybrid_high_threshold: float

    def score_batch(self, X_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X_scaled = self.scaler.transform(X_raw)
        iso_raw = -self.iso_forest.decision_function(X_scaled)
        svm_raw = -self.oc_svm.decision_function(X_scaled)
        ae_recon = self.autoencoder.predict(X_scaled)
        ae_raw = np.mean(np.square(X_scaled - ae_recon), axis=1)

        iso_pct = _calibration_percentiles(self.iso_cal_raw, iso_raw)
        svm_pct = _calibration_percentiles(self.svm_cal_raw, svm_raw)
        ae_pct = _calibration_percentiles(self.ae_cal_raw, ae_raw)
        hybrid = 0.50 * iso_pct + 0.50 * ae_pct
        return iso_pct, svm_pct, ae_pct, hybrid

    def classify_risk(self, scores: np.ndarray) -> np.ndarray:
        return np.where(
            scores > self.hybrid_high_threshold,
            "High",
            np.where(scores > self.hybrid_alert_threshold, "Medium", "Low"),
        )


def run_synthetic_experiment(save_outputs: bool = True) -> tuple[SyntheticBundle, dict[str, Any], pd.DataFrame]:
    """Generate synthetic splits, fit all detectors, calibrate thresholds, and record results."""
    rng = np.random.default_rng(RANDOM_SEED)

    X_train = _generate_normal(rng, TRAIN_COUNT)
    X_cal = _generate_normal(rng, CALIBRATION_COUNT)
    X_test_norm = _generate_normal(rng, TEST_NORMAL_COUNT)
    X_test_burst = _generate_burst(rng, TEST_BURST_COUNT)
    X_test_sparse = _generate_sparse(rng, TEST_SPARSE_COUNT)

    X_test = np.vstack([X_test_norm, X_test_burst, X_test_sparse])
    y_test = np.array([0] * TEST_NORMAL_COUNT + [1] * (TEST_BURST_COUNT + TEST_SPARSE_COUNT))
    profiles = (
        ["Normal"] * TEST_NORMAL_COUNT
        + ["Burst profile"] * TEST_BURST_COUNT
        + ["Sparse-flow profile"] * TEST_SPARSE_COUNT
    )
    flow_ids = [f"F-{i:04d}" for i in range(1, TOTAL_TEST_COUNT + 1)]

    scaler = StandardScaler().fit(X_train)
    Xs_train = scaler.transform(X_train)
    Xs_cal = scaler.transform(X_cal)

    iso = IsolationForest(n_estimators=120, random_state=RANDOM_SEED).fit(Xs_train)
    svm = OneClassSVM(kernel="rbf", nu=0.05).fit(Xs_train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ae = MLPRegressor(
            hidden_layer_sizes=(12, 2, 12),
            max_iter=240,
            random_state=RANDOM_SEED,
        ).fit(Xs_train, Xs_train)

    iso_cal_raw = -iso.decision_function(Xs_cal)
    svm_cal_raw = -svm.decision_function(Xs_cal)
    ae_cal_raw = np.mean(np.square(Xs_cal - ae.predict(Xs_cal)), axis=1)

    iso_cal_pct = _calibration_percentiles(iso_cal_raw, iso_cal_raw)
    svm_cal_pct = _calibration_percentiles(svm_cal_raw, svm_cal_raw)
    ae_cal_pct = _calibration_percentiles(ae_cal_raw, ae_cal_raw)
    hybrid_cal = 0.50 * iso_cal_pct + 0.50 * ae_cal_pct

    hybrid_alert_th = float(np.percentile(hybrid_cal, 95))
    hybrid_high_th = float(np.percentile(hybrid_cal, 99))

    bundle = SyntheticBundle(
        scaler=scaler,
        iso_forest=iso,
        oc_svm=svm,
        autoencoder=ae,
        iso_cal_raw=iso_cal_raw,
        svm_cal_raw=svm_cal_raw,
        ae_cal_raw=ae_cal_raw,
        hybrid_alert_threshold=hybrid_alert_th,
        hybrid_high_threshold=hybrid_high_th,
    )

    iso_te, svm_te, ae_te, hybrid_te = bundle.score_batch(X_test)

    iso_th = float(np.percentile(iso_cal_pct, 95))
    svm_th = float(np.percentile(svm_cal_pct, 95))
    ae_th = float(np.percentile(ae_cal_pct, 95))

    model_rows = []
    for name, cal_scores, te_scores, th in [
        ("Isolation Forest", iso_cal_pct, iso_te, iso_th),
        ("One-Class SVM", svm_cal_pct, svm_te, svm_th),
        ("Autoencoder", ae_cal_pct, ae_te, ae_th),
        ("Hybrid", hybrid_cal, hybrid_te, hybrid_alert_th),
    ]:
        preds = (te_scores > th).astype(int)
        fp = int(((preds == 1) & (y_test == 0)).sum())
        model_rows.append(
            {
                "Model": name,
                "Alert threshold": round(th, 3),
                "Precision": round(float(precision_score(y_test, preds)) * 100.0, 1),
                "Recall": round(float(recall_score(y_test, preds)) * 100.0, 1),
                "F1": round(float(f1_score(y_test, preds)) * 100.0, 1),
                "False positives": fp,
                "ROC AUC": round(float(roc_auc_score(y_test, te_scores)), 3),
                "Average precision": round(float(average_precision_score(y_test, te_scores)) * 100.0, 1),
                "Calibration alerts": int((cal_scores > th).sum()),
            }
        )

    hybrid_preds = (hybrid_te > hybrid_alert_th).astype(int)
    hybrid_risks = bundle.classify_risk(hybrid_te)
    cm = confusion_matrix(y_test, hybrid_preds)
    tn, fp_cnt, fn_cnt, tp_cnt = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    burst_mask = np.array(profiles) == "Burst profile"
    sparse_mask = np.array(profiles) == "Sparse-flow profile"
    burst_recall = float(hybrid_preds[burst_mask].mean() * 100.0)
    sparse_recall = float(hybrid_preds[sparse_mask].mean() * 100.0)

    high_count = int((hybrid_risks == "High").sum())
    medium_count = int((hybrid_risks == "Medium").sum())
    total_alerts = high_count + medium_count

    alerts_df = pd.DataFrame(
        {
            "Flow": flow_ids,
            "Risk": hybrid_risks,
            "Score": np.round(hybrid_te, 4),
            "Test profile": profiles,
            "Duration (ms)": np.round(X_test[:, 0], 1),
            "Packets": X_test[:, 1].astype(int),
            "Bytes per packet": np.round(X_test[:, 2], 1),
            "Interarrival (ms)": np.round(X_test[:, 3], 2),
            "Inbound share": np.round(X_test[:, 4], 3),
        }
    )
    alert_queue_df = (
        alerts_df[alerts_df["Risk"].isin(["High", "Medium"])]
        .sort_values(["Score", "Flow"], ascending=[False, True])
        .reset_index(drop=True)
    )

    hybrid_summary = next(r for r in model_rows if r["Model"] == "Hybrid")
    experiment = {
        "seed": RANDOM_SEED,
        "splits": {
            "training": TRAIN_COUNT,
            "calibration": CALIBRATION_COUNT,
            "test_total": TOTAL_TEST_COUNT,
            "test_normal": TEST_NORMAL_COUNT,
            "test_burst": TEST_BURST_COUNT,
            "test_sparse": TEST_SPARSE_COUNT,
            "test_shifted": TEST_BURST_COUNT + TEST_SPARSE_COUNT,
        },
        "thresholds": {
            "hybrid_alert": round(hybrid_alert_th, 4),
            "hybrid_high": round(hybrid_high_th, 4),
            "iso_alert": round(iso_th, 4),
            "svm_alert": round(svm_th, 4),
            "ae_alert": round(ae_th, 4),
        },
        "hybrid_metrics": {
            "test_flows": TOTAL_TEST_COUNT,
            "normal_flows": TEST_NORMAL_COUNT,
            "shifted_flows": TEST_BURST_COUNT + TEST_SPARSE_COUNT,
            "total_alerts": total_alerts,
            "high_alerts": high_count,
            "medium_alerts": medium_count,
            "precision_pct": hybrid_summary["Precision"],
            "recall_pct": hybrid_summary["Recall"],
            "f1_pct": hybrid_summary["F1"],
            "average_precision_pct": hybrid_summary["Average precision"],
            "roc_auc": hybrid_summary["ROC AUC"],
            "fpr_pct": round(fp_cnt / TEST_NORMAL_COUNT * 100.0, 1),
            "confusion_matrix": {"tn": tn, "fp": fp_cnt, "fn": fn_cnt, "tp": tp_cnt},
            "burst_recall_pct": round(burst_recall, 1),
            "sparse_recall_pct": round(sparse_recall, 1),
        },
        "model_comparison": model_rows,
        "ae_n_iter": int(ae.n_iter_),
    }

    if save_outputs:
        os.makedirs(MODELS_DIR, exist_ok=True)
        os.makedirs(RESULTS_DIR, exist_ok=True)

        joblib.dump(
            {
                "sklearn_version": sklearn.__version__,
                "scaler": bundle.scaler,
                "iso_forest": bundle.iso_forest,
                "oc_svm": bundle.oc_svm,
                "autoencoder": bundle.autoencoder,
                "iso_cal_raw": bundle.iso_cal_raw,
                "svm_cal_raw": bundle.svm_cal_raw,
                "ae_cal_raw": bundle.ae_cal_raw,
                "hybrid_alert_threshold": bundle.hybrid_alert_threshold,
                "hybrid_high_threshold": bundle.hybrid_high_threshold,
            },
            os.path.join(MODELS_DIR, "synthetic_bundle.joblib"),
        )
        with open(os.path.join(RESULTS_DIR, "synthetic_experiment.json"), "w") as f:
            json.dump(experiment, f, indent=2)
        alert_queue_df.to_csv(os.path.join(RESULTS_DIR, "synthetic_alerts.csv"), index=False)

        # Build sample-flows.csv: 3 normal-like flows + 2 shifted flows (records 5 & 6)
        sample_rows = pd.DataFrame(
            [
                [98.4, 48, 495.0, 2.05, 0.50],
                [112.0, 52, 510.0, 2.15, 0.48],
                [89.6, 44, 485.0, 2.04, 0.52],
                [137.5, 6, 460.0, 21.10, 0.55],
                [145.7, 9, 470.0, 15.89, 0.54],
            ],
            columns=FEATURE_LABELS,
        )
        sample_rows.to_csv(os.path.join(RESULTS_DIR, "sample-flows.csv"), index=False)

    return bundle, experiment, alert_queue_df


def load_or_build_bundle() -> tuple[SyntheticBundle, dict[str, Any], pd.DataFrame]:
    """Load saved synthetic artifacts if compatible, otherwise rebuild natively."""
    bundle_path = os.path.join(MODELS_DIR, "synthetic_bundle.joblib")
    exp_path = os.path.join(RESULTS_DIR, "synthetic_experiment.json")
    alerts_path = os.path.join(RESULTS_DIR, "synthetic_alerts.csv")

    if os.path.exists(bundle_path) and os.path.exists(exp_path) and os.path.exists(alerts_path):
        try:
            raw_bundle = joblib.load(bundle_path)
            if isinstance(raw_bundle, dict):
                if raw_bundle.get("sklearn_version") == sklearn.__version__:
                    bundle_fields = {
                        k: v for k, v in raw_bundle.items() if k != "sklearn_version"
                    }
                    bundle = SyntheticBundle(**bundle_fields)
                    with open(exp_path) as f:
                        experiment = json.load(f)
                    alerts_df = pd.read_csv(alerts_path)
                    return bundle, experiment, alerts_df
        except Exception:
            pass

    try:
        return run_synthetic_experiment(save_outputs=True)
    except OSError:
        return run_synthetic_experiment(save_outputs=False)


def score_uploaded_csv(
    raw_bytes: bytes,
    bundle: SyntheticBundle | dict[str, Any],
) -> dict[str, Any]:
    """
    Validate and score an uploaded UTF-8 flow CSV (up to 256 MiB) in batches
    against the calibrated synthetic Hybrid detector.
    """
    if isinstance(bundle, dict):
        bundle = SyntheticBundle(**bundle)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded file exceeds the 256 MiB limit.")

    try:
        from io import BytesIO

        df = pd.read_csv(BytesIO(raw_bytes), encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError as exc:
        raise ValueError("File must be valid UTF-8 encoded CSV.") from exc
    except Exception as exc:
        raise ValueError(f"Could not parse CSV: {exc}") from exc

    if df.empty and len(df.columns) == 0:
        raise ValueError("The uploaded CSV is empty.")

    col_map: dict[str, str] = {}
    for col in df.columns:
        canon = HEADER_ALIASES.get(str(col).strip().lower())
        if canon and canon not in col_map:
            col_map[canon] = col

    missing = [lbl for lbl in FEATURE_LABELS if lbl not in col_map]
    if missing:
        raise ValueError(
            "Missing required feature columns: " + ", ".join(missing)
        )

    ordered = pd.DataFrame(
        {lbl: pd.to_numeric(df[col_map[lbl]], errors="coerce") for lbl in FEATURE_LABELS}
    )
    arr = ordered.to_numpy(dtype=np.float64)

    finite_mask = np.isfinite(arr).all(axis=1)
    dur_ok = arr[:, 0] > 0.0
    pkt_vals = arr[:, 1]
    pkt_ok = (pkt_vals >= 1.0) & (np.abs(pkt_vals - np.round(pkt_vals)) < 1e-6)
    bpp_ok = arr[:, 2] > 0.0
    ia_ok = arr[:, 3] >= 0.0
    inb_ok = (arr[:, 4] >= 0.0) & (arr[:, 4] <= 1.0)

    valid_mask = finite_mask & dur_ok & pkt_ok & bpp_ok & ia_ok & inb_ok
    valid_indices = np.flatnonzero(valid_mask)
    skipped_count = int((~valid_mask).sum())

    if len(valid_indices) == 0:
        return {
            "flows_scored": 0,
            "medium_alerts": 0,
            "high_alerts": 0,
            "invalid_skipped": skipped_count,
            "total_alerts": 0,
            "alerts_table": pd.DataFrame(columns=["CSV record", "Risk", "Score"]),
            "all_scored": pd.DataFrame(),
        }

    valid_arr = arr[valid_indices]
    hybrid_scores = np.empty(len(valid_arr), dtype=np.float64)
    for start in range(0, len(valid_arr), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(valid_arr))
        _, _, _, batch_hyb = bundle.score_batch(valid_arr[start:end])
        hybrid_scores[start:end] = batch_hyb

    risks = bundle.classify_risk(hybrid_scores)
    # Header is CSV record 1, so row index 0 is record 2
    csv_records = valid_indices + 2

    scored_df = pd.DataFrame(
        {
            "CSV record": csv_records,
            "Risk": risks,
            "Score": np.round(hybrid_scores, 4),
            "Duration (ms)": np.round(valid_arr[:, 0], 1),
            "Packets": valid_arr[:, 1].astype(int),
            "Bytes per packet": np.round(valid_arr[:, 2], 1),
            "Interarrival (ms)": np.round(valid_arr[:, 3], 2),
            "Inbound share": np.round(valid_arr[:, 4], 3),
        }
    )

    alert_mask = scored_df["Risk"].isin(["High", "Medium"])
    alerts_only = (
        scored_df.loc[alert_mask, ["CSV record", "Risk", "Score"]]
        .sort_values(["Score", "CSV record"], ascending=[False, True])
        .reset_index(drop=True)
    )

    medium_count = int((risks == "Medium").sum())
    high_count = int((risks == "High").sum())

    return {
        "flows_scored": int(len(valid_arr)),
        "medium_alerts": medium_count,
        "high_alerts": high_count,
        "invalid_skipped": skipped_count,
        "total_alerts": medium_count + high_count,
        "alerts_table": alerts_only.head(20),
        "all_scored": scored_df,
    }


if __name__ == "__main__":
    bundle, exp, alerts = run_synthetic_experiment(save_outputs=True)
    print("Synthetic experiment complete:")
    print(json.dumps(exp["hybrid_metrics"], indent=2))
    sample_path = os.path.join(RESULTS_DIR, "sample-flows.csv")
    with open(sample_path, "rb") as f:
        res = score_uploaded_csv(f.read(), bundle)
    print("\nsample-flows.csv check:")
    print(
        f"scored={res['flows_scored']} medium={res['medium_alerts']} "
        f"high={res['high_alerts']} skipped={res['invalid_skipped']}"
    )
    print(res["alerts_table"].to_string(index=False))
