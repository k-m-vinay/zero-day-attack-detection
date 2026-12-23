
import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import tensorflow as tf
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

st.set_page_config(
    page_title="Zero-Day Attack Detection",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Zero-Day Attack Detection")
st.markdown("### CIC-IDS2017 | Autoencoder-based Anomaly Detection")
st.caption("Detect unusual network traffic using reconstruction error.")
st.divider()

@st.cache_resource
def load_resources():
    model = tf.keras.models.load_model(
        os.path.join(MODELS_DIR, "autoencoder.keras"),
        compile=False
    )

    scaler = joblib.load(
        os.path.join(MODELS_DIR, "scaler.pkl")
    )

    with open(
        os.path.join(MODELS_DIR, "feature_names.json")
    ) as f:
        feature_names = json.load(f)["feature_columns"]

    threshold = float(np.load(
        os.path.join(MODELS_DIR, "autoencoder_threshold_5pct.npy")
    ))

    return model, scaler, feature_names, threshold

try:
    model, scaler, feature_names, threshold = load_resources()
except Exception as e:
    st.error(f"Could not load model resources: {e}")
    st.stop()

with st.sidebar:
    st.header("⚙️ Model Settings")
    st.success("Autoencoder loaded")
    st.metric("Anomaly Threshold", f"{threshold:.6f}")
    st.metric("Input Features", len(feature_names))
    st.info("Anomaly = reconstruction error above threshold")

evaluation_path = os.path.join(
    RESULTS_DIR, "final_model_evaluation.csv"
)
category_report_path = os.path.join(
    RESULTS_DIR, "autoencoder_category_report.csv"
)

if os.path.exists(evaluation_path):
    st.subheader("📊 Model Evaluation")
    evaluation = pd.read_csv(evaluation_path)
    auto_row = evaluation[
        evaluation["Model"] == "Autoencoder"
    ]

    if not auto_row.empty:
        row = auto_row.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{row['Accuracy']*100:.2f}%")
        c2.metric("Precision", f"{row['Precision']*100:.2f}%")
        c3.metric("Recall", f"{row['Recall']*100:.2f}%")
        c4.metric("ROC-AUC", f"{row['ROC_AUC']*100:.2f}%")
elif os.path.exists(category_report_path):
    st.subheader("📊 Model Evaluation (Attack Category Detection)")
    cat_df = pd.read_csv(category_report_path)
    total_attacks = int(cat_df["Total"].sum())
    total_detected = int(cat_df["Detected"].sum())
    overall_rate = (total_detected / total_attacks * 100) if total_attacks else 0.0
    c1, c2, c3 = st.columns(3)
    c1.metric("Evaluated Attack Flows", f"{total_attacks:,}")
    c2.metric("Detected Attacks", f"{total_detected:,}")
    c3.metric("Overall Detection Rate", f"{overall_rate:.2f}%")
    with st.expander("View per-category detection report"):
        st.dataframe(cat_df, width="stretch")

st.divider()
st.subheader("📁 Upload Network Traffic CSV")

uploaded_file = st.file_uploader(
    "Upload a CSV containing the 78 CIC-IDS2017 features",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file, low_memory=False)
        data.columns = data.columns.str.strip()
        if "Label" in data.columns:
            data["Label"] = data["Label"].astype(str).str.strip()

        st.write(f"Uploaded dataset preview ({len(data):,} rows × {len(data.columns)} columns)")
        st.dataframe(data.head(), width="stretch")

        missing = [
            col for col in feature_names
            if col not in data.columns
        ]

        if missing:
            st.error(
                f"Missing {len(missing)} required features: "
                + ", ".join(missing[:15])
            )
            st.stop()

        if len(data) == 0:
            st.error("The uploaded CSV contains no rows.")
            st.stop()

        if not st.button("🚀 Run Anomaly Detection"):
            st.stop()

        X = data[feature_names].copy()

        for col in feature_names:
            X[col] = pd.to_numeric(X[col], errors="coerce")

        X = X.replace([np.inf, -np.inf], np.nan)

        n_missing = int(X.isna().sum().sum())
        if n_missing > 0:
            rate_cols = [c for c in ["Flow Bytes/s", "Flow Packets/s"] if c in X.columns]
            if rate_cols:
                X[rate_cols] = X[rate_cols].fillna(0.0)
            remaining_nan_cols = X.columns[X.isna().any()]
            for col in remaining_nan_cols:
                median_val = X[col].median()
                X[col] = X[col].fillna(0.0 if pd.isna(median_val) else median_val)
            st.info(
                f"Automatically cleaned {n_missing:,} missing/infinite feature cell(s) "
                "(zero-duration rates filled with 0; remaining gaps filled with column median)."
            )

        if not np.isfinite(X.to_numpy(dtype=np.float64)).all():
            st.error("The uploaded data still contains invalid numeric values.")
            st.stop()

        # CIC-IDS2017 input is expected to be raw, unscaled features.
        # Apply the scaler fitted on benign training data.
        X_scaled = scaler.transform(X)
        X_scaled = np.asarray(X_scaled, dtype=np.float32)

        errors = []

        progress = st.progress(0)
        status = st.empty()

        batch_size = 2048
        total_batches = int(np.ceil(len(X_scaled) / batch_size))

        for batch_number, start in enumerate(
            range(0, len(X_scaled), batch_size)
        ):
            batch = X_scaled[start:start + batch_size]

            reconstructed = model.predict(
                batch,
                batch_size=batch_size,
                verbose=0
            )

            batch_errors = np.mean(
                np.square(batch - reconstructed),
                axis=1
            )

            errors.extend(batch_errors.tolist())

            progress.progress(
                (batch_number + 1) / total_batches
            )
            status.text(
                f"Processed {min(start + batch_size, len(X_scaled)):,} "
                f"of {len(X_scaled):,} rows"
            )

        errors = np.asarray(errors)
        predictions = errors > threshold

        results = data.copy()
        results["reconstruction_error"] = errors
        results["prediction"] = np.where(
            predictions, "Anomaly", "Normal"
        )

        normal_count = int((~predictions).sum())
        anomaly_count = int(predictions.sum())
        total_count = len(results)

        st.success("Detection completed!")

        st.subheader("🚨 Detection Summary")

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Flows", f"{total_count:,}")
        c2.metric("Normal Traffic", f"{normal_count:,}")
        c3.metric("Anomalies", f"{anomaly_count:,}")

        if "Label" in results.columns:
            st.subheader("🎯 Ground-Truth Label Breakdown")
            gt_summary = (
                results.assign(is_anomaly=results["prediction"] == "Anomaly")
                .groupby("Label", as_index=False)
                .agg(Total=("is_anomaly", "count"), Detected_Anomalies=("is_anomaly", "sum"))
            )
            gt_summary["Detection_Rate_%"] = (
                gt_summary["Detected_Anomalies"] / gt_summary["Total"] * 100
            ).round(2)
            st.dataframe(gt_summary.sort_values("Total", ascending=False), width="stretch")

        st.subheader("📈 Traffic Classification")

        fig = px.pie(
            names=["Normal", "Anomaly"],
            values=[normal_count, anomaly_count],
            color=["Normal", "Anomaly"],
            color_discrete_map={
                "Normal": "#2ecc71",
                "Anomaly": "#e74c3c"
            },
            hole=0.4
        )
        st.plotly_chart(fig, width="stretch")

        st.subheader("📉 Reconstruction Error Distribution")

        hist_df = (
            results.sample(n=50_000, random_state=42)
            if len(results) > 50_000
            else results
        )
        if len(results) > 50_000:
            st.caption("Showing a 50,000-row sample in the histogram for browser responsiveness.")

        fig_error = px.histogram(
            hist_df,
            x="reconstruction_error",
            color="prediction",
            nbins=60,
            title="Reconstruction Errors",
            color_discrete_map={
                "Normal": "#2ecc71",
                "Anomaly": "#e74c3c"
            }
        )

        fig_error.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="red",
            annotation_text="Anomaly Threshold"
        )

        st.plotly_chart(fig_error, width="stretch")

        st.subheader("🗂️ Detection Results")

        display_results = (
            results.sort_values("reconstruction_error", ascending=False).head(5_000)
            if len(results) > 5_000
            else results
        )
        if len(results) > 5_000:
            st.caption(
                f"Showing the top 5,000 flows by reconstruction error (out of {len(results):,} total). "
                "Use Download Detection Results for the full dataset."
            )

        st.dataframe(
            display_results,
            width="stretch"
        )

        csv_data = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Detection Results",
            data=csv_data,
            file_name="zero_day_detection_results.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Detection failed: {e}")

st.divider()
st.caption(
    "Zero-Day Attack Detection | CIC-IDS2017 | "
    "Isolation Forest and Autoencoder research project"
)
