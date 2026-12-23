---
title: Zero-Day Attack Detection
emoji: 🛡️
colorFrom: blue
colorTo: red
sdk: docker
app_port: 8501
pinned: false
---

# Zero-Day Attack Detection (CIC-IDS2017)

Autoencoder-based network intrusion & anomaly detection dashboard built with Streamlit, TensorFlow/Keras, and Plotly, alongside supervised classifier baselines (Random Forest, XGBoost, LightGBM).

## Run Locally

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Features

- Upload CIC-IDS2017 network traffic CSVs (automatically normalizes header whitespace and cleans `Inf`/`NaN` values).
- Scores flows using the pre-trained `StandardScaler` (`models/scaler.pkl`) and Autoencoder (`models/autoencoder.keras`) against the 5% benign FPR threshold (`models/autoencoder_threshold_5pct.npy`).
- Displays detection summary metrics, ground-truth label breakdown (when `Label` column is present), interactive Plotly charts, and downloadable CSV results.
