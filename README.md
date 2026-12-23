# Zero-Day Attack Detection (CIC-IDS2017)

Autoencoder-based network intrusion & anomaly detection dashboard built with Streamlit, TensorFlow/Keras, and Plotly, alongside supervised classifier baselines (Random Forest, XGBoost, LightGBM).

## Run Locally

```bash
pip install -r requirements-dev.txt
streamlit run dashboard/app.py
```

## Deploy to Streamlit Community Cloud (Free)

1. Push this repository to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io/), sign in with GitHub, and click **New app**.
3. Select your repository, branch `main`, and set **Main file path** to `dashboard/app.py`.
4. Click **Deploy**.

## Features

- Upload CIC-IDS2017 network traffic CSVs (automatically normalizes header whitespace and cleans `Inf`/`NaN` values).
- Scores flows using the pre-trained `StandardScaler` (`models/scaler.pkl`) and Autoencoder (`models/autoencoder.keras`) against the 5% benign FPR threshold (`models/autoencoder_threshold_5pct.npy`).
- Displays detection summary metrics, ground-truth label breakdown (when `Label` column is present), interactive Plotly charts, and downloadable CSV results.
