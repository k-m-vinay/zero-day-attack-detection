FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_HOME=/tmp/.streamlit \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY .streamlit .streamlit
COPY dashboard dashboard
COPY src/synthetic_pipeline.py src/synthetic_pipeline.py
COPY models/synthetic_bundle.joblib models/synthetic_bundle.joblib
COPY results/synthetic_experiment.json results/synthetic_experiment.json
COPY results/synthetic_alerts.csv results/synthetic_alerts.csv
COPY results/sample-flows.csv results/sample-flows.csv

EXPOSE 8501

CMD ["sh", "-c", "streamlit run dashboard/app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true --server.enableXsrfProtection=false --server.enableCORS=false"]
