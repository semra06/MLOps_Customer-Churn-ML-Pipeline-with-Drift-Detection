FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data

# 🔑 KRİTİK SATIR
ENV PYTHONPATH=/app

# 🔥 Model burada train edilir
RUN python data/train_model.py

ENV MODEL_PATH="data/churn_pipeline.joblib"

EXPOSE 8502
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8502"]
