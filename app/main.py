from __future__ import annotations

import os
from datetime import datetime, timezone, timedelta

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from sqlmodel import select, func

from app.database import create_db_and_tables, get_session, get_engine
from app.models import PredictRequest, PredictResponse, Prediction, TrainingData, DriftResult
from app.ml_pipeline import load_pipeline, predict_with_pipeline, ALL_FEATURES
from app.drift_detection import detect_drift, DriftConfig

DATA_URL = "https://raw.githubusercontent.com/erkansirin78/datasets/refs/heads/master/Churn_Modelling.csv"

MODEL_PATH = os.getenv("MODEL_PATH", "data/churn_pipeline.joblib")

DEFAULT_DRIFT_DAYS = int(os.getenv("DRIFT_DEFAULT_DAYS", "7"))

app = FastAPI(title="Churn MLOps Week-10", version="1.0.0")

PIPELINE = None


def _rows_to_df(rows, is_training: bool) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=ALL_FEATURES + (["Exited"] if is_training else []))

    if is_training:
        data = [{
            **{f: getattr(r, f) for f in ALL_FEATURES},
            "Exited": r.Exited
        } for r in rows]
    else:
        data = [{f: getattr(r, f) for f in ALL_FEATURES} for r in rows]

    return pd.DataFrame(data)


def _ensure_training_table_seeded():
    with get_session() as session:
        count = session.exec(select(func.count(TrainingData.id))).one()
        if count and count > 0:
            return

    # Seed from dataset (first run)
    df = pd.read_csv(DATA_URL)
    df = df[ALL_FEATURES + ["Exited"]].copy()

    # Insert a reasonable amount (all 10k is ok, but can be slower). Keep all by default.
    rows = []
    for _, r in df.iterrows():
        rows.append(TrainingData(
            CreditScore=int(r["CreditScore"]),
            Geography=str(r["Geography"]),
            Gender=str(r["Gender"]),
            Age=int(r["Age"]),
            Tenure=int(r["Tenure"]),
            Balance=float(r["Balance"]),
            NumOfProducts=int(r["NumOfProducts"]),
            HasCrCard=int(r["HasCrCard"]),
            IsActiveMember=int(r["IsActiveMember"]),
            EstimatedSalary=float(r["EstimatedSalary"]),
            Exited=int(r["Exited"]),
        ))

    with get_session() as session:
        session.add_all(rows)
        session.commit()


def _get_training_baseline_df() -> pd.DataFrame:
    with get_session() as session:
        # Training baseline from DB
        rows = session.exec(select(TrainingData)).all()
    return _rows_to_df(rows, is_training=True)


def _get_recent_predictions_df(n_days_before: int) -> pd.DataFrame:
    since = datetime.now(timezone.utc) - timedelta(days=n_days_before)
    with get_session() as session:
        rows = session.exec(select(Prediction).where(Prediction.timestamp >= since)).all()
    return _rows_to_df(rows, is_training=False)


def _run_drift(n_days_before: int) -> dict:
    train_df = _get_training_baseline_df()
    recent_df = _get_recent_predictions_df(n_days_before=n_days_before)
    return detect_drift(train_df=train_df, recent_df=recent_df, config=DriftConfig())


@app.on_event("startup")
def startup():
    global PIPELINE
    create_db_and_tables()
    _ensure_training_table_seeded()

    try:
        PIPELINE = load_pipeline(MODEL_PATH)
    except Exception as e:
        raise RuntimeError(
            f"Model pipeline not found at {MODEL_PATH}. "
            f"Run: python data/train_model.py (or build image that runs it). Error: {e}"
        )


@app.get("/health")
def health():
    # DB status
    db_ok = False
    err = None
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(func.now().select())
        db_ok = True
    except Exception as e:
        err = str(e)

    return {
        "status": "ok" if db_ok and PIPELINE is not None else "degraded",
        "database": {"ok": db_ok, "error": err},
        "model_loaded": PIPELINE is not None,
        "time_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, drift_days: int = Query(DEFAULT_DRIFT_DAYS, ge=1, le=365)):
    if PIPELINE is None:
        raise HTTPException(status_code=500, detail="Model pipeline not loaded.")

    # 1) Drift detection vs training baseline using recent predictions window
    drift_out = _run_drift(n_days_before=drift_days)

    # 2) Predict
    pred, proba = predict_with_pipeline(PIPELINE, payload.dict())

    # 3) Store in DB
    row = Prediction(
        **payload.dict(),
        prediction=int(pred),
        probability=float(proba),
        numerical_drift=bool(drift_out["numerical_drift"]),
        categorical_drift=bool(drift_out["categorical_drift"]),
        drift_score=float(drift_out["drift_score"]),
    )

    with get_session() as session:
        session.add(row)
        session.commit()
        session.refresh(row)

    return PredictResponse(
        prediction=int(pred),
        probability=float(proba),
        prediction_id=int(row.id),
        timestamp=row.timestamp,
        drift_detection=DriftResult(
            numerical_drift=bool(row.numerical_drift),
            categorical_drift=bool(row.categorical_drift),
            drift_score=float(row.drift_score),
            details=drift_out["details"],
        ),
    )


@app.get("/drift/churn")
def drift_churn(n_days_before: int = Query(7, ge=1, le=365)):
    out = _run_drift(n_days_before=n_days_before)
    return {
        "window_days": n_days_before,
        "numerical_drift": out["numerical_drift"],
        "categorical_drift": out["categorical_drift"],
        "drift_score": out["drift_score"],
        "details": out["details"],
    }


@app.get("/drift-status")
def drift_status(n_days_before: int = Query(7, ge=1, le=365)):
    since = datetime.now(timezone.utc) - timedelta(days=n_days_before)
    with get_session() as session:
        total = session.exec(select(func.count(Prediction.id)).where(Prediction.timestamp >= since)).one()
        num_drift = session.exec(select(func.count(Prediction.id)).where(
            (Prediction.timestamp >= since) & (Prediction.numerical_drift == True)  # noqa
        )).one()
        cat_drift = session.exec(select(func.count(Prediction.id)).where(
            (Prediction.timestamp >= since) & (Prediction.categorical_drift == True)  # noqa
        )).one()

    return {
        "window_days": n_days_before,
        "recent_predictions": int(total or 0),
        "recent_numerical_drift_predictions": int(num_drift or 0),
        "recent_categorical_drift_predictions": int(cat_drift or 0),
    }
