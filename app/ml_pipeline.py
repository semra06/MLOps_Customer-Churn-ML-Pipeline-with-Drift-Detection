from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression


NUM_COLS = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]
CAT_COLS = ["Geography", "Gender"]

ALL_FEATURES = [
    "CreditScore", "Geography", "Gender", "Age", "Tenure",
    "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"
]

# HasCrCard, IsActiveMember are already 0/1 and can be treated numeric without scaling or with scaling.
BIN_COLS = ["HasCrCard", "IsActiveMember"]


def build_pipeline() -> Pipeline:
    numeric_features = NUM_COLS + BIN_COLS
    categorical_features = CAT_COLS

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    model = LogisticRegression(max_iter=2000, class_weight="balanced")

    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model),
    ])
    return pipe


def predict_with_pipeline(pipeline: Pipeline, payload: dict) -> Tuple[int, float]:
    df = pd.DataFrame([payload])
    proba = float(pipeline.predict_proba(df)[:, 1][0])
    pred = int(proba >= 0.5)
    return pred, proba


def save_pipeline(pipeline: Pipeline, path: str) -> None:
    joblib.dump(pipeline, path)


def load_pipeline(path: str) -> Pipeline:
    return joblib.load(path)
