import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from app.ml_pipeline import build_pipeline, ALL_FEATURES
from pathlib import Path

DATA_URL = "https://raw.githubusercontent.com/erkansirin78/datasets/refs/heads/master/Churn_Modelling.csv"

OUT_MODEL = Path("data/churn_pipeline.joblib")
OUT_STATS = Path("data/reference_stats.json")


def compute_reference_stats(df: pd.DataFrame) -> dict:
    stats = {"numerical": {}, "categorical": {}}

    num_cols = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]
    cat_cols = ["Geography", "Gender"]

    for c in num_cols:
        s = df[c].dropna()
        stats["numerical"][c] = {
            "count": int(s.shape[0]),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)) if s.shape[0] > 1 else 0.0,
            "min": float(s.min()),
            "p25": float(s.quantile(0.25)),
            "p50": float(s.quantile(0.50)),
            "p75": float(s.quantile(0.75)),
            "max": float(s.max()),
        }

    for c in cat_cols:
        s = df[c].fillna("__MISSING__").astype(str)
        vc = (s.value_counts(normalize=True) * 100).round(4).to_dict()
        stats["categorical"][c] = {
            "categories": sorted(list(s.unique())),
            "pct_distribution": vc,
        }

    return stats


def main():
    df = pd.read_csv(DATA_URL)

    # Keep only required columns
    df = df[ALL_FEATURES + ["Exited"]].copy()

    X = df[ALL_FEATURES]
    y = df["Exited"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # quick eval
    proba = pipeline.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print(f"ROC-AUC: {auc:.4f}")

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    OUT_STATS.parent.mkdir(parents=True, exist_ok=True)

    import joblib
    joblib.dump(pipeline, OUT_MODEL)
    print(f"Saved model to: {OUT_MODEL}")

    stats = compute_reference_stats(X_train.assign(Exited=y_train.values))
    OUT_STATS.write_text(json.dumps(stats, indent=2))
    print(f"Saved reference stats to: {OUT_STATS}")


if __name__ == "__main__":
    main()
