from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency


NUM_MONITOR = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]
CAT_MONITOR = ["Geography", "Gender"]


@dataclass
class DriftConfig:
    ks_pvalue_threshold: float = 0.01
    chi2_pvalue_threshold: float = 0.01
    new_category_drift: bool = True
    # If too few recent rows, drift checks are noisy:
    min_recent_rows: int = 50


def _safe_series(x: pd.Series) -> pd.Series:
    x = x.dropna()
    return x


def numerical_drift_ks(train: pd.Series, recent: pd.Series, p_threshold: float) -> Tuple[bool, Dict[str, Any]]:
    train = _safe_series(train)
    recent = _safe_series(recent)

    if len(train) < 30 or len(recent) < 30:
        return False, {"reason": "insufficient_data", "train_n": len(train), "recent_n": len(recent)}

    stat, p = ks_2samp(train.values, recent.values, alternative="two-sided", mode="auto")
    drift = bool(p < p_threshold)
    return drift, {"ks_stat": float(stat), "p_value": float(p), "train_n": int(len(train)), "recent_n": int(len(recent))}


def categorical_drift_chi2(
    train: pd.Series,
    recent: pd.Series,
    p_threshold: float,
    detect_new_categories: bool = True,
) -> Tuple[bool, Dict[str, Any]]:
    train = train.fillna("__MISSING__").astype(str)
    recent = recent.fillna("__MISSING__").astype(str)

    train_cats = set(train.unique())
    recent_cats = set(recent.unique())
    new_cats = sorted(list(recent_cats - train_cats))

    if detect_new_categories and len(new_cats) > 0:
        return True, {"reason": "new_categories", "new_categories": new_cats}

    # Build contingency table on union categories
    cats = sorted(list(train_cats | recent_cats))
    train_counts = train.value_counts().reindex(cats, fill_value=0).values
    recent_counts = recent.value_counts().reindex(cats, fill_value=0).values

    table = np.vstack([train_counts, recent_counts])
    # If all zeros somehow:
    if table.sum() == 0:
        return False, {"reason": "empty_counts"}

    chi2, p, dof, expected = chi2_contingency(table)
    drift = bool(p < p_threshold)
    return drift, {
        "chi2": float(chi2),
        "p_value": float(p),
        "dof": int(dof),
        "categories": cats,
        "train_total": int(train_counts.sum()),
        "recent_total": int(recent_counts.sum()),
    }


def detect_drift(
    train_df: pd.DataFrame,
    recent_df: pd.DataFrame,
    config: DriftConfig = DriftConfig(),
) -> Dict[str, Any]:
    result: Dict[str, Any] = {"numerical": {}, "categorical": {}}

    if recent_df is None or len(recent_df) == 0:
        return {
            "numerical_drift": False,
            "categorical_drift": False,
            "drift_score": 0.0,
            "details": {"reason": "no_recent_data"},
        }

    if len(recent_df) < config.min_recent_rows:
        # Still compute, but note low sample size
        result["warning"] = f"recent sample size is low: {len(recent_df)} < {config.min_recent_rows}"

    num_flags = []
    cat_flags = []

    # Numerical
    for col in NUM_MONITOR:
        drift, details = numerical_drift_ks(train_df[col], recent_df[col], config.ks_pvalue_threshold)
        result["numerical"][col] = {"drift": drift, **details}
        num_flags.append(bool(drift))

    # Categorical
    for col in CAT_MONITOR:
        drift, details = categorical_drift_chi2(
            train_df[col],
            recent_df[col],
            config.chi2_pvalue_threshold,
            detect_new_categories=config.new_category_drift,
        )
        result["categorical"][col] = {"drift": drift, **details}
        cat_flags.append(bool(drift))

    numerical_drift = any(num_flags)
    categorical_drift = any(cat_flags)

    # Simple drift score: fraction of monitored features flagged
    drift_score = (sum(num_flags) + sum(cat_flags)) / (len(NUM_MONITOR) + len(CAT_MONITOR))

    return {
        "numerical_drift": bool(numerical_drift),
        "categorical_drift": bool(categorical_drift),
        "drift_score": float(drift_score),
        "details": result,
    }
