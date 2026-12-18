"""Synthetic customers with the real schema, so tests run fast and offline."""

import numpy as np
import pandas as pd
import pytest

from churn.schema import CATEGORICAL


def make_customers(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({col: rng.choice(values, n) for col, values in CATEGORICAL.items()})
    df["SeniorCitizen"] = rng.integers(0, 2, n)
    df["tenure"] = rng.integers(0, 73, n)
    df["MonthlyCharges"] = rng.uniform(18, 120, n).round(2)
    df["TotalCharges"] = (df["MonthlyCharges"] * df["tenure"] * rng.uniform(0.9, 1.1, n)).round(2)
    # Churn depends on contract, tenure and price, like the real data.
    logit = (
        1.5 * (df["Contract"] == "Month-to-month")
        - 0.05 * df["tenure"]
        + 0.02 * (df["MonthlyCharges"] - 70)
        + 0.8 * (df["InternetService"] == "Fiber optic")
        - 0.5
    )
    df["Churn"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture
def customers() -> pd.DataFrame:
    return make_customers()


@pytest.fixture
def params(tmp_path) -> dict:
    return {
        "data": {"path": "unused.csv", "test_size": 0.25},
        "seed": 0,
        "cv_folds": 3,
        "models": {"logreg": {"C": 1.0}, "random_forest": {"n_estimators": 30, "max_depth": 5}},
        "quality_gate": {"min_roc_auc": 0.6},
        "mlflow": {
            "tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}",
            "experiment": "test",
            "registered_model": "churn-test",
        },
        "output_dir": str(tmp_path / "models"),
    }
