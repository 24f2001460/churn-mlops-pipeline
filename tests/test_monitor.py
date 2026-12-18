import pandas as pd

from churn.monitor import drift_report, psi_categorical, psi_numeric, simulate_drift
from tests.conftest import make_customers


def test_same_distribution_is_stable():
    a, b = make_customers(2000, seed=1), make_customers(2000, seed=2)
    report = drift_report(a, b)
    assert not report["drift_detected"]
    assert all(r["psi"] < 0.1 for r in report["features"].values())


def test_shifted_prices_are_flagged():
    ref = make_customers(2000, seed=1)
    report = drift_report(ref, simulate_drift(ref))
    assert report["drift_detected"]
    assert "MonthlyCharges" in report["drifted_features"]


def test_psi_basics():
    s = pd.Series(range(1000))
    assert psi_numeric(s, s) < 1e-6
    assert psi_numeric(s, s + 500) > 0.2
    a = pd.Series(["x"] * 90 + ["y"] * 10)
    b = pd.Series(["x"] * 50 + ["y"] * 50)
    assert psi_categorical(a, a) < 1e-6
    assert psi_categorical(a, b) > 0.2


def test_new_category_counts_as_drift():
    a = pd.Series(["x"] * 100)
    b = pd.Series(["x"] * 50 + ["new"] * 50)
    assert psi_categorical(a, b) > 0.2
