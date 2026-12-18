"""Data drift check with the Population Stability Index (PSI).

Compares a new batch of customers with the data the model was trained on.
Rule of thumb: PSI < 0.1 stable, 0.1 to 0.2 worth watching, > 0.2 drifted.

    python -m churn.monitor --current new_customers.csv
    python -m churn.monitor --simulate          # demo: a batch with prices up and more monthly contracts
Exits with code 1 when any feature has drifted, so it can fail a scheduled job.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import clean
from .schema import CATEGORICAL, NUMERIC

EPS = 1e-4


def psi_numeric(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref, cur = reference.dropna().to_numpy(float), current.dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # almost constant column
        edges = np.array([ref.min() - 1, ref.min() + 0.5, ref.max() + 1])
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(ref, edges)[0] / max(len(ref), 1)
    cur_share = np.histogram(cur, edges)[0] / max(len(cur), 1)
    return _psi(ref_share, cur_share)


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    levels = sorted(set(reference.dropna()) | set(current.dropna()), key=str)
    ref_share = reference.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    cur_share = current.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    return _psi(ref_share, cur_share)


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    expected, actual = np.clip(expected, EPS, None), np.clip(actual, EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def status(psi: float, threshold: float) -> str:
    return "drift" if psi >= threshold else "watch" if psi >= threshold / 2 else "stable"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, threshold: float = 0.2) -> dict:
    features = {}
    for col in NUMERIC:
        features[col] = psi_numeric(reference[col], current[col])
    for col in CATEGORICAL:
        features[col] = psi_categorical(reference[col].astype(str), current[col].astype(str))
    rows = {c: {"psi": round(v, 4), "status": status(v, threshold)} for c, v in features.items()}
    drifted = [c for c, r in rows.items() if r["status"] == "drift"]
    return {
        "threshold": threshold,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "drift_detected": bool(drifted),
        "drifted_features": drifted,
        "features": dict(sorted(rows.items(), key=lambda kv: -kv[1]["psi"])),
    }


def simulate_drift(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """A made-up future batch: prices up 25% and many customers moved to monthly contracts."""
    rng = np.random.default_rng(seed)
    out = df.sample(frac=0.3, random_state=seed).copy()
    out["MonthlyCharges"] = (out["MonthlyCharges"] * 1.25).round(2)
    switch = rng.random(len(out)) < 0.5
    out.loc[switch, "Contract"] = "Month-to-month"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", default="models/reference.csv")
    parser.add_argument("--current", help="CSV of new customers (same columns as training data)")
    parser.add_argument("--simulate", action="store_true", help="use a simulated drifted batch")
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--out", default="reports/drift.json")
    args = parser.parse_args()

    reference = pd.read_csv(args.reference)
    if args.simulate:
        current = simulate_drift(reference)
    elif args.current:
        current = clean(pd.read_csv(args.current))
    else:
        parser.error("give --current FILE or --simulate")

    report = drift_report(reference, current, args.threshold)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))

    for name, r in list(report["features"].items())[:8]:
        print(f"{name:<18} PSI {r['psi']:.3f}  {r['status']}")
    print(f"\nDrift detected: {report['drift_detected']} {report['drifted_features'] or ''}  (full report: {args.out})")
    return 1 if report["drift_detected"] else 0


if __name__ == "__main__":
    sys.exit(main())
