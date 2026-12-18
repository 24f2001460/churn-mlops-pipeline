"""Download, clean and validate the Telco customer churn data."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

from .schema import CATEGORICAL, ID_COLUMN, NUMERIC, TARGET

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DATA_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"


class DataValidationError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Data validation failed:\n- " + "\n- ".join(problems))


def download(path: Path, url: str = DATA_URL, sha256: str | None = DATA_SHA256) -> Path:
    """Download the CSV once and check its hash, so every run trains on the same data."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        with urllib.request.urlopen(url, timeout=60) as response:
            shutil.copyfileobj(response, tmp)
    digest = hashlib.sha256(Path(tmp.name).read_bytes()).hexdigest()
    if sha256 and digest != sha256:
        Path(tmp.name).unlink()
        raise ValueError(f"Downloaded file hash {digest} does not match the expected {sha256}")
    shutil.move(tmp.name, path)
    return path


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[ID_COLUMN], errors="ignore").copy()
    # TotalCharges is blank for customers in their first month (tenure 0): nothing billed yet.
    total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = total.where(~(total.isna() & (df["tenure"] == 0)), 0.0)
    for col in CATEGORICAL:
        df[col] = df[col].astype("object")
    if TARGET in df and df[TARGET].dtype != "int64":
        df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    return df


def validate(df: pd.DataFrame, require_target: bool = True, min_rows: int = 100, max_null_share: float = 0.01) -> None:
    """Stop training on bad data instead of silently training a bad model."""
    problems: list[str] = []
    expected = list(CATEGORICAL) + list(NUMERIC) + ([TARGET] if require_target else [])
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise DataValidationError([f"missing columns: {missing}"])
    if len(df) < min_rows:
        problems.append(f"only {len(df)} rows, need at least {min_rows}")

    for col, allowed in CATEGORICAL.items():
        unknown = set(df[col].dropna().unique()) - set(allowed)
        if unknown:
            problems.append(f"{col}: unexpected values {sorted(map(str, unknown))[:5]}")
    for col, (lo, hi) in NUMERIC.items():
        values = pd.to_numeric(df[col], errors="coerce")
        bad = values.notna() & ~values.between(lo, hi)
        if bad.any():
            problems.append(f"{col}: {int(bad.sum())} values outside [{lo}, {hi}]")
    for col in expected:
        share = df[col].isna().mean()
        if share > max_null_share:
            problems.append(f"{col}: {share:.1%} missing (limit {max_null_share:.0%})")
    if require_target:
        labels = set(df[TARGET].dropna().unique())
        if not labels <= {0, 1}:
            problems.append(f"{TARGET}: labels must be 0/1, found {sorted(map(str, labels))}")
        elif len(labels) < 2:
            problems.append(f"{TARGET}: only one class present")
    if problems:
        raise DataValidationError(problems)


def load(path: Path) -> pd.DataFrame:
    df = clean(pd.read_csv(path))
    validate(df)
    return df
