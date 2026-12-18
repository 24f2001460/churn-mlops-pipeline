"""Feature engineering and preprocessing, kept inside one sklearn Pipeline so the
exact same steps run in training and in the API."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .schema import CATEGORICAL

SERVICES = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_charge", "num_services"]
BINARY = ["SeniorCitizen"]


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["avg_monthly_charge"] = X["TotalCharges"].fillna(0) / X["tenure"].clip(lower=1)
    X["num_services"] = (X[SERVICES] == "Yes").sum(axis=1) + (X["InternetService"] != "No").astype(int)
    return X


def build_pipeline(estimator) -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL)),
        ]
    )
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features, validate=False)),
            ("preprocess", preprocess),
            ("model", estimator),
        ]
    )
