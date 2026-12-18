import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pytest
from mlflow import MlflowClient

from churn.features import add_features
from churn.train import QualityGateError, best_threshold, capture_rate, train


def test_engineered_features(customers):
    out = add_features(customers.head(5))
    assert {"avg_monthly_charge", "num_services"} <= set(out.columns)
    assert (out["num_services"].between(0, 9)).all()


def test_threshold_and_capture_rate():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert 0.3 < best_threshold(y, p) <= 0.8
    assert capture_rate(y, p, top_share=0.4) == 1.0


def test_train_without_mlflow_saves_model(customers, params):
    report = train(params, customers, Path(params["output_dir"]), use_mlflow=False)
    out = Path(params["output_dir"])
    assert report["quality_gate"]["passed"]
    assert report["model"] in {"logreg", "random_forest"}
    assert {"roc_auc", "pr_auc", "f1", "recall"} <= set(report["test"])
    bundle = joblib.load(out / "model.joblib")
    probs = bundle["pipeline"].predict_proba(customers.drop(columns="Churn").head(3))[:, 1]
    assert ((probs >= 0) & (probs <= 1)).all()
    assert json.loads((out / "metrics.json").read_text())["model"] == report["model"]
    assert (out / "reference.csv").exists()


def test_train_logs_and_registers_in_mlflow(customers, params):
    report = train(params, customers, Path(params["output_dir"]), use_mlflow=True)
    assert report["registered_version"] == 1
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    client = MlflowClient()
    version = client.get_model_version_by_alias("churn-test", "champion")
    assert str(version.version) == "1"
    runs = mlflow.search_runs(experiment_names=["test"])
    assert len(runs) == 3  # two CV runs + the final run
    loaded = mlflow.sklearn.load_model("models:/churn-test@champion")
    assert loaded.predict_proba(customers.drop(columns="Churn").head(2)).shape == (2, 2)


def test_quality_gate_blocks_weak_model(customers, params):
    params["quality_gate"]["min_roc_auc"] = 0.999
    with pytest.raises(QualityGateError):
        train(params, customers, Path(params["output_dir"]), use_mlflow=False)
    assert not (Path(params["output_dir"]) / "model.joblib").exists()
    assert (Path(params["output_dir"]) / "metrics.json").exists()  # kept so the failure can be inspected
