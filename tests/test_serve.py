import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from churn.serve import Customer, create_app
from churn.train import train

EXAMPLE = Customer.model_config["json_schema_extra"]["example"]


@pytest.fixture
def model_path(customers, params):
    train(params, customers, Path(params["output_dir"]), use_mlflow=False)
    return str(Path(params["output_dir"]) / "model.joblib")


def test_predict_one(model_path):
    with TestClient(create_app(model_path)) as c:
        r = c.post("/predict", json=EXAMPLE)
        assert r.status_code == 200
        body = r.json()
        assert 0 <= body["churn_probability"] <= 1
        assert body["will_churn"] == (body["churn_probability"] >= body["threshold"])
        assert body["risk"] in {"low", "medium", "high"}


def test_risky_customer_scores_higher_than_loyal_one(model_path):
    loyal = {
        **EXAMPLE,
        "Contract": "Two year",
        "tenure": 70,
        "MonthlyCharges": 25.0,
        "TotalCharges": 1750.0,
        "InternetService": "DSL",
    }
    with TestClient(create_app(model_path)) as c:
        risky_p = c.post("/predict", json=EXAMPLE).json()["churn_probability"]
        loyal_p = c.post("/predict", json=loyal).json()["churn_probability"]
    assert risky_p > loyal_p


def test_batch(model_path):
    with TestClient(create_app(model_path)) as c:
        r = c.post("/predict/batch", json={"customers": [EXAMPLE, EXAMPLE]})
        assert r.status_code == 200
        assert len(r.json()["predictions"]) == 2


@pytest.mark.parametrize("change", [{"Contract": "Weekly"}, {"tenure": -1}, {"MonthlyCharges": "lots"}])
def test_invalid_input_is_rejected(model_path, change):
    with TestClient(create_app(model_path)) as c:
        assert c.post("/predict", json={**EXAMPLE, **change}).status_code == 422


def test_model_info_and_health(model_path):
    with TestClient(create_app(model_path)) as c:
        assert c.get("/health").json() == {"status": "ok", "model_loaded": True}
        info = c.get("/model").json()
        assert "roc_auc" in info["test_metrics"]


def test_missing_model_gives_503(tmp_path):
    with TestClient(create_app(str(tmp_path / "nope.joblib"))) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json=EXAMPLE).status_code == 503


def test_predictions_are_logged(model_path, tmp_path):
    log = tmp_path / "predictions.jsonl"
    with TestClient(create_app(model_path, prediction_log=str(log))) as c:
        c.post("/predict", json=EXAMPLE)
    row = json.loads(log.read_text().splitlines()[0])
    assert row["Contract"] == "Month-to-month" and "churn_probability" in row
