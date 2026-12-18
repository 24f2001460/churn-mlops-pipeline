# Customer churn: an end-to-end MLOps pipeline

A model that predicts which telecom customers are about to leave, built the way it would run in production: validated data, tracked experiments, a quality gate before release, a model registry, a prediction API in Docker, drift monitoring and CI that retrains on every push.

Data: the IBM Telco Customer Churn sample dataset, 7,043 customers, 26.5% of whom churned.

## The pipeline

```mermaid
flowchart LR
    A[Download CSV<br/>hash checked] --> B[Clean and validate<br/>schema, ranges, nulls]
    B --> C[Compare 3 models<br/>5-fold CV]
    C --> D[Pick threshold<br/>on out-of-fold predictions]
    D --> E{Test ROC-AUC<br/>≥ 0.80?}
    E -- no --> F[Stop: nothing saved]
    E -- yes --> G[MLflow registry<br/>alias: champion]
    G --> H[FastAPI in Docker]
    H --> I[Prediction log]
    I --> J[Drift check, PSI]
```

| Step | Where | What it does |
|---|---|---|
| Data | `churn/data.py` | Downloads the CSV once and checks its SHA-256. Fixes blank `TotalCharges` for brand-new customers. Validation stops training if columns are missing, categories are unknown, numbers are out of range or too many values are null. |
| Features | `churn/features.py` | Adds average monthly charge and number of services. Scaling, one-hot encoding and the model sit in one sklearn `Pipeline`, so training and the API run the same steps. |
| Training | `churn/train.py` | Logistic regression, random forest and gradient boosting compared with stratified 5-fold CV. Every run is logged to MLflow. The winner's decision threshold is chosen on out-of-fold predictions, so the test set is used exactly once. |
| Quality gate | `params.yaml` | If test ROC-AUC is below 0.80 the model is not saved or registered and the run fails. |
| Registry | MLflow | The passing model is registered as `churn-classifier` and given the alias `champion`. |
| Serving | `churn/serve.py` | FastAPI with strict input validation. Single and batch prediction, model info, health check. Can log every prediction for monitoring. |
| Monitoring | `churn/monitor.py` | Population Stability Index for every feature, comparing new data with the training data. Exits with code 1 on drift so a scheduled job can alert. |
| CI | `.github/workflows/ci.yml` | Lint and tests, then a full training run on the real data, then a Docker build with a smoke test against the running container. |

## Results

From `python -m churn.train` on the full dataset (5,634 rows for training, 1,409 for testing):

| Model | CV ROC-AUC | CV PR-AUC |
|---|---|---|
| Logistic regression | 0.8455 ± 0.012 | 0.6584 |
| **Random forest (chosen)** | **0.8466 ± 0.009** | **0.6610** |
| Gradient boosting | 0.8411 ± 0.008 | 0.6523 |

On the held-out test set, at a threshold of 0.44:

| ROC-AUC | PR-AUC | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|
| 0.842 | 0.652 | 0.805 | 0.521 | 0.632 | 0.752 |

- The model finds **80% of the customers who actually left** (301 of 374).
- Contacting only the **riskiest 20% of customers would reach 50% of all churners**.
- Accuracy alone is misleading here: always predicting "no churn" already scores 73.5%. That's why the model is chosen on ROC-AUC and the threshold on F1.

The three models are close. Random forest won by a small margin; logistic regression would be a reasonable choice too if explainability mattered more.

## Run it

```bash
git clone https://github.com/24f2001460/churn-mlops-pipeline.git
cd churn-mlops-pipeline
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install

make train       # downloads data, trains, registers the model (about 30 seconds)
make serve       # API at http://localhost:8000/docs
make monitor     # drift check against a simulated batch
make mlflow-ui   # compare runs at http://localhost:5000
make test
```

No `make` on Windows? Run the commands inside the `Makefile` directly, e.g. `python -m churn.train`.

**Docker.** The image trains the model during the build, then copies only the model into a slim serving image without MLflow:

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## Prediction API

| Method | Path | |
|---|---|---|
| `POST` | `/predict` | One customer, returns churn probability, yes/no and risk band |
| `POST` | `/predict/batch` | Up to 1,000 customers |
| `GET` | `/model` | Model type, training time, threshold and test metrics |
| `GET` | `/health` | Whether a model is loaded |

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No", "tenure": 2,
  "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
  "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
  "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
  "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 99.65, "TotalCharges": 199.3}'
```

```json
{"churn_probability": 0.8786, "will_churn": true, "risk": "high", "threshold": 0.4401,
 "model": "random_forest", "model_version": "2026-12-18T12:55:58Z"}
```

Unknown categories, negative tenure or text in number fields get a `422` with the exact field that failed. Set `PREDICTION_LOG=predictions.jsonl` to keep every request for later drift checks.

## Drift monitoring

`python -m churn.monitor --simulate` builds a made-up future batch where prices rose 25% and half the customers moved to monthly contracts:

```
MonthlyCharges     PSI 1.166  drift
Contract           PSI 0.185  watch
tenure             PSI 0.003  stable
TotalCharges       PSI 0.003  stable
...
Drift detected: True ['MonthlyCharges']
```

For real data: `python -m churn.monitor --current new_customers.csv`. PSI below 0.1 is stable, 0.1 to 0.2 is worth watching, above 0.2 means the model is seeing data it wasn't trained on and should be retrained.

## Tests

26 tests run on synthetic customers with the real schema, so they need no download and finish in about 15 seconds. They cover data validation (each kind of bad input), feature engineering, threshold choice, MLflow logging and registry aliases, the quality gate blocking a weak model, every API route including bad input and a missing model, and drift detection.

## Project layout

```
churn/
  schema.py     column names, allowed values and ranges (shared by validation and the API)
  data.py       download, clean, validate
  features.py   feature engineering + preprocessing pipeline
  train.py      model comparison, threshold, quality gate, MLflow, registry
  serve.py      FastAPI prediction service
  monitor.py    PSI drift report
params.yaml     every training setting in one place
tests/          pytest suite with a synthetic data generator
```

## Notes

- MLflow 3 saves sklearn models with skops, which refuses to load types it doesn't know. The training code lists the few types this model uses (`TRUSTED_TYPES` in `train.py`) instead of falling back to pickle.
- The served model is a joblib file, so the serving image pins the same scikit-learn and pandas versions used in training.
- Next steps: a scheduled workflow that runs the drift check on logged predictions and retrains when drift is found, and per-customer explanations with SHAP.

## License

MIT. The dataset is IBM's public Telco Customer Churn sample.
