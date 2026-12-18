export MLFLOW_DISABLE_TELEMETRY=true

.PHONY: install train test lint serve monitor mlflow-ui docker clean

install:
	pip install -r requirements.txt -r requirements-dev.txt

train:          ## download data (first time), compare models, register the best
	python -m churn.train

test:
	pytest -q

lint:
	ruff check .

serve:          ## prediction API on http://localhost:8000/docs
	uvicorn churn.serve:app --reload

monitor:        ## drift check against a simulated future batch
	python -m churn.monitor --simulate

mlflow-ui:      ## experiment tracking UI on http://localhost:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db

docker:
	docker build -t churn-api .
	docker run --rm -p 8000:8000 churn-api

clean:
	rm -rf models reports mlflow.db mlruns .pytest_cache
