# Stage 1: train the model inside the build, so the image always matches the code.
FROM python:3.12-slim AS train
WORKDIR /app
COPY requirements.txt requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY churn ./churn
COPY params.yaml .
RUN python -m churn.train --no-mlflow

# Stage 2: a small serving image without MLflow or training code paths.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 MODEL_PATH=/app/models/model.joblib
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY churn ./churn
COPY --from=train /app/models ./models
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["sh", "-c", "uvicorn churn.serve:app --host 0.0.0.0 --port ${PORT:-8000}"]
