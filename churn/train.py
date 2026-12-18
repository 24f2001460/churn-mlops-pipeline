"""Train candidate models, pick the best by cross-validation, check it against a
quality gate, then save it and register it in MLflow.

    python -m churn.train                 # uses params.yaml
    python -m churn.train --no-mlflow     # skip experiment tracking
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split

from .data import DataValidationError, download, load
from .features import build_pipeline
from .schema import FEATURES, TARGET

TRUSTED_TYPES = ["churn.features.add_features", "numpy.dtype", "sklearn.tree._tree.Tree"]


class QualityGateError(RuntimeError):
    pass


def make_model(name: str, hp: dict, seed: int):
    if name == "logreg":
        return LogisticRegression(max_iter=2000, class_weight="balanced", **hp)
    if name == "random_forest":
        return RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=seed, **hp)
    if name == "hist_gb":
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=seed, **hp)
    raise ValueError(f"Unknown model '{name}'")


def best_threshold(y_true, proba) -> float:
    """Probability cut-off with the best F1, chosen on out-of-fold training predictions
    so the test set stays untouched."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def capture_rate(y_true, proba, top_share: float = 0.2) -> float:
    """Share of all churners found if we contact only the riskiest `top_share` of customers."""
    y_true = np.asarray(y_true)
    n = max(1, int(len(proba) * top_share))
    top = np.argsort(-np.asarray(proba))[:n]
    return float(y_true[top].sum() / max(1, y_true.sum()))


def evaluate(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "capture_rate_top20": round(capture_rate(y_true, proba, 0.2), 4),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def train(params: dict, data: pd.DataFrame, out_dir: Path, use_mlflow: bool = True) -> dict:
    seed = params["seed"]
    X, y = data[FEATURES], data[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=params["data"]["test_size"], stratify=y, random_state=seed)
    cv = StratifiedKFold(params["cv_folds"], shuffle=True, random_state=seed)

    if use_mlflow:
        import mlflow

        mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
        mlflow.set_experiment(params["mlflow"]["experiment"])

    # 1. Compare candidate models with cross-validation on the training set only.
    candidates = []
    for name, hp in params["models"].items():
        hp = hp or {}
        start = time.perf_counter()
        scores = cross_validate(
            build_pipeline(make_model(name, hp, seed)), X_train, y_train, cv=cv, scoring=["roc_auc", "average_precision"]
        )
        result = {
            "model": name,
            "cv_roc_auc": round(float(scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
            "cv_pr_auc": round(float(scores["test_average_precision"].mean()), 4),
            "cv_seconds": round(time.perf_counter() - start, 2),
        }
        candidates.append(result)
        if use_mlflow:
            with mlflow.start_run(run_name=f"cv-{name}"):
                mlflow.set_tag("stage", "model-selection")
                mlflow.log_params({"model": name, **hp})
                mlflow.log_metrics({k: v for k, v in result.items() if k != "model"})

    # 2. Refit the winner, pick its threshold, and score it once on the held-out test set.
    best = max(candidates, key=lambda r: r["cv_roc_auc"])
    hp = params["models"][best["model"]] or {}
    pipeline = build_pipeline(make_model(best["model"], hp, seed))
    oof = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = best_threshold(y_train, oof)
    pipeline.fit(X_train, y_train)
    metrics = evaluate(y_test, pipeline.predict_proba(X_test)[:, 1], threshold)

    gate = params["quality_gate"]["min_roc_auc"]
    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report = {
        "model": best["model"],
        "params": hp,
        "threshold": round(threshold, 4),
        "test": metrics,
        "baseline_accuracy_predict_no_churn": round(float(1 - y_test.mean()), 4),
        "candidates": candidates,
        "quality_gate": {"min_roc_auc": gate, "passed": metrics["roc_auc"] >= gate},
        "rows": {"train": len(X_train), "test": len(X_test), "churn_rate": round(float(y.mean()), 4)},
        "trained_at": trained_at,
        "git_sha": os.getenv("GITHUB_SHA"),
        "registered_version": None,
    }

    # 3. Log the final run; register the model only if it passed the gate.
    if use_mlflow:
        from mlflow import MlflowClient
        from mlflow.models import infer_signature

        with mlflow.start_run(run_name=f"final-{best['model']}"):
            mlflow.set_tag("stage", "final")
            mlflow.log_params({"model": best["model"], "threshold": report["threshold"], **hp})
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
            mlflow.log_dict(report, "metrics.json")
            if report["quality_gate"]["passed"]:
                name = params["mlflow"]["registered_model"]
                info = mlflow.sklearn.log_model(
                    pipeline,
                    name="model",
                    signature=infer_signature(X_test.head(50), pipeline.predict_proba(X_test.head(50))[:, 1]),
                    input_example=X_test.head(3),
                    registered_model_name=name,
                    # MLflow saves sklearn models with skops, which refuses unknown types on load.
                    # These are our own feature function and standard sklearn/numpy types.
                    skops_trusted_types=TRUSTED_TYPES,
                )
                version = info.registered_model_version
                MlflowClient().set_registered_model_alias(name, "champion", version)
                report["registered_version"] = int(version)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    if not report["quality_gate"]["passed"]:
        raise QualityGateError(f"Test ROC-AUC {metrics['roc_auc']} is below the gate of {gate}. Model not saved.")

    joblib.dump(
        {
            "pipeline": pipeline,
            "threshold": threshold,
            "model": best["model"],
            "trained_at": trained_at,
            "metrics": metrics,
            "registered_version": report["registered_version"],
        },
        out_dir / "model.joblib",
    )
    X_train.to_csv(out_dir / "reference.csv", index=False)  # baseline for drift checks
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    params = yaml.safe_load(Path(args.params).read_text())
    try:
        data = load(download(Path(params["data"]["path"])))
        report = train(params, data, Path(params["output_dir"]), use_mlflow=not args.no_mlflow)
    except (DataValidationError, QualityGateError) as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 1

    print(f"{'model':<15}{'CV ROC-AUC':>12}{'CV PR-AUC':>12}")
    for c in report["candidates"]:
        print(f"{c['model']:<15}{c['cv_roc_auc']:>8.4f} ±{c['cv_roc_auc_std']:.3f}{c['cv_pr_auc']:>10.4f}")
    t = report["test"]
    print(f"\nChosen: {report['model']} (threshold {report['threshold']})")
    print(f"Test ROC-AUC {t['roc_auc']}  PR-AUC {t['pr_auc']}  F1 {t['f1']}  recall {t['recall']}  precision {t['precision']}")
    print(f"Top 20% riskiest customers contain {t['capture_rate_top20']:.0%} of all churners")
    if report["registered_version"]:
        print(f"Registered as {params['mlflow']['registered_model']} v{report['registered_version']} (alias: champion)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
