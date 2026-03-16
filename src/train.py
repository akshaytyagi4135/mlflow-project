"""Model training and MLflow logging logic."""

from __future__ import annotations

import os
from pathlib import Path

# Keep Matplotlib cache local to the project so runs work in sandboxed environments.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / ".matplotlib"),
)

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from src.evaluate import regression_metrics, save_metrics_report
from src.preprocess import build_preprocessor

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def get_model(model_name: str, random_state: int = 42):
    """Instantiate a supported regression model by name."""
    normalized = model_name.strip().lower()

    if normalized == "linear_regression":
        return LinearRegression()
    if normalized == "random_forest":
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_split=4,
            random_state=random_state,
        )
    if normalized == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError(
                "xgboost is not available. Install the dependency and ensure its runtime libraries exist."
            ) from exc
        return XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=random_state,
        )
    raise ValueError("Unsupported model. Choose from: linear_regression, random_forest, xgboost")


def create_residual_plot(y_true, y_pred, output_path: str | Path) -> Path:
    """Save a residual plot to help inspect model fit."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    residuals = y_true - y_pred
    plt.figure(figsize=(8, 5))
    plt.scatter(y_pred, residuals, color="#176087", edgecolor="white", alpha=0.85)
    plt.axhline(0, color="#bc412b", linestyle="--", linewidth=1.5)
    plt.xlabel("Predicted Price")
    plt.ylabel("Residual")
    plt.title("Residual Plot")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def train_and_log_model(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    model_name: str,
    experiment_name: str,
    tracking_uri: str,
    random_state: int = 42,
    output_dir: str | Path = "models",
):
    """Train the selected model, evaluate it, and log the run to MLflow."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    preprocessor = build_preprocessor(x_train)
    estimator = get_model(model_name, random_state=random_state)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )

    with mlflow.start_run(run_name=model_name):
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        metrics = regression_metrics(y_test, predictions)

        mlflow.log_params(
            {
                "model_type": model_name,
                "random_state": random_state,
                "train_rows": len(x_train),
                "test_rows": len(x_test),
                "feature_count": x_train.shape[1],
            }
        )
        mlflow.log_metrics(metrics)

        metrics_path = save_metrics_report(metrics, output_path / f"{model_name}_metrics.json")
        plot_path = create_residual_plot(y_test, predictions, output_path / f"{model_name}_residuals.png")

        mlflow.log_artifact(str(metrics_path), artifact_path="reports")
        mlflow.log_artifact(str(plot_path), artifact_path="plots")

        sample_input = x_test.head(5)
        signature = infer_signature(sample_input, pipeline.predict(sample_input))
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            signature=signature,
            input_example=sample_input,
        )

        model_file = output_path / f"{model_name}_model.joblib"
        joblib.dump(pipeline, model_file)
        mlflow.log_artifact(str(model_file), artifact_path="serialized_model")

        return {
            "model_path": str(model_file),
            "metrics": metrics,
        }
