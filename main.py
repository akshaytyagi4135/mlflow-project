"""CLI entry point for local training and MLflow logging."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data_loader import load_dataset, split_dataset
from src.train import train_and_log_model


def parse_args():
    """Build the command-line interface for experiment runs."""
    parser = argparse.ArgumentParser(description="Train a regression model with MLflow tracking.")
    parser.add_argument(
        "--model",
        default="random_forest",
        choices=["linear_regression", "random_forest", "xgboost"],
        help="Model to train.",
    )
    parser.add_argument(
        "--data-path",
        default="data/dataset.csv",
        help="Path to the local CSV dataset.",
    )
    parser.add_argument(
        "--target-column",
        default="target_price",
        help="Name of the prediction target column.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of rows to keep for evaluation.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for split and model training.",
    )
    parser.add_argument(
        "--experiment-name",
        default="house-price-regression",
        help="MLflow experiment name.",
    )
    return parser.parse_args()


def main():
    """Run the full local training pipeline."""
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    tracking_uri = (project_root / "mlruns").resolve().as_uri()

    dataframe = load_dataset(project_root / args.data_path)
    x_train, x_test, y_train, y_test = split_dataset(
        dataframe=dataframe,
        target_column=args.target_column,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    result = train_and_log_model(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        model_name=args.model,
        experiment_name=args.experiment_name,
        tracking_uri=tracking_uri,
        random_state=args.random_state,
        output_dir=project_root / "models",
    )

    print("Training complete.")
    print(f"Saved model: {result['model_path']}")
    print(f"Metrics: {result['metrics']}")


if __name__ == "__main__":
    main()
