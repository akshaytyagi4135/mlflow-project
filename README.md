# MLflow Project

This project is a complete local machine learning workflow built with Python, scikit-learn, and MLflow. It trains a house-price regression model, tracks experiments, logs metrics and parameters, stores artifacts, and saves the trained model for later prediction.

## Project Overview

The repository includes:

- A tabular CSV dataset in `data/dataset.csv`
- Modular data loading, preprocessing, training, evaluation, and prediction code in `src/`
- MLflow tracking with parameters, metrics, artifacts, and model logging
- A CLI entry point in `main.py`
- An `MLproject` file for reproducible MLflow runs
- A `conda.yaml`, `requirements.txt`, and `Dockerfile` for environment setup

## Project Structure

```text
mlflow-project/
├── data/
│   └── dataset.csv
├── src/
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
├── notebooks/
│   └── experiment.ipynb
├── mlruns/
├── MLproject
├── conda.yaml
├── requirements.txt
├── Dockerfile
├── README.md
└── main.py
```

## Installation

### Option 1: pip

```bash
pip install -r requirements.txt
```

### Option 2: conda

```bash
conda env create -f conda.yaml
conda activate mlflow-project-env
```

## How To Run

Run the default experiment:

```bash
python main.py --model random_forest
```

Run a different model:

```bash
python main.py --model linear_regression
python main.py --model xgboost
```

Run through MLflow:

```bash
mlflow run .
mlflow run . -P model=xgboost
```

## Start The MLflow UI

From the project root:

```bash
mlflow ui --backend-store-uri ./mlruns
```

Then open `http://127.0.0.1:5000` in your browser.

## What Gets Logged

Each run logs:

- Parameters such as model type, train/test split, and random seed
- Metrics including RMSE, MAE, and R2
- The trained sklearn pipeline as an MLflow model
- Artifacts such as a residual plot and metrics JSON report
- A serialized `.joblib` model in `models/`

## Prediction

You can load the saved model from `models/` and use `src/predict.py` for batch predictions in your own scripts.

## Docker

Build and run the container:

```bash
docker build -t mlflow-project .
docker run --rm -p 5000:5000 mlflow-project
```

## Notes

- The dataset intentionally contains a few missing values so the preprocessing pipeline can demonstrate imputation.
- The MLflow tracking store is local and writes to the `mlruns/` directory.
