"""Training, holdout evaluation, model persistence and prediction."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .config import (
    DEFAULT_DATA_PATH, FEATURE, TARGET, RANDOM_STATE, TEST_SIZE,
    MODEL_PATH, METRICS_PATH, PLOT_PATH
)
from .data import load_dataset

def train_model(data_path=DEFAULT_DATA_PATH, model_path=MODEL_PATH,
                metrics_path=METRICS_PATH, plot_path=PLOT_PATH):
    df = load_dataset(data_path)
    X = df[[FEATURE]]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    evaluation_model = LinearRegression()
    evaluation_model.fit(X_train, y_train)
    test_predictions = evaluation_model.predict(X_test)

    metrics = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "mae": float(mean_absolute_error(y_test, test_predictions)),
        "mse": float(mean_squared_error(y_test, test_predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, test_predictions))),
        "r2": float(r2_score(y_test, test_predictions)) if len(y_test) >= 2 else None,
        "slope": float(evaluation_model.coef_[0]),
        "intercept": float(evaluation_model.intercept_),
        "feature": FEATURE,
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
    }

    # Refit on all available rows for the model used by the prediction command.
    final_model = LinearRegression()
    final_model.fit(X, y)

    model_path = Path(model_path)
    metrics_path = Path(metrics_path)
    plot_path = Path(plot_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X_test[FEATURE], y_test, label="Actual (holdout)")
    order = np.argsort(X_test[FEATURE].to_numpy())
    ax.plot(
        X_test[FEATURE].to_numpy()[order],
        np.asarray(test_predictions)[order],
        label="Predicted (holdout)"
    )
    ax.set(title="Study Hours vs Marks — Holdout Evaluation",
           xlabel="Study hours", ylabel="Marks")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    return final_model, metrics

def load_model(model_path=MODEL_PATH):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}. Run `python train.py` first.")
    return joblib.load(model_path)

def predict_marks(model, hours):
    try:
        value = float(hours)
    except (TypeError, ValueError):
        raise ValueError("Study hours must be a numeric value.") from None
    if not np.isfinite(value) or value < 0 or value > 24:
        raise ValueError("Study hours must be a finite number between 0 and 24.")
    prediction = float(model.predict(pd.DataFrame({FEATURE: [value]}))[0])
    if not np.isfinite(prediction):
        raise ValueError("Model returned a non-finite prediction.")
    return min(100.0, max(0.0, prediction))
