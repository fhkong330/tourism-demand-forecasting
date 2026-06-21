"""
XGBoost baseline model for tourism demand forecasting.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor

from config import (
    FIGURES_DIR,
    METRICS_DIR,
    XGB_PARAMS,
    ensure_directories,
)
from feature_engineering import run_feature_engineering_pipeline


# ============================================================
# 1 Load feature engineered data
# ============================================================

def load_feature_engineered_data():
    """
    Run feature engineering pipeline and return train/valid/test arrays.
    """
    print("Loading feature-engineered data for XGBoost...")

    return run_feature_engineering_pipeline()


# ============================================================
# 2 Flatten sequence features
# ============================================================

def flatten_sequence_features(X):
    """
    Flatten 3D sequence input into 2D tabular features for XGBoost.

    Parameters
    ----------
    X : np.ndarray
        Shape = (samples, lookback, features)

    Returns
    -------
    np.ndarray
        Shape = (samples, lookback * features)
    """
    print("Flattening sequence features for XGBoost...")

    n_samples = X.shape[0]
    flattened_X = X.reshape(n_samples, -1)

    return flattened_X


# ============================================================
# 3 Fit XGBoost model
# ============================================================

def fit_xgboost_model(X_train, y_train):
    """
    Fit XGBoost regressor on training data.
    """
    print("Fitting XGBoost model...")

    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X_train, y_train)

    return model


# ============================================================
# 4 Metrics
# ============================================================

def mean_absolute_error(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mean_absolute_percentage_error(y_true, y_pred):
    eps = 1e-8
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100)


def calculate_regression_metrics(y_true, y_pred):
    """
    Calculate MAE, RMSE, and MAPE.
    """
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAPE": mean_absolute_percentage_error(y_true, y_pred),
    }


# ============================================================
# 5 Save metrics
# ============================================================

def save_xgboost_metrics(metrics_dict, filename):
    """
    Save XGBoost metrics to JSON file.
    """
    output_path = METRICS_DIR / filename

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=4)

    print(f"Saved metrics to {output_path}")


# ============================================================
# 6 Plot predictions
# ============================================================

def plot_xgboost_predictions(y_valid, valid_pred, y_test, test_pred):
    """
    Plot actual vs predicted values for validation and test sets.
    """
    plt.figure(figsize=(12, 6))

    valid_x = np.arange(len(y_valid))
    test_x = np.arange(len(y_valid), len(y_valid) + len(y_test))

    plt.plot(valid_x, y_valid, label="Validation Actual", linewidth=2)
    plt.plot(valid_x, valid_pred, label="Validation Predicted", linewidth=2)

    plt.plot(test_x, y_test, label="Test Actual", linewidth=2)
    plt.plot(test_x, test_pred, label="Test Predicted", linewidth=2)

    plt.axvline(x=len(y_valid), linestyle="--", linewidth=1, label="Test Start")

    plt.title("XGBoost: Actual vs Predicted")
    plt.xlabel("Time Index")
    plt.ylabel("Total Visitors")
    plt.legend()
    plt.tight_layout()

    output_path = FIGURES_DIR / "xgboost_forecast.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved figure to {output_path}")


# ============================================================
# 7 Run full pipeline
# ============================================================

def run_xgboost_pipeline():
    """
    Execute the full XGBoost baseline pipeline.

    Returns
    -------
    dict
        Validation and test metrics for XGBoost.
    """
    print("Starting XGBoost baseline pipeline...")

    ensure_directories()

    X_train, y_train, X_valid, y_valid, X_test, y_test = load_feature_engineered_data()

    X_train_flat = flatten_sequence_features(X_train)
    X_valid_flat = flatten_sequence_features(X_valid)
    X_test_flat = flatten_sequence_features(X_test)

    # ---------------- Validation forecast ----------------
    model = fit_xgboost_model(X_train_flat, y_train)
    valid_pred = model.predict(X_valid_flat)

    valid_metrics = calculate_regression_metrics(y_valid, valid_pred)

    # ---------------- Test forecast ----------------
    X_train_valid_flat = np.vstack([X_train_flat, X_valid_flat])
    y_train_valid = np.concatenate([y_train, y_valid])

    refit_model = fit_xgboost_model(X_train_valid_flat, y_train_valid)
    test_pred = refit_model.predict(X_test_flat)

    test_metrics = calculate_regression_metrics(y_test, test_pred)

    plot_xgboost_predictions(y_valid, valid_pred, y_test, test_pred)

    results = {
        "XGBoost": {
            "params": XGB_PARAMS,
            "validation_metrics": valid_metrics,
            "test_metrics": test_metrics,
        }
    }

    save_xgboost_metrics(results, "xgboost_metrics.json")

    print("XGBoost baseline pipeline completed.")
    print(json.dumps(results, indent=4))

    return results


if __name__ == "__main__":
    run_xgboost_pipeline()



