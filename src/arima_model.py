"""
ARIMA and SARIMA baseline models for tourism demand forecasting.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from config import (
    PROCESSED_DATA_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    TARGET_COL,
    TRAIN_RATIO,
    VALID_RATIO,
    ARIMA_ORDER,
    SARIMA_ORDER,
    SARIMA_SEASONAL_ORDER,
    ensure_directories,
)


# ============================================================
# 1 Load univariate series
# ============================================================

def load_univariate_series() -> pd.Series:
    """
    Load the processed tourism dataset and return a univariate time series.

    Returns
    -------
    pd.Series
        Monthly total visitor series indexed by date.
    """
    file_path = PROCESSED_DATA_DIR / "tourism_dataset.csv"

    print("Loading processed dataset for ARIMA/SARIMA...")

    df = pd.read_csv(file_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    series = df.set_index("date")[TARGET_COL].astype(float)
    series = series.asfreq("MS")

    return series


# ============================================================
# 2 Split train / valid / test
# ============================================================

def split_series_train_valid_test(
    series: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Split the univariate series into train, validation, and test subsets.

    Parameters
    ----------
    series : pd.Series
        Full univariate time series.

    Returns
    -------
    train_series, valid_series, test_series : tuple[pd.Series, pd.Series, pd.Series]
    """
    print("Splitting univariate series...")

    n = len(series)
    train_end = int(n * TRAIN_RATIO)
    valid_end = int(n * (TRAIN_RATIO + VALID_RATIO))

    train_series = series.iloc[:train_end]
    valid_series = series.iloc[train_end:valid_end]
    test_series = series.iloc[valid_end:]

    print(
        f"Train length: {len(train_series)}, "
        f"Valid length: {len(valid_series)}, "
        f"Test length: {len(test_series)}"
    )

    return train_series, valid_series, test_series


# ============================================================
# 3 Fit ARIMA
# ============================================================

def fit_arima_model(train_series: pd.Series):
    """
    Fit an ARIMA model on the training series.

    Parameters
    ----------
    train_series : pd.Series

    Returns
    -------
    fitted_model
    """
    print(f"Fitting ARIMA{ARIMA_ORDER}...")

    model = ARIMA(train_series, order=ARIMA_ORDER)
    fitted_model = model.fit()

    return fitted_model


# ============================================================
# 4 Fit SARIMA
# ============================================================

def fit_sarima_model(train_series: pd.Series):
    """
    Fit a SARIMA model on the training series.

    Parameters
    ----------
    train_series : pd.Series

    Returns
    -------
    fitted_model
    """
    print(
        f"Fitting SARIMA{SARIMA_ORDER}x{SARIMA_SEASONAL_ORDER}..."
    )

    model = SARIMAX(
        train_series,
        order=SARIMA_ORDER,
        seasonal_order=SARIMA_SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted_model = model.fit(disp=False)

    return fitted_model


# ============================================================
# 5 Forecast helper
# ============================================================

def forecast_with_model(fitted_model, steps: int) -> np.ndarray:
    """
    Forecast future values using a fitted ARIMA/SARIMA model.

    Parameters
    ----------
    fitted_model
        Fitted statsmodels object.
    steps : int
        Number of periods to forecast.

    Returns
    -------
    np.ndarray
        Forecast values.
    """
    forecast = fitted_model.forecast(steps=steps)
    return np.asarray(forecast, dtype=float)


# ============================================================
# 6 Metrics
# ============================================================

def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mean_absolute_percentage_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    eps = 1e-8
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100)


def calculate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """
    Calculate MAE, RMSE, and MAPE.

    Returns
    -------
    dict
    """
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAPE": mean_absolute_percentage_error(y_true, y_pred),
    }


# ============================================================
# 7 Save metrics
# ============================================================

def save_baseline_metrics(metrics_dict: dict, filename: str) -> None:
    """
    Save metrics to JSON file.

    Parameters
    ----------
    metrics_dict : dict
    filename : str
    """
    output_path = METRICS_DIR / filename

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=4)

    print(f"Saved metrics to {output_path}")


# ============================================================
# 8 Plot forecast vs actual
# ============================================================

def plot_forecast_vs_actual(
    full_series: pd.Series,
    train_series: pd.Series,
    valid_series: pd.Series,
    test_series: pd.Series,
    valid_pred: np.ndarray,
    test_pred: np.ndarray,
    model_name: str,
) -> None:
    """
    Plot actual vs forecast for validation and test periods.
    """
    plt.figure(figsize=(12, 6))

    plt.plot(
        full_series.index,
        full_series.values,
        label="Actual",
        linewidth=2,
    )

    plt.axvline(
        x=valid_series.index[0],
        linestyle="--",
        linewidth=1,
        label="Validation Start",
    )
    plt.axvline(
        x=test_series.index[0],
        linestyle="--",
        linewidth=1,
        label="Test Start",
    )

    plt.plot(
        valid_series.index,
        valid_pred,
        label=f"{model_name} Valid Forecast",
        linewidth=2,
    )
    plt.plot(
        test_series.index,
        test_pred,
        label=f"{model_name} Test Forecast",
        linewidth=2,
    )

    plt.title(f"{model_name}: Actual vs Forecast")
    plt.xlabel("Date")
    plt.ylabel("Total Visitors")
    plt.legend()
    plt.tight_layout()

    output_path = FIGURES_DIR / f"{model_name.lower()}_forecast.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved figure to {output_path}")


# ============================================================
# 9 Run full pipeline
# ============================================================

def run_arima_sarima_pipeline() -> dict:
    """
    Run the full ARIMA/SARIMA baseline pipeline.

    Returns
    -------
    dict
        Summary dictionary containing metrics.
    """
    print("Starting ARIMA/SARIMA baseline pipeline...")

    ensure_directories()

    full_series = load_univariate_series()
    train_series, valid_series, test_series = split_series_train_valid_test(
        full_series
    )

    # ---------------- ARIMA ----------------
    arima_model = fit_arima_model(train_series)

    arima_valid_pred = forecast_with_model(arima_model, len(valid_series))

    arima_train_plus_valid = pd.concat([train_series, valid_series])
    arima_model_refit = ARIMA(
        arima_train_plus_valid,
        order=ARIMA_ORDER,
    ).fit()
    arima_test_pred = forecast_with_model(arima_model_refit, len(test_series))

    arima_valid_metrics = calculate_regression_metrics(
        valid_series.values,
        arima_valid_pred,
    )
    arima_test_metrics = calculate_regression_metrics(
        test_series.values,
        arima_test_pred,
    )

    plot_forecast_vs_actual(
        full_series=full_series,
        train_series=train_series,
        valid_series=valid_series,
        test_series=test_series,
        valid_pred=arima_valid_pred,
        test_pred=arima_test_pred,
        model_name="ARIMA",
    )

    # ---------------- SARIMA ----------------
    sarima_model = fit_sarima_model(train_series)

    sarima_valid_pred = forecast_with_model(sarima_model, len(valid_series))

    sarima_train_plus_valid = pd.concat([train_series, valid_series])
    sarima_model_refit = SARIMAX(
        sarima_train_plus_valid,
        order=SARIMA_ORDER,
        seasonal_order=SARIMA_SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    sarima_test_pred = forecast_with_model(sarima_model_refit, len(test_series))

    sarima_valid_metrics = calculate_regression_metrics(
        valid_series.values,
        sarima_valid_pred,
    )
    sarima_test_metrics = calculate_regression_metrics(
        test_series.values,
        sarima_test_pred,
    )

    plot_forecast_vs_actual(
        full_series=full_series,
        train_series=train_series,
        valid_series=valid_series,
        test_series=test_series,
        valid_pred=sarima_valid_pred,
        test_pred=sarima_test_pred,
        model_name="SARIMA",
    )

    results = {
        "ARIMA": {
            "order": ARIMA_ORDER,
            "validation_metrics": arima_valid_metrics,
            "test_metrics": arima_test_metrics,
        },
        "SARIMA": {
            "order": SARIMA_ORDER,
            "seasonal_order": SARIMA_SEASONAL_ORDER,
            "validation_metrics": sarima_valid_metrics,
            "test_metrics": sarima_test_metrics,
        },
    }

    save_baseline_metrics(results, "arima_sarima_metrics.json")

    print("ARIMA/SARIMA baseline pipeline completed.")
    print(json.dumps(results, indent=4))

    return results


if __name__ == "__main__":
    run_arima_sarima_pipeline()

