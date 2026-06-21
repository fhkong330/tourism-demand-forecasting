"""
Future forecasting module using the final LSTM model.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from config import (
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    FEATURE_COLS,
    TARGET_COL,
    LOOKBACK_WINDOW,
    FORECAST_HORIZON,
    LSTM_PARAMS,
    RANDOM_SEED,
    ensure_directories,
)
from lstm_model import TourismLSTMModel


# ============================================================
# Reproducibility
# ============================================================

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# 1 Load processed dataset
# ============================================================

def load_processed_dataset():
    """
    Load the processed tourism dataset and prepare it for future forecasting.

    For future forecasting, the final available row may contain missing
    country-level visitor features. We forward-fill those feature columns
    so the last forecasting window does not contain NaN values.
    """
    print("Loading processed dataset for future forecasting...")

    file_path = PROCESSED_DATA_DIR / "tourism_dataset.csv"
    df = pd.read_csv(file_path)

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    print(f"Loaded dataset from {file_path}")
    print("Columns:", df.columns.tolist())

    # ------------------------------------------------------------
    # Fix missing feature values for forecasting input only
    # ------------------------------------------------------------
    missing_before = df[FEATURE_COLS].isna().sum()

    if missing_before.sum() > 0:
        print("\nMissing values detected in FEATURE_COLS before fill:")
        print(missing_before[missing_before > 0])

        # Forward fill is appropriate here because we only need a valid
        # final window for recursive forecasting, and future exogenous
        # values are unknown anyway.
        df[FEATURE_COLS] = df[FEATURE_COLS].ffill()

        # Safety fallback in case the first row ever had NaN
        df[FEATURE_COLS] = df[FEATURE_COLS].bfill()

        missing_after = df[FEATURE_COLS].isna().sum()

        print("\nMissing values in FEATURE_COLS after fill:")
        print(missing_after[missing_after > 0] if missing_after.sum() > 0 else "No missing values remaining.")

    return df


# ============================================================
# 2 Fit scalers
# ============================================================

def fit_feature_and_target_scalers(df):
    """
    Fit feature scaler and target scaler on the full historical dataset.
    """
    print("Fitting feature and target scalers...")

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    feature_scaler.fit(df[FEATURE_COLS])
    target_scaler.fit(df[[TARGET_COL]])

    return feature_scaler, target_scaler


# ============================================================
# 3 Load trained LSTM model
# ============================================================

def load_trained_lstm_model(device):
    """
    Load the best trained LSTM model checkpoint.
    """
    print("Loading trained LSTM model checkpoint...")

    model = TourismLSTMModel(
        input_size=LSTM_PARAMS["input_size"],
        hidden_size=LSTM_PARAMS["hidden_size"],
        num_layers=LSTM_PARAMS["num_layers"],
        dropout=LSTM_PARAMS["dropout"],
    ).to(device)

    model_path = RESULTS_DIR / "models" / "lstm_best_model.pt"
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"Loaded model from {model_path}")

    return model


# ============================================================
# 4 Build last known window
# ============================================================

def build_last_known_window(df, feature_scaler):
    """
    Build the last scaled lookback window for recursive forecasting.
    """
    print("Building last known forecasting window...")

    scaled_features = feature_scaler.transform(df[FEATURE_COLS])
    last_window = scaled_features[-LOOKBACK_WINDOW:].copy()

    return last_window


# ============================================================
# 5 Generate next month date / time info
# ============================================================

def generate_next_time_info(last_date):
    """
    Generate next month's date and deterministic calendar features.
    """
    next_date = last_date + pd.DateOffset(months=1)

    return {
        "date": next_date,
        "year": next_date.year,
        "month": next_date.month,
        "quarter": next_date.quarter,
    }


# ============================================================
# 6 Recursive forecasting
# ============================================================

def recursive_multi_step_forecast(
    df,
    model,
    feature_scaler,
    target_scaler,
    device,
    forecast_horizon,
):
    """
    Generate recursive multi-step forecasts for future months.

    Strategy:
    - Use the latest known lookback window
    - Predict next month's total_visitors
    - Roll the window forward
    - Keep country-level visitor features fixed at their latest observed values
    """
    print(f"Generating recursive {forecast_horizon}-step future forecast...")

    future_predictions = []
    future_dates = []

    current_window = build_last_known_window(df, feature_scaler)
    last_date = df["date"].iloc[-1]

    # Latest observed feature row as template
    latest_feature_row = df[FEATURE_COLS].iloc[-1].copy()

    for step in range(forecast_horizon):
        X_input = torch.tensor(
            current_window,
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            pred_scaled = model(X_input).cpu().numpy().flatten()[0]

        pred_value = target_scaler.inverse_transform(
            np.array([[pred_scaled]])
        ).flatten()[0]

        next_time_info = generate_next_time_info(last_date)
        next_date = next_time_info["date"]

        future_dates.append(next_date)
        future_predictions.append(pred_value)

        next_feature_row = latest_feature_row.copy()

        # total_visitors is part of FEATURE_COLS in your project
        if TARGET_COL in next_feature_row.index:
            next_feature_row[TARGET_COL] = pred_value

        # If year / month / quarter are later added into FEATURE_COLS,
        # this code will still work.
        if "year" in next_feature_row.index:
            next_feature_row["year"] = next_time_info["year"]

        if "month" in next_feature_row.index:
            next_feature_row["month"] = next_time_info["month"]

        if "quarter" in next_feature_row.index:
            next_feature_row["quarter"] = next_time_info["quarter"]

        next_feature_scaled = feature_scaler.transform(
            pd.DataFrame([next_feature_row], columns=FEATURE_COLS)
        )[0]

        current_window = np.vstack([current_window[1:], next_feature_scaled])

        latest_feature_row = next_feature_row
        last_date = next_date

        print(
            f"Step {step + 1}/{forecast_horizon} | "
            f"Date: {next_date.date()} | "
            f"Predicted total_visitors: {pred_value:,.0f}"
        )

    forecast_df = pd.DataFrame({
        "date": future_dates,
        "predicted_total_visitors": future_predictions,
    })

    return forecast_df


# ============================================================
# 7 Plot future forecast
# ============================================================

def plot_future_forecast(df, forecast_df):
    """
    Plot historical series and future forecast.
    """
    plt.figure(figsize=(14, 6))

    plt.plot(
        df["date"],
        df[TARGET_COL],
        label="Historical Total Visitors",
        linewidth=2,
    )

    plt.plot(
        forecast_df["date"],
        forecast_df["predicted_total_visitors"],
        label="Future Forecast (LSTM)",
        linewidth=2,
    )

    plt.axvline(
        x=df["date"].iloc[-1],
        linestyle="--",
        linewidth=1,
        label="Forecast Start",
    )

    plt.title("Future Tourism Demand Forecast (Final LSTM Model)")
    plt.xlabel("Date")
    plt.ylabel("Total Visitors")
    plt.legend()
    plt.tight_layout()

    output_path = FIGURES_DIR / "future_forecast_lstm.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved figure to {output_path}")


# ============================================================
# 8 Save forecast results
# ============================================================

def save_forecast_results(forecast_df):
    """
    Save future forecast results to CSV and JSON.
    """
    csv_path = RESULTS_DIR / "future_forecast_lstm.csv"
    json_path = RESULTS_DIR / "future_forecast_lstm.json"

    forecast_df.to_csv(csv_path, index=False)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            forecast_df.assign(
                date=forecast_df["date"].astype(str)
            ).to_dict(orient="records"),
            f,
            indent=4,
        )

    print(f"Saved forecast CSV to {csv_path}")
    print(f"Saved forecast JSON to {json_path}")


# ============================================================
# 9 Run full forecasting pipeline
# ============================================================

def run_future_forecast_pipeline(forecast_horizon=FORECAST_HORIZON):
    """
    Execute the full future forecasting pipeline using the final LSTM model.
    """
    print("Starting future forecast pipeline...")

    ensure_directories()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = load_processed_dataset()
    feature_scaler, target_scaler = fit_feature_and_target_scalers(df)
    model = load_trained_lstm_model(device)

    forecast_df = recursive_multi_step_forecast(
        df=df,
        model=model,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        device=device,
        forecast_horizon=forecast_horizon,
    )

    print("\n=== Future Forecast Results ===")
    print(forecast_df)

    plot_future_forecast(df, forecast_df)
    save_forecast_results(forecast_df)

    print("\nFuture forecast pipeline completed.")

    return forecast_df


if __name__ == "__main__":
    run_future_forecast_pipeline()



