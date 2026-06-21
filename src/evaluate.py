"""
Model evaluation and comparison module for tourism demand forecasting.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import (
    METRICS_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    ensure_directories,
)


# ============================================================
# 1 Load metrics files
# ============================================================

def load_json_file(file_path):
    """
    Load a JSON file and return the parsed dictionary.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_metrics():
    """
    Load all available model metrics from results/metrics directory.
    """
    print("Loading model metrics...")

    metrics_files = {
        "arima": METRICS_DIR / "arima_sarima_metrics.json",
        "xgboost": METRICS_DIR / "xgboost_metrics.json",
        "lstm": METRICS_DIR / "lstm_metrics.json",
        "attention": METRICS_DIR / "attention_metrics.json",
    }

    loaded_metrics = {}

    for name, path in metrics_files.items():
        if path.exists():
            loaded_metrics[name] = load_json_file(path)
            print(f"Loaded: {path}")
        else:
            print(f"Warning: metrics file not found -> {path}")

    return loaded_metrics


# ============================================================
# 2 Parse metrics into unified format
# ============================================================

def parse_single_model_metrics(model_name, model_result):
    """
    Convert one model's metrics into a standardized dictionary row.
    """
    validation_metrics = model_result.get("validation_metrics", {})
    test_metrics = model_result.get("test_metrics", {})

    return {
        "Model": model_name,
        "Validation_MAE": validation_metrics.get("MAE"),
        "Validation_RMSE": validation_metrics.get("RMSE"),
        "Validation_MAPE": validation_metrics.get("MAPE"),
        "Test_MAE": test_metrics.get("MAE"),
        "Test_RMSE": test_metrics.get("RMSE"),
        "Test_MAPE": test_metrics.get("MAPE"),
    }


def parse_metrics_files(all_metrics):
    """
    Parse all model metric files into a unified list of rows.
    """
    print("Parsing metrics files...")

    rows = []

    for _, metrics_dict in all_metrics.items():
        for model_name, model_result in metrics_dict.items():
            row = parse_single_model_metrics(model_name, model_result)
            rows.append(row)

    return rows


# ============================================================
# 3 Build comparison table
# ============================================================

def build_comparison_table(parsed_rows):
    """
    Build a comparison DataFrame from parsed metric rows.
    """
    print("Building comparison table...")

    df = pd.DataFrame(parsed_rows)

    if df.empty:
        raise ValueError("No model metrics were found. Please run model pipelines first.")

    return df


# ============================================================
# 4 Rank models
# ============================================================

def rank_models_by_metric(df, metric_col):
    """
    Return a DataFrame sorted by a selected metric in ascending order.
    Lower error is better.
    """
    return df.sort_values(by=metric_col, ascending=True).reset_index(drop=True)


def get_best_model(df, metric_col):
    """
    Return the best model name and metric value for a selected metric.
    """
    best_idx = df[metric_col].idxmin()
    best_row = df.loc[best_idx]

    return {
        "model": best_row["Model"],
        "metric": metric_col,
        "value": float(best_row[metric_col]),
    }


# ============================================================
# 5 Generate summary
# ============================================================

def generate_evaluation_summary(df):
    """
    Generate a text-style summary dictionary for final evaluation.
    """
    print("Generating evaluation summary...")

    best_validation_rmse = get_best_model(df, "Validation_RMSE")
    best_test_rmse = get_best_model(df, "Test_RMSE")

    summary = {
        "best_validation_model_by_rmse": best_validation_rmse,
        "best_test_model_by_rmse": best_test_rmse,
        "notes": [
            "Validation RMSE is used as the primary benchmark metric for model comparison.",
            "Test MAPE should be interpreted with caution because visitor counts during the pandemic period can approach zero, causing percentage errors to explode.",
            "RMSE and MAE are more stable than MAPE under structural shocks and near-zero actual values.",
            "More complex models do not necessarily outperform simpler models on short monthly time series with limited sample size.",
        ]
    }

    return summary


# ============================================================
# 6 Save comparison table
# ============================================================

def save_comparison_table(df, filename="model_comparison.csv"):
    """
    Save comparison DataFrame to CSV.
    """
    output_path = RESULTS_DIR / filename
    df.to_csv(output_path, index=False)
    print(f"Saved comparison table to {output_path}")


# ============================================================
# 7 Plot comparison figure
# ============================================================

def plot_metric_comparison(df):
    """
    Plot Validation RMSE and Test RMSE comparison across models.
    """
    print("Plotting model comparison figure...")

    model_names = df["Model"]

    plt.figure(figsize=(12, 6))
    plt.bar(model_names, df["Validation_RMSE"], alpha=0.8, label="Validation RMSE")
    plt.bar(model_names, df["Test_RMSE"], alpha=0.5, label="Test RMSE")

    plt.title("Model Comparison: Validation vs Test RMSE")
    plt.xlabel("Model")
    plt.ylabel("RMSE")
    plt.legend()
    plt.tight_layout()

    output_path = FIGURES_DIR / "model_rmse_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved figure to {output_path}")


# ============================================================
# 8 Save summary
# ============================================================

def save_evaluation_summary(summary, filename="evaluation_summary.json"):
    """
    Save evaluation summary dictionary to JSON.
    """
    output_path = RESULTS_DIR / filename

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print(f"Saved evaluation summary to {output_path}")


# ============================================================
# 9 Run full evaluation pipeline
# ============================================================

def run_evaluation_pipeline():
    """
    Execute the full evaluation and benchmark comparison pipeline.
    """
    print("Starting evaluation pipeline...")

    ensure_directories()

    all_metrics = load_model_metrics()
    parsed_rows = parse_metrics_files(all_metrics)
    comparison_df = build_comparison_table(parsed_rows)

    print("\n=== Raw Comparison Table ===")
    print(comparison_df)

    validation_ranked_df = rank_models_by_metric(comparison_df, "Validation_RMSE")
    test_ranked_df = rank_models_by_metric(comparison_df, "Test_RMSE")

    print("\n=== Models Ranked by Validation RMSE ===")
    print(validation_ranked_df[["Model", "Validation_RMSE"]])

    print("\n=== Models Ranked by Test RMSE ===")
    print(test_ranked_df[["Model", "Test_RMSE"]])

    summary = generate_evaluation_summary(comparison_df)

    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=4))

    save_comparison_table(comparison_df)
    plot_metric_comparison(comparison_df)
    save_evaluation_summary(summary)

    results = {
        "comparison_table": comparison_df.to_dict(orient="records"),
        "summary": summary,
    }

    print("\nEvaluation pipeline completed.")

    return results


if __name__ == "__main__":
    run_evaluation_pipeline()



