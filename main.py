"""
Main entry point for the tourism demand forecasting project.
有的对应还没有检查修改
"""

import argparse

from data_loader import run_data_loader_pipeline
from feature_engineering import run_feature_engineering_pipeline
from arima_model import run_arima_sarima_pipeline
from xgboost_model import run_xgboost_pipeline
from lstm_model import run_lstm_pipeline
from attention_model import run_attention_pipeline
from evaluate import run_evaluation_pipeline
from future_forecast import run_future_forecast_pipeline


def run_all_models():
    """
    Run all benchmark models.
    """
    print("\n" + "=" * 60)
    print("Running all benchmark models...")
    print("=" * 60)

    run_arima_sarima_pipeline()
    run_xgboost_pipeline()
    run_lstm_pipeline()
    run_attention_pipeline()

    print("\nAll benchmark models completed.")


def run_full_pipeline():
    """
    Run the full project pipeline except future forecasting.
    """
    print("\n" + "=" * 60)
    print("Running full project pipeline...")
    print("=" * 60)

    run_data_loader_pipeline()
    run_feature_engineering_pipeline()
    run_all_models()
    run_evaluation_pipeline()

    print("\nFull project pipeline completed.")


def main():
    parser = argparse.ArgumentParser(
        description="Tourism Demand Forecasting Project Main Entry"
    )

    parser.add_argument(
        "--step",
        type=str,
        required=True,
        choices=[
            "data_loader",
            "feature_engineering",
            "arima",
            "xgboost",
            "lstm",
            "attention",
            "evaluate",
            "forecast",
            "all_models",
            "full_pipeline",
        ],
        help="Which pipeline step to run.",
    )

    parser.add_argument(
        "--forecast_horizon",
        type=int,
        default=12,
        help="Forecast horizon for future forecasting.",
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print(f"Selected step: {args.step}")
    print("=" * 60)

    if args.step == "data_loader":
        run_data_loader_pipeline()

    elif args.step == "feature_engineering":
        run_feature_engineering_pipeline()

    elif args.step == "arima":
        run_arima_sarima_pipeline()

    elif args.step == "xgboost":
        run_xgboost_pipeline()

    elif args.step == "lstm":
        run_lstm_pipeline()

    elif args.step == "attention":
        run_attention_pipeline()

    elif args.step == "evaluate":
        run_evaluation_pipeline()

    elif args.step == "forecast":
        run_future_forecast_pipeline(
            forecast_horizon=args.forecast_horizon
        )

    elif args.step == "all_models":
        run_all_models()

    elif args.step == "full_pipeline":
        run_full_pipeline()


if __name__ == "__main__":
    main()

