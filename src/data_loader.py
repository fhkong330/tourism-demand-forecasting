"""
Data Loader Module

This module handles:
- Reading raw tourism data
- Cleaning and standardizing column names
- Validating dataset integrity
- Creating time features
- Saving processed dataset
"""

import pandas as pd
from pathlib import Path

from config import (
    RAW_DATA_FILE,
    DATA_SHEET_NAME,
    COLUMN_MAPPING,
    FEATURE_COLS,
    TARGET_COL,
    PROCESSED_DATA_DIR,
    ensure_directories,
)


# ============================================================
# 1 Load Raw Tourism Data
# ============================================================

def load_raw_tourism_data():
    """
    Load raw tourism dataset from Excel.

    Returns
    -------
    raw_df : pandas.DataFrame
        Raw tourism dataset.
    """

    print("Loading raw tourism dataset...")

    raw_df = pd.read_excel(
        RAW_DATA_FILE,
        sheet_name=DATA_SHEET_NAME
    )

    return raw_df


# ============================================================
# 2 Select Required Columns
# ============================================================

def select_required_columns(raw_df):
    """
    Select only columns needed for modeling.

    Parameters
    ----------
    raw_df : DataFrame

    Returns
    -------
    df : DataFrame
    """

    print("Selecting required columns...")

    required_cols = list(COLUMN_MAPPING.keys())

    df = raw_df[required_cols].copy()

    return df


# ============================================================
# 3 Rename Columns
# ============================================================

def rename_columns_standard(df):
    """
    Rename columns using standardized names.

    Returns
    -------
    df : DataFrame
    """

    print("Renaming columns to standardized format...")

    df = df.rename(columns=COLUMN_MAPPING)

    return df


# ============================================================
# 4 Convert Date Column
# ============================================================

def convert_date_column(df):
    """
    Convert date column to datetime and sort.

    Returns
    -------
    df : DataFrame
    """

    print("Converting date column...")

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date")

    df = df.reset_index(drop=True)

    return df


# ============================================================
# 5 Validate Dataset
# ============================================================

def validate_dataset_integrity(df):
    """
    Validate dataset integrity.

    Checks:
    - Missing values
    - Duplicate dates
    - Sorted time index
    """

    print("Validating dataset integrity...")

    if df.isnull().sum().sum() > 0:
        print("Warning: Dataset contains missing values.")

    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates detected.")

    if not df["date"].is_monotonic_increasing:
        raise ValueError("Dates are not sorted.")

    print("Dataset validation complete.")


# ============================================================
# 6 Add Time Features
# ============================================================

def add_time_features(df):
    """
    Add time-based features.

    Returns
    -------
    df : DataFrame
    """

    print("Adding time features...")

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter

    return df


# ============================================================
# 7 Save Processed Dataset
# ============================================================

def save_processed_dataset(df):
    """
    Save cleaned dataset to processed folder.
    """

    print("Saving processed dataset...")

    output_path = PROCESSED_DATA_DIR / "tourism_dataset.csv"

    df.to_csv(output_path, index=False)

    print(f"Saved dataset to {output_path}")


# ============================================================
# 8 Run Full Data Loader Pipeline
# ============================================================

def run_data_loader_pipeline():
    """
    Execute the complete data loading pipeline.

    Returns
    -------
    df : DataFrame
    """

    print("Starting data loader pipeline...")

    ensure_directories()

    raw_df = load_raw_tourism_data()

    df = select_required_columns(raw_df)

    df = rename_columns_standard(df)

    df = convert_date_column(df)

    validate_dataset_integrity(df)

    df = add_time_features(df)

    save_processed_dataset(df)

    print("Data loader pipeline completed.")

    return df


# ============================================================
# Script Entry
# ============================================================

if __name__ == "__main__":

    dataset = run_data_loader_pipeline()

    print(dataset.head())


