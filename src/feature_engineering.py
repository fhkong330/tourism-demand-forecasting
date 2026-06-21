import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler

from config import (
    PROCESSED_DATA_DIR,
    FEATURE_COLS,
    TARGET_COL,
    LOOKBACK_WINDOW,
    TRAIN_RATIO,
    VALID_RATIO
)


# ============================================================
# Load processed dataset
# ============================================================

def load_processed_dataset():

    file_path = PROCESSED_DATA_DIR / "tourism_dataset.csv"

    print("Loading processed dataset...")

    df = pd.read_csv(file_path)

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date")

    df = df.reset_index(drop=True)

    return df


# ============================================================
# Validate dataset
# ============================================================

def validate_feature_dataset(df):

    print("Validating dataset columns...")

    required_columns = FEATURE_COLS + [TARGET_COL]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    print("Dataset validation passed.")


# ============================================================
# Build sliding window dataset
# ============================================================

def build_sliding_window_dataset(df):

    print("Building sliding window dataset...")

    feature_data = df[FEATURE_COLS].values
    target_data = df[TARGET_COL].values

    X = []
    y = []

    for i in range(LOOKBACK_WINDOW, len(df)):

        X.append(feature_data[i-LOOKBACK_WINDOW:i])
        y.append(target_data[i])

    X = np.array(X)
    y = np.array(y)

    return X, y


# ============================================================
# Split train validation test
# ============================================================

def split_train_validation_test(X, y):

    print("Splitting dataset...")

    n = len(X)

    train_end = int(n * TRAIN_RATIO)
    valid_end = int(n * (TRAIN_RATIO + VALID_RATIO))

    X_train = X[:train_end]
    y_train = y[:train_end]

    X_valid = X[train_end:valid_end]
    y_valid = y[train_end:valid_end]

    X_test = X[valid_end:]
    y_test = y[valid_end:]

    return X_train, y_train, X_valid, y_valid, X_test, y_test


# ============================================================
# Scale features
# ============================================================

def scale_features(X_train, X_valid, X_test):

    print("Scaling features...")

    scaler = MinMaxScaler()

    n_samples, lookback, n_features = X_train.shape

    X_train_reshaped = X_train.reshape(-1, n_features)
    X_valid_reshaped = X_valid.reshape(-1, n_features)
    X_test_reshaped = X_test.reshape(-1, n_features)

    scaler.fit(X_train_reshaped)

    X_train_scaled = scaler.transform(X_train_reshaped)
    X_valid_scaled = scaler.transform(X_valid_reshaped)
    X_test_scaled = scaler.transform(X_test_reshaped)

    X_train_scaled = X_train_scaled.reshape(n_samples, lookback, n_features)

    X_valid_scaled = X_valid_scaled.reshape(
        X_valid.shape[0], lookback, n_features
    )

    X_test_scaled = X_test_scaled.reshape(
        X_test.shape[0], lookback, n_features
    )

    return X_train_scaled, X_valid_scaled, X_test_scaled


# ============================================================
# Run feature engineering pipeline
# ============================================================

def run_feature_engineering_pipeline():

    print("Starting feature engineering pipeline...")

    df = load_processed_dataset()

    validate_feature_dataset(df)

    X, y = build_sliding_window_dataset(df)

    X_train, y_train, X_valid, y_valid, X_test, y_test = \
        split_train_validation_test(X, y)

    X_train, X_valid, X_test = \
        scale_features(X_train, X_valid, X_test)

    print("Feature engineering completed.")

    print("Train shape:", X_train.shape)
    print("Valid shape:", X_valid.shape)
    print("Test shape:", X_test.shape)

    return X_train, y_train, X_valid, y_valid, X_test, y_test


if __name__ == "__main__":

    run_feature_engineering_pipeline()



