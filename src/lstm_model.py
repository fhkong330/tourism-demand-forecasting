"""
LSTM baseline model for tourism demand forecasting.
"""

import json
import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

from config import (
    FIGURES_DIR,
    METRICS_DIR,
    RESULTS_DIR,
    LSTM_PARAMS,
    RANDOM_SEED,
    ensure_directories,
)
from feature_engineering import run_feature_engineering_pipeline


# ============================================================
# Reproducibility
# ============================================================

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# 1 Load feature engineered data
# ============================================================

def load_feature_engineered_data():
    """
    Run feature engineering pipeline and return processed arrays.
    """
    print("Loading feature-engineered data for LSTM...")

    return run_feature_engineering_pipeline()


# ============================================================
# 2 Convert to torch tensors
# ============================================================

def convert_to_torch_tensors(
    X_train, y_train, X_valid, y_valid, X_test, y_test
):
    """
    Convert numpy arrays to torch tensors.
    """
    print("Converting numpy arrays to torch tensors...")

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

    X_valid_tensor = torch.tensor(X_valid, dtype=torch.float32)
    y_valid_tensor = torch.tensor(y_valid, dtype=torch.float32).view(-1, 1)

    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

    return (
        X_train_tensor, y_train_tensor,
        X_valid_tensor, y_valid_tensor,
        X_test_tensor, y_test_tensor
    )


# ============================================================
# 3 Build dataloaders
# ============================================================

def build_tensor_dataloaders(
    X_train_tensor, y_train_tensor,
    X_valid_tensor, y_valid_tensor
):
    """
    Build DataLoaders for training and validation.
    """
    print("Building DataLoaders...")

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    valid_dataset = TensorDataset(X_valid_tensor, y_valid_tensor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=LSTM_PARAMS["batch_size"],
        shuffle=False,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=LSTM_PARAMS["batch_size"],
        shuffle=False,
    )

    return train_loader, valid_loader


# ============================================================
# 4 LSTM model
# ============================================================

class TourismLSTMModel(nn.Module):
    """
    Basic LSTM regression model for tourism forecasting.
    """

    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers,
        dropout,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        """
        x shape: (batch_size, lookback, features)
        """
        lstm_out, _ = self.lstm(x)

        # Use the last time step representation
        last_hidden = lstm_out[:, -1, :]

        output = self.fc(last_hidden)

        return output


# ============================================================
# 5 Train / evaluate helpers
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    Train model for one epoch.
    """
    model.train()
    running_loss = 0.0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        preds = model(X_batch)
        loss = criterion(preds, y_batch)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * X_batch.size(0)

    epoch_loss = running_loss / len(loader.dataset)

    return epoch_loss


def evaluate_one_epoch(model, loader, criterion, device):
    """
    Evaluate model on validation data.
    """
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            preds = model(X_batch)
            loss = criterion(preds, y_batch)

            running_loss += loss.item() * X_batch.size(0)

    epoch_loss = running_loss / len(loader.dataset)

    return epoch_loss


# ============================================================
# 6 Train full model
# ============================================================

def train_lstm_model(train_loader, valid_loader, device):
    """
    Train the LSTM model and keep the best validation checkpoint.
    """
    print("Training LSTM model...")

    model = TourismLSTMModel(
        input_size=LSTM_PARAMS["input_size"],
        hidden_size=LSTM_PARAMS["hidden_size"],
        num_layers=LSTM_PARAMS["num_layers"],
        dropout=LSTM_PARAMS["dropout"],
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LSTM_PARAMS["learning_rate"]
    )

    best_valid_loss = float("inf")
    best_model_state = None

    history = {
        "train_loss": [],
        "valid_loss": [],
    }

    for epoch in range(LSTM_PARAMS["epochs"]):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        valid_loss = evaluate_one_epoch(
            model, valid_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["valid_loss"].append(valid_loss)

        print(
            f"Epoch {epoch+1}/{LSTM_PARAMS['epochs']} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Valid Loss: {valid_loss:.6f}"
        )

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_model_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model_state)
    # Load best model weights
    model.load_state_dict(best_model_state)

    # ------------------------------------------------------------
    # Save best model checkpoint
    # ------------------------------------------------------------
    model_dir = RESULTS_DIR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "lstm_best_model.pt"

    torch.save(best_model_state, model_path)

    print(f"Saved best LSTM model to {model_path}")

    return model, history

    return model, history


# ============================================================
# 7 Predict
# ============================================================

def predict_with_lstm(model, X_tensor, device):
    """
    Generate predictions using trained LSTM model.
    """
    model.eval()

    X_tensor = X_tensor.to(device)

    with torch.no_grad():
        preds = model(X_tensor).cpu().numpy().flatten()

    return preds


# ============================================================
# 8 Metrics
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
# 9 Plot predictions
# ============================================================

def plot_lstm_predictions(y_valid, valid_pred, y_test, test_pred):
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

    plt.title("LSTM: Actual vs Predicted")
    plt.xlabel("Time Index")
    plt.ylabel("Total Visitors")
    plt.legend()
    plt.tight_layout()

    output_path = FIGURES_DIR / "lstm_forecast.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved figure to {output_path}")


# ============================================================
# 10 Plot training history
# ============================================================

def plot_training_history(history):
    """
    Plot LSTM train/validation loss over epochs.
    """
    plt.figure(figsize=(10, 5))

    plt.plot(history["train_loss"], label="Train Loss", linewidth=2)
    plt.plot(history["valid_loss"], label="Validation Loss", linewidth=2)

    plt.title("LSTM Training History")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.tight_layout()

    output_path = FIGURES_DIR / "lstm_training_history.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved figure to {output_path}")


# ============================================================
# 11 Save metrics
# ============================================================

def save_lstm_metrics(metrics_dict, filename):
    """
    Save LSTM metrics to JSON file.
    """
    output_path = METRICS_DIR / filename

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=4)

    print(f"Saved metrics to {output_path}")


# ============================================================
# 12 Run full pipeline
# ============================================================

def run_lstm_pipeline():
    """
    Execute the full LSTM baseline pipeline.
    """
    from sklearn.preprocessing import MinMaxScaler

    print("Starting LSTM baseline pipeline...")

    ensure_directories()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    (
        X_train, y_train,
        X_valid, y_valid,
        X_test, y_test
    ) = load_feature_engineered_data()

    # ============================================================
    # Scale target y for neural network training
    # ============================================================
    print("Scaling target y for LSTM training...")

    y_scaler = MinMaxScaler()

    y_train_scaled = y_scaler.fit_transform(
        y_train.reshape(-1, 1)
    ).flatten()

    y_valid_scaled = y_scaler.transform(
        y_valid.reshape(-1, 1)
    ).flatten()

    y_test_scaled = y_scaler.transform(
        y_test.reshape(-1, 1)
    ).flatten()

    (
        X_train_tensor, y_train_tensor,
        X_valid_tensor, y_valid_tensor,
        X_test_tensor, y_test_tensor
    ) = convert_to_torch_tensors(
        X_train, y_train_scaled,
        X_valid, y_valid_scaled,
        X_test, y_test_scaled
    )

    train_loader, valid_loader = build_tensor_dataloaders(
        X_train_tensor, y_train_tensor,
        X_valid_tensor, y_valid_tensor
    )

    model, history = train_lstm_model(train_loader, valid_loader, device)

    # ============================================================
    # Predict in scaled space, then inverse transform
    # ============================================================
    valid_pred_scaled = predict_with_lstm(model, X_valid_tensor, device)
    test_pred_scaled = predict_with_lstm(model, X_test_tensor, device)

    valid_pred = y_scaler.inverse_transform(
        valid_pred_scaled.reshape(-1, 1)
    ).flatten()

    test_pred = y_scaler.inverse_transform(
        test_pred_scaled.reshape(-1, 1)
    ).flatten()

    # ============================================================
    # Debug prints
    # ============================================================
    print("\n--- Prediction Debug ---")
    print("valid_pred[:10]")
    print(valid_pred[:10])

    print("\ny_valid[:10]")
    print(y_valid[:10])

    print("\ntest_pred[:10]")
    print(test_pred[:10])

    print("\ny_test[:10]")
    print(y_test[:10])

    print("\n--- Scale Check ---")
    print("y_valid min/max:")
    print(y_valid.min(), y_valid.max())

    print("valid_pred min/max:")
    print(valid_pred.min(), valid_pred.max())

    print("y_test min/max:")
    print(y_test.min(), y_test.max())

    print("test_pred min/max:")
    print(test_pred.min(), test_pred.max())

    valid_metrics = calculate_regression_metrics(y_valid, valid_pred)
    test_metrics = calculate_regression_metrics(y_test, test_pred)

    plot_lstm_predictions(y_valid, valid_pred, y_test, test_pred)
    plot_training_history(history)

    results = {
        "LSTM": {
            "params": LSTM_PARAMS,
            "validation_metrics": valid_metrics,
            "test_metrics": test_metrics,
        }
    }

    save_lstm_metrics(results, "lstm_metrics.json")

    print("LSTM baseline pipeline completed.")
    print(json.dumps(results, indent=4))

    return results

if __name__ == "__main__":
    run_lstm_pipeline()



