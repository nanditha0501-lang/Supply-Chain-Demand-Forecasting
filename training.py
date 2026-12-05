"""Model training, evaluation, and SHAP-based forecast explanations."""

import numpy as np
import pandas as pd
import shap
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def train_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 30,
    learning_rate: float = 0.001,
    batch_size: int = 32,
) -> list[float]:
    """Train a forecasting model and return its per-epoch training losses."""
    if epochs < 1 or learning_rate <= 0 or batch_size < 1:
        raise ValueError("Epochs, learning rate, and batch size must be positive.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    dataset = TensorDataset(
        torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float()
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()
    losses = []

    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)
        losses.append(total_loss / len(dataset))
    return losses


def predict(model: nn.Module, inputs: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Run batched inference and return predictions as a NumPy array."""
    device = next(model.parameters()).device
    model.eval()
    results = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(inputs[start:start + batch_size]).float().to(device)
            results.append(model(batch).cpu().numpy())
    return np.concatenate(results, axis=0)


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate MAE, RMSE, and guarded MAPE."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Actual and predicted values must have the same non-empty shape.")
    error = predicted - actual
    nonzero = np.abs(actual) > 1e-8
    mape = float(np.mean(np.abs(error[nonzero] / actual[nonzero])) * 100) if nonzero.any() else 0.0
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(np.square(error)))),
        "MAPE": mape,
    }


def explain_with_shap(
    model: nn.Module,
    background: np.ndarray,
    samples: np.ndarray,
    feature_names: list[str],
    max_evaluations: int = 100,
) -> pd.DataFrame:
    """Explain the first forecast horizon and aggregate attributions by input feature."""
    if not len(background) or not len(samples):
        raise ValueError("SHAP needs at least one background window and one sample.")
    lookback, feature_count = samples.shape[1:]
    if feature_count != len(feature_names):
        raise ValueError("Feature names must match the sample feature dimension.")
    background_flat = background.reshape(len(background), -1)
    samples_flat = samples.reshape(len(samples), -1)
    device = next(model.parameters()).device

    def forecast_first_horizon(flat_inputs: np.ndarray) -> np.ndarray:
        shaped = flat_inputs.reshape(-1, lookback, feature_count).astype(np.float32)
        model.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(shaped).to(device)
            return model(tensor)[:, 0].cpu().numpy()

    explainer = shap.KernelExplainer(forecast_first_horizon, background_flat)
    shap_values = explainer.shap_values(
        samples_flat,
        nsamples=max(1, min(max_evaluations, 2 * samples_flat.shape[1] + 1)),
        silent=True,
    )
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    attributions = np.asarray(shap_values)
    if attributions.ndim == 3:
        attributions = attributions[..., 0]
    importance = np.abs(attributions).reshape(
        len(samples), lookback, feature_count
    ).mean(axis=(0, 1))
    return (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": importance})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
