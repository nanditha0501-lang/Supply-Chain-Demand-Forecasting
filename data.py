"""Data generation, preparation, and chronological windowing."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class WindowedData:
    """Chronologically split sequence data with target scaling metadata."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_validation: np.ndarray
    y_validation: np.ndarray
    x_latest: np.ndarray
    feature_names: list[str]
    target_mean: float
    target_scale: float
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    latest_date: pd.Timestamp


def generate_demo_data(periods: int = 260, seed: int = 42) -> pd.DataFrame:
    """Create reproducible weekly demand data for retail and FMCG supply chains."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=periods, freq="W")
    products = {
        "Beverages": ("Sparkling Water", 820),
        "Pantry": ("Breakfast Cereal", 540),
        "Personal Care": ("Laundry Detergent", 390),
    }
    locations = {"North DC": 1.0, "Central DC": 0.82, "South DC": 0.68}
    rows = []

    for category, (product, base_demand) in products.items():
        for location, location_factor in locations.items():
            phase = rng.uniform(0, 2 * np.pi)
            for index, date in enumerate(dates):
                promotion = int(rng.random() < 0.16)
                holiday = int(date.month in (11, 12) and date.day > 7)
                seasonal = 1 + 0.12 * np.sin(2 * np.pi * index / 52 + phase)
                trend = 1 + 0.0007 * index
                price = 3.2 + 0.35 * np.sin(2 * np.pi * index / 26 + phase)
                demand = (
                    base_demand * location_factor * seasonal * trend
                    * (1.24 if promotion else 1.0)
                    * (1.15 if holiday else 1.0)
                    * (1 - 0.035 * (price - 3.2))
                    + rng.normal(0, base_demand * 0.07)
                )
                lead_time = {"North DC": 3.0, "Central DC": 5.0, "South DC": 7.0}[location]
                rows.append({
                    "date": date,
                    "product": product,
                    "category": category,
                    "location": location,
                    "demand": max(0.0, demand),
                    "unit_price": max(0.5, price),
                    "promotion": promotion,
                    "holiday": holiday,
                    "inventory_on_hand": max(0.0, demand * rng.uniform(1.0, 2.2)),
                    "lead_time_days": lead_time + rng.normal(0, 0.4),
                })
    return pd.DataFrame(rows)


def prepare_series(
    frame: pd.DataFrame,
    date_column: str,
    target_column: str,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Validate, clean, and sort one product/location time series."""
    required = list(dict.fromkeys([date_column, target_column, *feature_columns]))
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing selected columns: {', '.join(missing)}")
    if not feature_columns:
        raise ValueError("Select at least one numeric input feature.")

    series = frame.loc[:, required].copy()
    series[date_column] = pd.to_datetime(series[date_column], errors="coerce")
    for column in [target_column, *feature_columns]:
        series[column] = pd.to_numeric(series[column], errors="coerce")
    series = series.dropna(subset=[date_column, target_column])
    series = series.sort_values(date_column).drop_duplicates(date_column, keep="last")
    series[feature_columns] = series[feature_columns].replace([np.inf, -np.inf], np.nan)
    series[feature_columns] = series[feature_columns].ffill().bfill().fillna(0.0)
    series[target_column] = series[target_column].clip(lower=0)
    return series.reset_index(drop=True)


def make_windows(
    series: pd.DataFrame,
    date_column: str,
    target_column: str,
    feature_columns: list[str],
    lookback: int,
    horizon: int,
    validation_fraction: float = 0.2,
) -> WindowedData:
    """Create scaled train/validation windows without fitting on validation data."""
    if lookback < 2 or horizon < 1:
        raise ValueError("Lookback must be at least 2 and horizon must be positive.")
    if not 0.05 <= validation_fraction <= 0.4:
        raise ValueError("Validation fraction must be between 0.05 and 0.4.")

    values = series[feature_columns].to_numpy(dtype=np.float32)
    targets = series[target_column].to_numpy(dtype=np.float32).reshape(-1, 1)
    split = int(len(series) * (1 - validation_fraction))
    if split <= lookback or len(series) - split < horizon:
        raise ValueError(
            f"Need more history for lookback={lookback}, horizon={horizon}, "
            f"and validation={validation_fraction:.0%}."
        )

    feature_scaler = StandardScaler().fit(values[:split])
    target_scaler = StandardScaler().fit(targets[:split])
    scaled_features = feature_scaler.transform(values).astype(np.float32)
    scaled_targets = target_scaler.transform(targets).astype(np.float32).ravel()

    x_train, y_train = [], []
    for end in range(lookback, split - horizon + 1):
        x_train.append(scaled_features[end - lookback:end])
        y_train.append(scaled_targets[end:end + horizon])

    x_validation, y_validation = [], []
    for end in range(max(lookback, split), len(series) - horizon + 1):
        x_validation.append(scaled_features[end - lookback:end])
        y_validation.append(scaled_targets[end:end + horizon])

    if not x_train or not x_validation:
        raise ValueError("Not enough rows to create both training and validation windows.")
    return WindowedData(
        x_train=np.stack(x_train),
        y_train=np.stack(y_train),
        x_validation=np.stack(x_validation),
        y_validation=np.stack(y_validation),
        x_latest=scaled_features[-lookback:][None, ...],
        feature_names=feature_columns,
        target_mean=float(target_scaler.mean_[0]),
        target_scale=float(target_scaler.scale_[0]),
        feature_mean=feature_scaler.mean_.astype(np.float32),
        feature_scale=feature_scaler.scale_.astype(np.float32),
        latest_date=series[date_column].iloc[-1],
    )
