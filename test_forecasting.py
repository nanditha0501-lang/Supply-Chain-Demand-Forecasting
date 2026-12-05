import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from supply_chain_forecasting.data import (  # noqa: E402
    generate_demo_data,
    make_windows,
    prepare_series,
)
from supply_chain_forecasting.models import (  # noqa: E402
    LSTMForecaster,
    TemporalFusionForecaster,
)
from supply_chain_forecasting.training import regression_metrics  # noqa: E402


class ForecastingTests(unittest.TestCase):
    def test_demo_data_has_supply_chain_covariates(self):
        data = generate_demo_data(periods=60)
        self.assertTrue({"date", "product", "location", "demand", "promotion"} <= set(data))
        self.assertEqual(data["product"].nunique(), 3)

    def test_windows_are_chronological_and_have_expected_shapes(self):
        data = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=100, freq="W"),
            "demand": np.arange(100, dtype=float) + 10,
            "promotion": np.arange(100) % 2,
        })
        series = prepare_series(data, "date", "demand", ["demand", "promotion"])
        windows = make_windows(series, "date", "demand", ["demand", "promotion"], 12, 4)
        self.assertEqual(windows.x_train.shape[1:], (12, 2))
        self.assertEqual(windows.y_train.shape[1], 4)
        self.assertEqual(windows.x_validation.shape[1:], (12, 2))
        self.assertTrue(np.all(np.isfinite(windows.x_train)))

    def test_models_return_multi_step_forecasts(self):
        torch = __import__("torch")
        torch_input = torch.zeros(3, 12, 4)
        for model in (
            LSTMForecaster(4, 16, 3),
            TemporalFusionForecaster(4, 16, 3),
        ):
            self.assertEqual(tuple(model(torch_input).shape), (3, 3))

    def test_metrics_and_mape_zero_guard(self):
        metrics = regression_metrics(np.array([0, 10]), np.array([4, 12]))
        self.assertAlmostEqual(metrics["MAE"], 3.0)
        self.assertAlmostEqual(metrics["RMSE"], np.sqrt(10))
        self.assertAlmostEqual(metrics["MAPE"], 20.0)


if __name__ == "__main__":
    unittest.main()
