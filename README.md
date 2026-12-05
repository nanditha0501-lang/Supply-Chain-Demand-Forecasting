# Supply Chain Demand Forecasting

A Streamlit demand-planning dashboard for retail, FMCG, and logistics use cases. It includes a recurrent LSTM baseline, a compact Temporal Fusion Transformer-style model, chronological evaluation, and SHAP-based model explanations.

## Features

- Reproducible sample data for three FMCG products and three distribution centers, with weekly demand, price, promotions, holidays, inventory, and lead time.
- Upload a CSV and select the date, demand, and numeric feature columns.
- Select product/location (or other low-cardinality dimensions), lookback window, forecast horizon, and model. Leaving dimensions at “All” forecasts portfolio demand (demand is summed per date and numeric covariates are averaged).
- Train an LSTM or TFT-style network on a chronological training split and evaluate on a held-out period (MAE, RMSE, MAPE).
- Plot and download a multi-step forecast; inspect mean absolute SHAP importance for the first forecast step.

## Run locally

Python 3.10 or newer is recommended.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Run the focused tests with:

```powershell
python -m unittest discover -s tests -v
```

## CSV format

Provide one row per time step for the selected product/location. Required fields are a parseable date column, a nonnegative demand target, and at least one numeric feature. Include demand itself in the selected features to provide its history to the forecaster. Numeric covariates such as price, promotion, inventory, or lead time are optional. Rows are sorted by date; duplicate dates keep the last record.

## Modeling notes

The TFT-style implementation combines learned variable selection, an LSTM encoder, gated residual output, and multi-head attention. It is intentionally compact and trains on CPU or CUDA. The app uses only observed historical covariates and assumes future inputs remain at their last observed values; provide a planning layer for known promotions, prices, or inventory before using forecasts operationally. SHAP uses KernelExplainer against the trained model and summarizes attribution across recent validation examples and lags.

This starter is a decision-support prototype, not a production replenishment system. Validate data quality, backtest across multiple cutoffs, and account for stockouts, censored demand, intermittent demand, and business constraints before deployment.
