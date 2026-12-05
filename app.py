"""Streamlit dashboard for supply chain demand forecasting."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).parent / "src"))

from supply_chain_forecasting.data import (  # noqa: E402
    generate_demo_data,
    make_windows,
    prepare_series,
)
from supply_chain_forecasting.models import (  # noqa: E402
    LSTMForecaster,
    TemporalFusionForecaster,
)
from supply_chain_forecasting.training import (  # noqa: E402
    explain_with_shap,
    predict,
    regression_metrics,
    train_model,
)

st.set_page_config(page_title="Supply Chain Demand Forecasting", page_icon="📦", layout="wide")
st.title("📦 Supply Chain Demand Forecasting")
st.caption("AI planning for retail, FMCG, and logistics teams — LSTM · TFT · SHAP")


@st.cache_data
def demo_data() -> pd.DataFrame:
    return generate_demo_data()


with st.sidebar:
    st.header("Data")
    uploaded_file = st.file_uploader("Upload CSV (optional)", type="csv")
    st.caption("CSV needs a date, demand target, and numeric history/covariates.")

raw = pd.read_csv(uploaded_file) if uploaded_file else demo_data()
columns = raw.columns.tolist()
date_guess = "date" if "date" in columns else columns[0]
target_guess = "demand" if "demand" in columns else columns[-1]

with st.sidebar:
    date_column = st.selectbox("Date column", columns, index=columns.index(date_guess))
    target_column = st.selectbox("Demand column", columns, index=columns.index(target_guess))
    group_columns = [c for c in columns if c not in (date_column, target_column)]
    selected_groups = {}
    for column in group_columns:
        if (
            pd.api.types.is_object_dtype(raw[column])
            or isinstance(raw[column].dtype, pd.CategoricalDtype)
        ) and raw[column].nunique(dropna=True) <= 20:
            choices = ["All"] + sorted(raw[column].dropna().astype(str).unique().tolist())
            selected = st.selectbox(f"{column.title()}", choices)
            if selected != "All":
                selected_groups[column] = selected

numeric_candidates = [
    column for column in columns
    if column not in (date_column, target_column) and pd.api.types.is_numeric_dtype(raw[column])
]
default_features = [target_column] + numeric_candidates[:4]
with st.sidebar:
    feature_options = list(dict.fromkeys(default_features + numeric_candidates))
    feature_columns = st.multiselect(
        "Input features (include demand history)", feature_options, default=default_features
    )
    model_name = st.selectbox("Forecast model", ["TFT", "LSTM"])
    lookback = st.slider("History window (weeks/rows)", 8, 52, 26)
    horizon = st.slider("Forecast horizon (weeks/rows)", 1, 12, 4)
    epochs = st.slider("Training epochs", 5, 100, 25, step=5)

filtered = raw.copy()
for column, value in selected_groups.items():
    filtered = filtered[filtered[column].astype(str) == value]

if not feature_columns:
    st.warning("Select at least one input feature in the sidebar.")
    st.stop()

filtered[date_column] = pd.to_datetime(filtered[date_column], errors="coerce")
for column in set([target_column, *feature_columns]):
    filtered[column] = pd.to_numeric(filtered[column], errors="coerce")
filtered = filtered.dropna(subset=[date_column, target_column])
aggregations = {target_column: "sum"}
aggregations.update({
    column: "mean" for column in feature_columns if column != target_column
})
filtered = filtered.groupby(date_column, as_index=False).agg(aggregations)

try:
    series = prepare_series(filtered, date_column, target_column, feature_columns)
    windows = make_windows(
        series, date_column, target_column, feature_columns, lookback, horizon
    )
except ValueError as error:
    st.error(str(error))
    st.stop()

history, forecast_tab, explain_tab = st.tabs(
    ["📈 Demand & data", "🔮 Forecast", "🧭 Explainability"]
)
with history:
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Observations", f"{len(series):,}")
    metric_b.metric("Latest demand", f"{series[target_column].iloc[-1]:,.1f}")
    metric_c.metric("Selected inputs", str(len(feature_columns)))
    st.plotly_chart(
        px.line(series, x=date_column, y=target_column, title="Historical demand"),
        use_container_width=True,
    )
    st.dataframe(series.tail(12), use_container_width=True, hide_index=True)

model_class = TemporalFusionForecaster if model_name == "TFT" else LSTMForecaster
model = model_class(len(feature_columns), 32, horizon)
cache_key = (
    model_name, tuple(feature_columns), lookback, horizon, epochs,
    int(pd.util.hash_pandas_object(series, index=True).sum()),
    tuple(selected_groups.items()),
)
with forecast_tab:
    if st.button(f"Train {model_name} and generate forecast", type="primary"):
        with st.spinner(f"Training {model_name} on chronological training windows..."):
            losses = train_model(model, windows.x_train, windows.y_train, epochs=epochs)
            st.session_state["forecast_result"] = {
                "key": cache_key,
                "model": model,
                "losses": losses,
                "validation_prediction": predict(model, windows.x_validation),
            }
        st.success("Training complete. Your forecast is shown below.")
    st.caption("Train here; validation metrics and predictions will appear below.")

result = st.session_state.get("forecast_result")
if result and result["key"] == cache_key:
    validation_actual = (
        windows.y_validation * windows.target_scale + windows.target_mean
    )
    validation_predicted = (
        result["validation_prediction"] * windows.target_scale + windows.target_mean
    )
    scores = regression_metrics(validation_actual, validation_predicted)
    with forecast_tab:
        st.subheader(f"{model_name} — {horizon}-step forecast")
        for column, (name, value) in zip(st.columns(3), scores.items()):
            column.metric(name, f"{value:,.2f}" + ("%" if name == "MAPE" else ""))
        with torch.no_grad():
            next_scaled = predict(result["model"], windows.x_latest)[0]
        next_demand = np.maximum(0, next_scaled * windows.target_scale + windows.target_mean)
        observed_dates = series[date_column]
        frequency = (
            pd.infer_freq(observed_dates.tail(20))
            if len(observed_dates) >= 3 else None
        )
        if frequency is None:
            frequency = observed_dates.diff().dropna().median()
        future_dates = pd.date_range(
            start=windows.latest_date, periods=horizon + 1, freq=frequency
        )[1:]
        forecast_frame = pd.DataFrame({"date": future_dates, "forecast_demand": next_demand})
        history_frame = series[[date_column, target_column]].rename(
            columns={date_column: "date", target_column: "demand"}
        )
        plot_data = history_frame.tail(52).merge(forecast_frame, on="date", how="outer")
        plot = px.line(
            plot_data, x="date", y=["demand", "forecast_demand"],
            title="Actual demand and forecast",
        )
        st.plotly_chart(plot, use_container_width=True)
        st.dataframe(forecast_frame, use_container_width=True, hide_index=True)
        st.caption(
            "Validation uses a chronological holdout. Future inputs are assumed to remain "
            "at their latest observed values; plan known promotions and supply constraints separately."
        )
        st.download_button(
            "Download forecast CSV",
            forecast_frame.to_csv(index=False).encode("utf-8"),
            file_name="supply_chain_demand_forecast.csv",
            mime="text/csv",
        )
    with explain_tab:
        st.subheader("SHAP feature importance")
        st.write(
            "Kernel SHAP attributes the first forecast step to historical model inputs. "
            "Values are averaged over recent validation windows and all lags."
        )
        sample_count = min(3, len(windows.x_validation))
        if st.button("Calculate SHAP explanations"):
            with st.spinner("Calculating model-agnostic SHAP attributions..."):
                importance = explain_with_shap(
                    result["model"],
                    windows.x_train[:min(20, len(windows.x_train))],
                    windows.x_validation[-sample_count:],
                    feature_columns,
                    max_evaluations=80,
                )
                st.session_state["shap_result"] = (cache_key, importance)
        shap_result = st.session_state.get("shap_result")
        if shap_result and shap_result[0] == cache_key:
            st.plotly_chart(
                px.bar(
                    shap_result[1], x="mean_abs_shap", y="feature", orientation="h",
                    title="Mean absolute SHAP value",
                ).update_layout(yaxis={"categoryorder": "total ascending"}),
                use_container_width=True,
            )
            st.dataframe(shap_result[1], use_container_width=True, hide_index=True)
else:
    with forecast_tab:
        st.info("Train a model to see its validation metrics and demand forecast.")
    with explain_tab:
        st.info("Train a model first, then calculate SHAP explanations.")
