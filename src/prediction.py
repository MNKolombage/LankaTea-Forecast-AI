
from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import json

from .feature_engineering import create_features


ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = ROOT / "models"


def load_models():

    lightgbm_model = joblib.load(
        MODELS_DIR / "lightgbm_model.joblib"
    )

    best_model = joblib.load(
        MODELS_DIR / "best_model.joblib"
    )

    with open(
        MODELS_DIR / "model_metadata.json",
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    return lightgbm_model, best_model, metadata


def prepare_forecast_input(history, features):

    history = history[
        ["date", "tea_price_usd_kg"]
    ].copy()

    history["date"] = pd.to_datetime(
        history["date"]
    )

    history = history.sort_values(
        "date"
    ).reset_index(drop=True)

    if len(history) < 12:
        raise ValueError(
            "At least 12 months of history are required."
        )

    if history["date"].isna().any():
        raise ValueError("Invalid dates detected.")

    if history["date"].duplicated().any():
        raise ValueError("Duplicate dates detected.")

    expected_dates = pd.date_range(
        start=history["date"].min(),
        periods=len(history),
        freq="MS"
    )

    if not pd.DatetimeIndex(
        history["date"]
    ).equals(expected_dates):

        raise ValueError(
            "Historical prices must cover consecutive months."
        )

    prices = pd.to_numeric(
        history["tea_price_usd_kg"],
        errors="coerce"
    )

    if not np.isfinite(prices).all():
        raise ValueError(
            "All prices must be valid numbers."
        )

    if (prices <= 0).any():
        raise ValueError(
            "Tea prices must be greater than zero."
        )

    history["tea_price_usd_kg"] = prices

    next_date = (
        history["date"].max()
        + pd.offsets.MonthBegin(1)
    )

    future_row = pd.DataFrame({
        "date": [next_date],
        "tea_price_usd_kg": [np.nan]
    })

    combined = pd.concat(
        [history, future_row],
        ignore_index=True
    )

    feature_data = create_features(combined)

    model_input = feature_data[
        features
    ].tail(1)

    if not np.isfinite(
        model_input.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Unable to calculate valid forecast features."
        )

    return model_input, next_date


def predict_price(
    history,
    method,
    lightgbm_model,
    best_model,
    metadata
):

    model_input, forecast_date = (
        prepare_forecast_input(
            history,
            metadata["features"]
        )
    )

    if method == "LightGBM":

        prediction = lightgbm_model.predict(
            model_input
        )[0]

        model_name = "LightGBM (Tuned)"

    elif method == "Selected Model":

        model_name = best_model["model_name"]

        if model_name == "Naive Forecast":

            prediction = model_input[
                "lag_1"
            ].iloc[0]

        else:

            prediction = best_model[
                "model"
            ].predict(model_input)[0]

    else:

        raise ValueError(
            "Unknown forecasting method."
        )

    if not np.isfinite(prediction):
        raise ValueError(
            "The model returned an invalid prediction."
        )

    return {
        "forecast_date": forecast_date,
        "prediction": float(prediction),
        "model_name": model_name
    }
