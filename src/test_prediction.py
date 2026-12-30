from pathlib import Path

import pandas as pd

from .prediction import load_models, predict_price


ROOT = Path(__file__).resolve().parents[1]

history = pd.read_csv(
    ROOT / "data/processed/colombo_tea_prices.csv",
    parse_dates=["date"]
)

lightgbm, best_model, metadata = load_models()

for method in ["LightGBM", "Selected Model"]:

    result = predict_price(
        history,
        method,
        lightgbm,
        best_model,
        metadata
    )

    print("\nModel:", result["model_name"])

    print(
        "Forecast month:",
        result["forecast_date"].strftime("%B %Y")
    )

    print(
        "Predicted price:",
        f'${result["prediction"]:.4f}/kg'
    )