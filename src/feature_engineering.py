
from pathlib import Path

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data/processed/colombo_tea_prices.csv"
)

OUTPUT_FILE = (
    ROOT / "data/processed/tea_features.csv"
)


def create_features(df):
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    price = df["tea_price_usd_kg"]

    # 1. Lag features
    for lag in [1, 2, 3, 6, 12]:
        df[f"lag_{lag}"] = price.shift(lag)

    # 2. Rolling average features
    for window in [3, 6, 12]:
        df[f"rolling_mean_{window}"] = (
            price.shift(1).rolling(window).mean()
        )

    # 3. Rolling standard deviation features
    for window in [3, 6]:
        df[f"rolling_std_{window}"] = (
            price.shift(1).rolling(window).std()
        )

    # 4. Previous monthly price change
    df["price_change"] = (
        price.shift(1) - price.shift(2)
    )

    # 5. Cyclical month encoding
    month = df["date"].dt.month

    df["month_sin"] = np.sin(
        2 * np.pi * (month - 1) / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * (month - 1) / 12
    )

    return df


if __name__ == "__main__":

    df = pd.read_csv(INPUT_FILE)

    features_df = create_features(df)

    print("Shape before removing missing values:")
    print(features_df.shape)

    # Remove initial rows without sufficient history
    features_df = features_df.dropna().reset_index(drop=True)

    print("\nFinal dataset shape:")
    print(features_df.shape)

    print("\nMissing values:")
    print(features_df.isnull().sum())

    print("\nFirst five rows:")
    print(features_df.head())

    features_df.to_csv(
        OUTPUT_FILE,
        index=False,
        date_format="%Y-%m-%d"
    )

    print(f"\nDataset saved to: {OUTPUT_FILE}")
