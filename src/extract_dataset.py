
from pathlib import Path
import pandas as pd

# Define file paths
ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/raw/CMO-Historical-Data-Monthly.xlsx"
OUTPUT_FILE = ROOT / "data/processed/colombo_tea_prices.csv"

# Load the Monthly Prices worksheet
df = pd.read_excel(
    INPUT_FILE,
    sheet_name="Monthly Prices",
    header=4
)

# Extract the date and Colombo tea price columns
tea_df = df.iloc[:, [0, df.columns.get_loc("Tea, Colombo")]].copy()

# Rename columns
tea_df.columns = ["date", "tea_price_usd_kg"]

# Keep only valid monthly date rows
tea_df = tea_df[
    tea_df["date"].astype(str).str.fullmatch(r"\d{4}M\d{2}")
].copy()

# Convert date to datetime
tea_df["date"] = pd.to_datetime(
    tea_df["date"],
    format="%YM%m"
)

# Convert tea prices to numeric values
tea_df["tea_price_usd_kg"] = pd.to_numeric(
    tea_df["tea_price_usd_kg"],
    errors="coerce"
)

# Sort records chronologically
tea_df = tea_df.sort_values("date").reset_index(drop=True)

# Validate data quality
print("Dataset shape:", tea_df.shape)
print("\nMissing values:")
print(tea_df.isnull().sum())

print("\nDuplicate dates:")
print(tea_df["date"].duplicated().sum())

print("\nFirst five records:")
print(tea_df.head())

print("\nLast five records:")
print(tea_df.tail())

# Save the extracted dataset
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

tea_df.to_csv(
    OUTPUT_FILE,
    index=False,
    date_format="%Y-%m-%d"
)

print(f"\nDataset saved to: {OUTPUT_FILE}")
