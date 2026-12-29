# Colombo Tea Auction Price Dataset

## Dataset Overview

This dataset contains historical monthly Colombo tea auction prices in Sri Lanka, expressed in nominal United States dollars per kilogram (USD/kg).

It was prepared for the LankaTea Forecast AI project, which aims to forecast monthly tea auction prices using machine learning.

## Data Source

- Publisher: World Bank
- Dataset: Commodity Price Data (The Pink Sheet)
- Commodity: Tea, Colombo
- Original worksheet: Monthly Prices
- Source update: December 2, 2026
- Source URL: https://www.worldbank.org/en/research/commodity-markets

## Dataset Information

| Attribute | Description |
|---|---|
| Number of records | 803 |
| Number of columns | 2 |
| Frequency | Monthly |
| Start date | January 1960 |
| End date | November 2026 |
| Missing values | 0 |
| Duplicate dates | 0 |
| Geographical context | Colombo, Sri Lanka |

## Column Descriptions

| Column | Data Type | Description |
|---|---|---|
| date | Date | First day of the observation month |
| tea_price_usd_kg | Float | Monthly Colombo tea price in nominal USD per kilogram |

## Processed Machine Learning Dataset

The tea_features.csv file contains engineered historical price and seasonal features.

- Number of records: 791
- Number of columns: 15
- Target variable: tea_price_usd_kg

The first twelve observations are excluded because sufficient historical data is not available to calculate all lag features.

## Data Preparation

The Colombo tea price series was extracted from the original World Bank Excel workbook. Metadata rows and unrelated commodity columns were excluded. Dates were standardized and observations were sorted chronologically.

Lag features, rolling statistics, historical price changes and cyclical month features were generated for machine learning.

## Known Limitations

- The dataset contains monthly rather than daily observations.
- Prices are nominal and are not adjusted for inflation.
- Weather, exchange rates, tea production and international demand are not included as separate features.
- Historical patterns may not accurately represent future market conditions.
- Unexpected economic or environmental events may affect forecasting accuracy.

## Intended Use

Academic research, time-series forecasting and machine learning experimentation.

## Attribution and Licence

Original data published by the World Bank. Users should refer to the original source and its applicable data licensing terms before redistribution or commercial use.