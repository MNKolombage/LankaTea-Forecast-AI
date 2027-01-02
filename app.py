from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np

from src.prediction import (
    load_models,
    predict_price
)


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data/processed"

RESULTS_DIR = ROOT / "results"


st.set_page_config(
    page_title="LankaTea Forecast AI",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero-banner {
        background: linear-gradient(
            120deg,
            #123e2b,
            #2e7d32
        );
        color: white;
        padding: 35px;
        border-radius: 16px;
        margin-bottom: 25px;
    }

    .hero-banner h1 {
        color: white;
        margin-bottom: 8px;
    }

    .hero-banner p {
        color: #e1f2df;
        font-size: 17px;
    }

    [data-testid="stMetric"] {
        background-color: #f0f6f0;
        border: 1px solid #dce8dc;
        padding: 18px;
        border-radius: 12px;
    }

    /* Sidebar navigation */
    [data-testid="stSidebar"] [aria-label="Navigation"] {
        gap: 4px;
    }

    /* Navigation items */
    [data-testid="stSidebar"] [aria-label="Navigation"]
    [data-testid="stRadioOption"] {
        width: 100%;
        box-sizing: border-box;
        padding: 12px 14px;
        border-left: 3px solid transparent;
        border-radius: 6px;
        cursor: pointer;
        transition: background-color 0.2s ease;
    }

    /* Hide radio button circles */
    [data-testid="stSidebar"] [aria-label="Navigation"]
    [data-testid="stRadioOption"] > div > div:first-child {
        display: none;
    }

    /* Navigation text */
    [data-testid="stSidebar"] [aria-label="Navigation"]
    [data-testid="stRadioOption"] p {
        font-size: 15px;
        font-weight: 500;
        color: #466052;
    }

    /* Hover effect */
    [data-testid="stSidebar"] [aria-label="Navigation"]
    [data-testid="stRadioOption"]:hover {
        background-color: #E5EFE5;
    }

    /* Active navigation tab */
    [data-testid="stSidebar"] [aria-label="Navigation"]
    [data-testid="stRadioOption"][data-selected="true"] {
        background-color: #DCEBDC;
        border-left-color: #2E7D32;
    }

    /* Active navigation text */
    [data-testid="stSidebar"] [aria-label="Navigation"]
    [data-testid="stRadioOption"][data-selected="true"] p {
        color: #216B35;
        font-weight: 600;
    }

    /* Keyboard navigation focus */
    [data-testid="stSidebar"] [aria-label="Navigation"]
    [data-testid="stRadioOption"]:focus-within {
        outline: 2px solid #2E7D32;
        outline-offset: -2px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

@st.cache_data
def load_data():

    history = pd.read_csv(
        DATA_DIR / "colombo_tea_prices.csv",
        parse_dates=["date"]
    )

    return history.sort_values(
        "date"
    ).reset_index(drop=True)


@st.cache_resource
def get_models():

    return load_models()


try:

    history = load_data()

    lightgbm_model, best_model, metadata = (
        get_models()
    )

except Exception as error:

    st.error(
        f"Unable to load project files: {error}"
    )

    st.stop()

with st.sidebar:

    st.title("🍃 LankaTea AI")

    st.caption(
        "Ceylon Tea Price Forecasting"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Price Forecast",
            "Model Performance",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### Project Information")

    st.write("**Model:** LightGBM")

    st.write("**Forecast horizon:** 1 month")

    st.write("**Price unit:** USD/kg")

    st.caption(
        "CM4371 – Machine Learning & Pattern Recognition"
    )




if page == "Dashboard":

    st.markdown(
        """
        <div class="hero-banner">
            <h1>LankaTea Forecast AI</h1>
            <p>
                Intelligent monthly tea auction
                price forecasting for Sri Lanka.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    latest = history.iloc[-1]

    previous = history.iloc[-2]

    latest_price = latest[
        "tea_price_usd_kg"
    ]

    previous_price = previous[
        "tea_price_usd_kg"
    ]

    change = (
        (latest_price - previous_price)
        / previous_price
    ) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Latest Auction Price",
        f"${latest_price:.2f}/kg",
        f"{change:+.2f}%"
    )

    col2.metric(
        "Historical Records",
        f"{len(history):,}"
    )

    col3.metric(
        "Average Historical Price",
        f'${history["tea_price_usd_kg"].mean():.2f}'
    )

    col4.metric(
        "Forecast Horizon",
        "1 Month"
    )

    st.caption(
        "Latest observation: "
        + latest["date"].strftime("%B %Y")
    )

    st.divider()

    st.subheader("Historical Tea Price Trends")

    period = st.selectbox(
        "Select historical period",
        [
            "Last 12 Months",
            "Last 5 Years",
            "Last 10 Years",
            "All Available Data"
        ]
    )

    periods = {
        "Last 12 Months": 12,
        "Last 5 Years": 60,
        "Last 10 Years": 120
    }

    if period == "All Available Data":

        chart_data = history

    else:

        chart_data = history.tail(
            periods[period]
        )

    st.line_chart(
        chart_data.set_index("date")[
            "tea_price_usd_kg"
        ],
        color="#2E7D32"
    )

    st.subheader("Recent Market Prices")

    recent = history.tail(12).copy()

    recent["date"] = recent[
        "date"
    ].dt.strftime("%B %Y")

    recent.columns = [
        "Month",
        "Tea Price (USD/kg)"
    ]

    st.dataframe(
        recent.iloc[::-1],
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Source: World Bank Commodity Price Data"
    )



elif page == "Price Forecast":

    st.title("🍃 Tea Auction Price Forecast")

    st.write(
        "Predict the next month's Colombo tea auction "
        "price using historical market information."
    )

    method = st.selectbox(
        "Select forecasting model",
        [
            "LightGBM",
            "Selected Model"
        ]
    )

    st.caption(
        "Selected forecasting method: "
        + metadata["selected_model"]
    )

    mode = st.radio(
        "Forecasting mode",
        [
            "Automatic Forecast",
            "Manual Input"
        ],
        horizontal=True
    )

    st.divider()

    if mode == "Automatic Forecast":

        forecast_history = history.copy()

        last_date = history["date"].max()

        next_date = (
            last_date
            + pd.offsets.MonthBegin(1)
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Latest Observation",
            last_date.strftime("%B %Y")
        )

        col2.metric(
            "Forecast Month",
            next_date.strftime("%B %Y")
        )

        st.info(
            "The application automatically uses "
            "the latest historical prices to calculate "
            "the required input features."
        )

    else:

        st.subheader("Enter Historical Tea Prices")

        st.write(
            "Select the last known observation month "
            "and enter 12 consecutive monthly prices."
        )

        default_date = history[
            "date"
        ].max().date()

        selected_date = st.date_input(
            "Last known observation month",
            value=default_date
        )

        last_date = pd.Timestamp(
            selected_date
        ).to_period("M").to_timestamp()

        dates = pd.date_range(
            end=last_date,
            periods=12,
            freq="MS"
        )

        defaults = history.set_index(
            "date"
        )["tea_price_usd_kg"]

        prices = []

        columns = st.columns(3)

        for index, date in enumerate(dates):

            default_price = float(
                defaults.get(date, 3.50)
            )

            with columns[index % 3]:

                price = st.number_input(
                    date.strftime("%B %Y"),
                    min_value=0.01,
                    value=default_price,
                    step=0.01,
                    format="%.2f",
                    key=f"price_{date:%Y_%m}"
                )

                prices.append(price)

        forecast_history = pd.DataFrame({
            "date": dates,
            "tea_price_usd_kg": prices
        })

        next_date = (
            last_date
            + pd.offsets.MonthBegin(1)
        )

        st.caption(
            "Forecast month: "
            + next_date.strftime("%B %Y")
        )

        st.warning(
            "Prices for months not present in the dataset "
            "are initialized with example values. "
            "Replace them with actual observed prices."
        )

    st.divider()

    if st.button(
        "Generate Price Forecast",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Generating tea price forecast..."
            ):

                result = predict_price(
                    forecast_history,
                    method,
                    lightgbm_model,
                    best_model,
                    metadata
                )

            predicted_price = result[
                "prediction"
            ]

            if predicted_price <= 0:

                st.warning(
                    "The model returned a non-positive "
                    "price. This forecast is not reliable."
                )

            last_price = forecast_history[
                "tea_price_usd_kg"
            ].iloc[-1]

            predicted_change = (
                (predicted_price - last_price)
                / last_price
            ) * 100

            st.success(
                "Forecast generated successfully!"
            )

            st.subheader("Forecast Result")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Predicted Tea Price",
                f"${predicted_price:.2f}/kg"
            )

            col2.metric(
                "Expected Price Change",
                f"{predicted_change:+.2f}%"
            )

            col3.metric(
                "Forecast Month",
                result["forecast_date"].strftime(
                    "%B %Y"
                )
            )

            st.write(
                "**Forecasting method:**",
                result["model_name"]
            )

            chart_history = forecast_history.tail(
                12
            ).copy()

            chart_history["Forecast"] = np.nan

            chart_history.loc[
                chart_history.index[-1],
                "Forecast"
            ] = last_price

            future = pd.DataFrame({
                "date": [
                    result["forecast_date"]
                ],
                "tea_price_usd_kg": [np.nan],
                "Forecast": [predicted_price]
            })

            forecast_chart = pd.concat(
                [chart_history, future],
                ignore_index=True
            )

            forecast_chart = forecast_chart.rename(
                columns={
                    "tea_price_usd_kg": "Historical Price"
                }
            )

            st.subheader(
                "Historical Prices and Forecast"
            )

            st.line_chart(
                forecast_chart.set_index("date")[
                    ["Historical Price", "Forecast"]
                ]
            )

            st.caption(
                "This is a one-month-ahead model estimate, "
                "not a guaranteed future market price."
            )

            download_data = pd.DataFrame({
                "forecast_month": [
                    result["forecast_date"].strftime(
                        "%Y-%m"
                    )
                ],
                "model": [result["model_name"]],
                "predicted_price_usd_kg": [
                    predicted_price
                ]
            })

            st.download_button(
                "Download Forecast",
                data=download_data.to_csv(
                    index=False
                ),
                file_name="tea_price_forecast.csv",
                mime="text/csv"
            )

        except Exception as error:

            st.error(
                f"Forecast failed: {error}"
            )




elif page == "Model Performance":

    st.title("Model Performance Analysis")

    st.write(
        "Evaluation of the baseline models "
        "and the advanced LightGBM model."
    )

    comparison = pd.read_csv(
        RESULTS_DIR / "model_comparison.csv"
    )

    cv_results = pd.read_csv(
        RESULTS_DIR / "cross_validation_results.csv"
    )

    predictions = pd.read_csv(
        RESULTS_DIR / "test_predictions.csv",
        parse_dates=["date"]
    )

    importance = pd.read_csv(
        RESULTS_DIR / "feature_importance.csv"
    )

    st.subheader("Selected Forecasting Method")

    st.info(
        metadata["selected_model"]
        + " — selected using cross-validation MAE."
    )

    st.subheader("Held-out Test Results")

    st.dataframe(
        comparison.round(4),
        hide_index=True,
        use_container_width=True
    )

    metric = st.selectbox(
        "Select evaluation metric",
        ["MAE", "RMSE", "R2"]
    )

    st.bar_chart(
        comparison.set_index("Model")[metric],
        color="#2E7D32"
    )

    if metric == "MAE":

        st.caption(
            "Mean Absolute Error: lower is better."
        )

    elif metric == "RMSE":

        st.caption(
            "Root Mean Squared Error: lower is better."
        )

    else:

        st.caption(
            "R-squared: higher is better."
        )

    st.divider()

    st.subheader(
        "Time-Series Cross-Validation Results"
    )

    st.dataframe(
        cv_results.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    st.subheader("Actual vs Predicted Prices")

    period = st.selectbox(
        "Select evaluation period",
        [
            "Last 12 Months",
            "Last 24 Months",
            "Full Test Period"
        ]
    )

    if period == "Last 12 Months":

        plot_data = predictions.tail(12)

    elif period == "Last 24 Months":

        plot_data = predictions.tail(24)

    else:

        plot_data = predictions

    plot_data = plot_data.rename(
        columns={
            "actual_price": "Actual Price",
            "naive_prediction": "Naive Forecast",
            "linear_prediction": "Linear Regression",
            "lightgbm_prediction": "Initial LightGBM",
            "tuned_lightgbm_prediction": "Tuned LightGBM"
        }
    )

    selected_lines = st.multiselect(
        "Select models to display",
        [
            "Naive Forecast",
            "Linear Regression",
            "Initial LightGBM",
            "Tuned LightGBM"
        ],
        default=["Tuned LightGBM"]
    )

    st.line_chart(
        plot_data.set_index("date")[
            ["Actual Price"] + selected_lines
        ]
    )

    st.divider()

    st.subheader("LightGBM Feature Importance")

    st.bar_chart(
        importance,
        x="Feature",
        y="Importance_Percentage",
        horizontal=True,
        color="#2E7D32"
    )

    st.caption(
        "Gain-based feature importance indicates "
        "the relative contribution of features "
        "to reducing training error."
    )

    st.divider()

    st.subheader("Optimized Hyperparameters")

    st.json(
        metadata["best_lightgbm_parameters"]
    )

    st.caption(
        "Evaluation uses chronological splitting "
        "and five-fold time-series cross-validation."
    )




elif page == "About Project":

    st.title("About LankaTea Forecast AI")

    st.markdown(
        """
        ### Project Overview

        LankaTea Forecast AI is a machine learning
        application designed to forecast monthly
        Colombo tea auction prices using historical
        price information.

        ### Problem Statement

        Tea auction prices fluctuate due to market
        conditions, seasonal patterns and economic
        factors. These fluctuations create challenges
        for producers, exporters and traders when
        planning their business activities.

        ### Project Objective

        Develop and evaluate an advanced machine
        learning model for one-month-ahead tea
        auction price forecasting.

        ### Dataset

        - Source: World Bank Commodity Price Data
        - Commodity: Tea, Colombo
        - Frequency: Monthly
        - Price unit: USD per kilogram

        ### Machine Learning Models

        - Naive Forecast
        - Linear Regression
        - LightGBM Regression

        ### Methodology

        1. Dataset extraction and preprocessing
        2. Exploratory data analysis
        3. Time-series feature engineering
        4. Chronological train-test splitting
        5. Model training
        6. Hyperparameter tuning
        7. Model evaluation
        8. Application deployment

        ### Limitations

        - The model uses historical tea prices
          and seasonal information.
        - External factors such as weather,
          exchange rates and international demand
          are not directly included.
        - Historical patterns may not accurately
          represent future market conditions.
        - Forecasts are limited to one month ahead.

        ### Academic Information

        **Module:** CM4371

        **Module Name:** Machine Learning &
        Pattern Recognition

        **Assignment:** Individual Continuous Assessment
        """
    )

    st.write(
        "**Historical records:**",
        len(history)
    )

    st.write(
        "**Data coverage:**",
        history["date"].min().strftime("%B %Y"),
        "to",
        history["date"].max().strftime("%B %Y")
    )

    st.markdown(
        "[Original World Bank Dataset]"
        "(https://www.worldbank.org/en/research/"
        "commodity-markets)"
    )

    st.divider()

    st.caption(
        "Developed for academic and research purposes."
    )
