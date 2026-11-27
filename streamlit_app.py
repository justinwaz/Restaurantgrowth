import json
from pathlib import Path

import pandas as pd
import streamlit as st

# Import the forecast function from our separate Python file
from forecast import predict_growth
from public_data import refresh_company

# Set the browser title and use the available page width
st.set_page_config(
    page_title="Restaurant Revenue Forecast",
    page_icon="🍽️",
    layout="wide"
)

# Find the folder containing this app and its data files
BASE_DIR = Path(__file__).resolve().parent


# Cache loaded files so they do not need to be reread on every interaction
@st.cache_data
def load_files():

    # JSON files contain saved model settings and evaluation statistics
    with open(BASE_DIR / "model_parameters.json") as file:
        parameters = json.load(file)

    with open(BASE_DIR / "evaluation_summary.json") as file:
        evaluation = json.load(file)

    # CSV files contain company selections, public data, and results
    companies = pd.read_csv(BASE_DIR / "app_companies.csv")

    # Convert fiscal_period_end into dates for sorting and charting
    history = pd.read_csv(
        BASE_DIR / "public_company_history.csv",
        parse_dates=["fiscal_period_end"]
    )

    forecasts = pd.read_csv(
        BASE_DIR / "company_forecasts.csv",
        parse_dates=["fiscal_period_end"]
    )

    performance = pd.read_csv(BASE_DIR / "model_performance.csv")
    yearly = pd.read_csv(BASE_DIR / "yearly_performance.csv")

    return (
        parameters, evaluation, companies, history,
        forecasts, performance, yearly
    )


# Load the files and assign each returned dataset to a variable
(
    parameters, evaluation, companies, history,
    forecasts, performance, yearly
) = load_files()


# Reuse this display function for both company and scenario forecasts
def display_forecast(result, revenue):
    """Display a point forecast and its model-based range."""

    growth = result["predicted_growth"]
    lower = result["lower_growth"]
    upper = result["upper_growth"]

    # Put growth and revenue predictions beside one another
    left, right = st.columns(2)
    left.metric("Predicted revenue growth", f"{growth:.2%}")

    # Future revenue = current revenue × (1 + predicted growth)
        # Display headline revenue in billions
    right.metric(
        "Predicted revenue",
        f"${revenue * (1 + growth) / 1_000_000_000:.2f} billion"
    )
    )

    st.write(
        f"**Model-based 95% prediction interval:** "
        f"{lower:.2%} to {upper:.2%}"
    )

    # Convert the growth interval into a corresponding revenue range
    st.write(
        f"**Corresponding revenue range:** "
        f"${revenue * (1 + lower):,.0f} to "
        f"${revenue * (1 + upper):,.0f}"
    )

    st.caption(
        "Intervals come from a regression trained on winsorized outcomes. "
        "They are approximate and do not guarantee future coverage."
    )

    # A linear model can produce a growth bound below -100%
    if lower < -1:
        st.warning(
            "The statistical lower bound implies negative revenue. "
            "This is a limitation of the linear model."
        )

    # Tell users when their inputs exceed the saved winsorization limits
    if result["inputs_capped"]:
        st.info(
            "At least one input was capped at the model's training limits."
        )

        # Show the capped values actually used in the calculation
        st.write({
            name: f"{value:.2%}"
            for name, value in result["inputs_used"].items()
        })


# Main heading displayed at the top of the app
st.title("Restaurant Revenue Forecast")
st.write(
    "Explore annual revenue forecasts using historical revenue growth "
    "and stock-price changes."
)


# Create a lookup connecting ticker symbols to readable company names
company_names = companies.set_index("ticker")["company"].to_dict()

# The dropdown displays company names but returns the selected ticker
ticker = st.sidebar.selectbox(
    "Select a company",
    companies["ticker"].tolist(),
    format_func=lambda symbol: f"{company_names[symbol]} ({symbol})"
)

company_info = companies.loc[companies["ticker"] == ticker].iloc[0]

# Store successful refreshes separately for each company
# Session state preserves them when users interact with the app
if "refreshed_data" not in st.session_state:
    st.session_state["refreshed_data"] = {}

if st.sidebar.button("Refresh public data", key=f"refresh_{ticker}"):
    try:
        with st.spinner("Retrieving annual revenue and stock prices..."):
            refreshed_history, refreshed_current = refresh_company(
                ticker=ticker,
                company=company_info["company"],
                category=company_info["category"],
                verified_history=history
            )

        # Replace displayed inputs only after the full refresh succeeds
        st.session_state["refreshed_data"][ticker] = {
            "history": refreshed_history,
            "current": refreshed_current
        }

        st.sidebar.success("Public data refreshed.")

    except Exception as error:
        st.sidebar.error(f"Refresh failed: {error}")
        st.sidebar.info(
            "The previously available data remains displayed. "
            "Check its retrieval timestamp below."
        )

# Prefer this session's successful refresh; otherwise use saved files
if ticker in st.session_state["refreshed_data"]:
    refreshed = st.session_state["refreshed_data"][ticker]
    company_history = refreshed["history"]
    current = refreshed["current"]
    data_status = "Refreshed during this session"
else:
    company_history = (
        history.loc[history["ticker"] == ticker]
        .sort_values("fiscal_period_end")
    )
    current = forecasts.loc[forecasts["ticker"] == ticker].iloc[0]
    data_status = "Saved public-data snapshot"

st.sidebar.caption(f"Data source status: {data_status}")

st.sidebar.write(f"**Category:** {company_info['category']}")
st.sidebar.caption(
    "Forecasts cover the reporting company's consolidated revenue, "
    "which may include multiple restaurant brands."
)


# Organize the interface into five tabs
overview, forecast_tab, scenarios, performance_tab, method = st.tabs([
    "Company overview",
    "Forecast",
    "Scenarios",
    "Model performance",
    "Method & sources"
])


# TAB 1: Historical company information
# TAB 1: Historical company information
with overview:
    st.subheader(company_info["company"])

    left, right = st.columns(2)

    left.metric(
        "Latest annual revenue",
        f"${current['revenue'] / 1_000_000_000:.2f} billion"
    )

    right.metric(
        "Annual revenue growth",
        f"{current['revenue_growth']:.2%}"
    )

    st.write(
        f"**Fiscal year:** {int(current['fiscal_year'])}  \n"
        f"**Fiscal year ended:** "
        f"{current['fiscal_period_end'].strftime('%B %d, %Y')}"
    )

    # Convert the saved timestamp into a readable UTC date and time
    retrieved_time = pd.to_datetime(
        current["retrieved_at_utc"],
        utc=True
    ).strftime("%b %d, %Y, %H:%M UTC")

    st.caption(
        f"{data_status}. Retrieved: {retrieved_time}"
    )

    # Use fiscal-year categories instead of monthly date ticks
    st.subheader("Annual revenue ($ billions)")

    chart_data = pd.DataFrame({
        "Fiscal year": (
            company_history["fiscal_year"].astype(int).astype(str)
        ),
        "Revenue ($ billions)": (
            company_history["revenue"] / 1_000_000_000
        )
    }).set_index("Fiscal year")

    st.bar_chart(chart_data)

    # Rename columns for display without changing the underlying dataset
    history_display = company_history[
        [
            "fiscal_year",
            "revenue",
            "revenue_growth",
            "stock_price_change"
        ]
    ].rename(columns={
        "fiscal_year": "Fiscal year",
        "revenue": "Revenue",
        "revenue_growth": "Revenue growth",
        "stock_price_change": "Stock-price change"
    })

    st.dataframe(
        history_display.style.format({
            "Fiscal year": "{:.0f}",
            "Revenue": "${:,.0f}",
            "Revenue growth": "{:.2%}",
            "Stock-price change": "{:.2%}"
        }, na_rep="—"),
        hide_index=True
    )

# TAB 2: Forecast based on the latest annual company inputs
with forecast_tab:
    st.subheader(
        f"Forecast for fiscal {int(current['target_year'])}"
    )

    st.write(
        f"Inputs: **{current['revenue_growth']:.2%} revenue growth** "
        f"and **{current['stock_price_change']:.2%} stock-price change**."
    )

    # Calculate the forecast using saved model parameters
    # predict_growth also applies the saved predictor limits
    result = predict_growth(
        current["revenue_growth"],
        current["stock_price_change"],
        parameters
    )

    display_forecast(result, float(current["revenue"]))

    # Compare with the simple assumption that current growth repeats
    st.write(
        f"**Repeat-current-growth benchmark:** "
        f"{current['revenue_growth']:.2%} growth, or "
        f"${current['benchmark_revenue']:,.0f} revenue."
    )

    st.caption(
        "This forecasts the fiscal year following the latest annual "
        "record. That target year may already be underway. Inputs use "
        "annual reporting periods, not today's stock price."
    )


# TAB 3: Forecasts under user-selected assumptions
with scenarios:
    st.subheader("Explore different assumptions")

    st.caption(
        "Defaults use the same annual record as the company forecast. "
        "Changes are hypothetical, not causal estimates."
    )

    # The default values come from the selected company's latest record
    # Company-specific keys keep each company's widget inputs separate
    scenario_revenue = st.number_input(
        "Starting annual revenue ($)",
        min_value=1.0,
        value=float(current["revenue"]),
        step=1_000_000.0,
        key=f"revenue_{ticker}"
    )

    # Multiply stored decimals by 100 for user-facing percentages
    scenario_growth = st.number_input(
        "Current annual revenue growth (%)",
        min_value=-100.0,
        value=float(current["revenue_growth"] * 100),
        step=1.0,
        key=f"growth_{ticker}"
    )

    scenario_stock = st.number_input(
        "Annual stock-price change (%)",
        min_value=-100.0,
        value=float(current["stock_price_change"] * 100),
        step=1.0,
        key=f"stock_{ticker}"
    )

    # Convert percentages back to decimals before calling the model
    scenario_result = predict_growth(
        scenario_growth / 100,
        scenario_stock / 100,
        parameters
    )

    display_forecast(scenario_result, scenario_revenue)


# TAB 4: Results from the earlier historical evaluation
with performance_tab:
    st.subheader("Historical model comparison")

    # These results belong to the earlier models, not the final refit
    st.write(
        "Models were trained using outcomes through 2021 and compared "
        "using outcomes from 2022–2025. These results informed model "
        "selection; they are not an independent test of the final refit."
    )

    # Show all candidate models and the benchmark together
    st.dataframe(performance.round(2), hide_index=True)

    left, right = st.columns(2)

    # Coverage measures how often actual growth fell inside the interval
    left.metric(
        "Observed interval coverage",
        f"{evaluation['interval_coverage']:.1%}"
    )

    # Width shows how broad those intervals were on average
    right.metric(
        "Average interval width",
        f"{evaluation['average_interval_width_pp']:.2f} percentage points"
    )

    st.caption(
        "Lower MAE means smaller average prediction errors. "
        "Wide intervals can achieve high coverage while remaining "
        "imprecise for individual companies."
    )

    # Show whether performance varied across evaluation years
    st.subheader("Performance by target year")

        # Use readable labels in the displayed performance table
    yearly_display = yearly.rename(columns={
        "target_year": "Target fiscal year",
        "observations": "Observations",
        "model_mae_pp": "Model MAE (percentage points)",
        "benchmark_mae_pp": "Benchmark MAE (percentage points)",
        "interval_coverage": "Interval coverage"
    })

    st.dataframe(
        yearly_display.style.format({
            "Target fiscal year": "{:.0f}",
            "Observations": "{:.0f}",
            "Model MAE (percentage points)": "{:.2f}",
            "Benchmark MAE (percentage points)": "{:.2f}",
            "Interval coverage": "{:.1%}"
        }),
        hide_index=True
    )


# TAB 5: Explain the method, data sources, and limitations
with method:
    st.subheader("How the model works")

    st.write(
        "The model is an ordinary least-squares regression using current "
        "revenue growth and annual stock-price change to predict "
        "next-year revenue growth."
    )

    st.write(
        "Predictors and the training outcome were winsorized at the "
        "1st and 99th percentiles. Evaluation used unchanged actual "
        "outcomes. The selected approach was then refitted using all "
        "complete historical observations."
    )

    # Read sample counts from the model file instead of hardcoding them
    st.write(
        f"**Final training sample:** "
        f"{parameters['training_observations']:,} observations across "
        f"{parameters['training_companies']} companies."
    )

    st.write(
        "**Sources:** WRDS/Compustat for historical model training; "
        "Yahoo Finance through yfinance for public app inputs; company "
        "filings and earnings releases for fiscal closing dates."
    )

    st.write(
        "**Limitations:** Limited predictors, changing business conditions, "
        "acquisitions, and differences in franchise structures can affect "
        "accuracy. Restaurant categories are descriptive; all companies "
        "use the same pooled model."
    )

    st.write(
        "**Timing:** Evaluation uses fiscal-year groups and current data "
        "snapshots, not a reconstruction of exact historical publication "
        "dates."
    )

    st.caption(
        "Developed by Justin Wang and Chris Xuan. "
    )
