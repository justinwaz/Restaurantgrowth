import json
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.graph_objects as go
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


# Organize the app into six tabs
overview, forecast_tab, comparison, scenarios, performance_tab, method = st.tabs([
    "Company overview",
    "Forecast",
    "Company comparison",
    "Scenarios",
    "Model performance",
    "Method & sources"
])


# TAB 1: Company background and historical revenue
with overview:

    # Short descriptions provide context for the financial results
    company_profiles = {
        "MCD": {
            "background": (
                "McDonald's is a global restaurant business known for "
                "burgers, fries, and breakfast offerings. Its business "
                "combines franchised restaurants with company-operated locations."
            ),
            "context": (
                "Reported revenue includes franchise-related income and "
                "company-operated restaurant sales. It is not the total "
                "sales of all McDonald's restaurants."
            ),
            "source": (
                "https://www.sec.gov/Archives/edgar/data/63908/"
                "000006390826000035/mcd-20251231.htm"
            )
        },
        "WING": {
            "background": (
                "Wingstop specializes in chicken wings, tenders, sandwiches, "
                "and sides. Its restaurant network operates predominantly "
                "through franchisees."
            ),
            "context": (
                "Reported revenue includes franchise-related income, "
                "advertising fees, and company-operated restaurant sales."
            ),
            "source": "https://ir.wingstop.com/"
        },
        "CMG": {
            "background": (
                "Chipotle is a fast-casual restaurant company focused on "
                "burritos, bowls, tacos, and salads prepared to order."
            ),
            "context": (
                "The forecast covers Chipotle's consolidated company "
                "revenue, rather than sales at an individual restaurant."
            ),
            "source": (
                "https://www.sec.gov/Archives/edgar/data/1058090/"
                "000105809026000009/cmg-20251231.htm"
            )
        },
        "SHAK": {
            "background": (
                "Shake Shack serves burgers, chicken, fries, and shakes. "
                "Its business includes company-operated restaurants "
                "and licensed locations."
            ),
            "context": (
                "Reported revenue combines sales at company-operated "
                "Shacks with licensing revenue."
            ),
            "source": "https://investor.shakeshack.com/overview/"
        },
        "SBUX": {
            "background": (
                "Starbucks is a global coffee company and retailer, "
                "offering coffee, other beverages, and food through "
                "company-operated and licensed coffeehouses."
            ),
            "context": (
                "The forecast covers Starbucks' consolidated revenue. "
                "Changes in the mix of operated and licensed stores "
                "can affect reported revenue growth."
            ),
            "source": "https://investor.starbucks.com/"
        },
        "TXRH": {
            "background": (
                "Texas Roadhouse is a restaurant group whose concepts "
                "include Texas Roadhouse, Bubba's 33, and Jaggers. "
                "Its namesake brand focuses on steakhouse dining."
            ),
            "context": (
                "Revenue includes the consolidated restaurant group, "
                "not just the Texas Roadhouse brand."
            ),
            "source": "https://www.texasroadhouse.com/our-brands"
        },
        "EAT": {
            "background": (
                "Brinker International is the restaurant company behind "
                "Chili's Grill & Bar and Maggiano's Little Italy."
            ),
            "context": (
                "The forecast covers Brinker's consolidated revenue "
                "across its brands, rather than Chili's alone."
            ),
            "source": "https://investors.brinker.com/overview/default.aspx"
        },
        "CAKE": {
            "background": (
                "The Cheesecake Factory Incorporated is a restaurant "
                "group that includes its namesake restaurants, North Italia, "
                "and other concepts including Flower Child."
            ),
            "context": (
                "Revenue covers the consolidated company and its "
                "restaurant concepts, not just The Cheesecake Factory brand."
            ),
            "source": (
                "https://www.sec.gov/Archives/edgar/data/887596/"
                "000110465926018643/cake-20251230x10k.htm"
            )
        }
    }

    profile = company_profiles[ticker]

    st.subheader(company_info["company"])
    st.caption(f"{ticker}  •  {company_info['category']}")

    # Present the business background separately from the metrics
    with st.container(border=True):
        st.markdown("**Company background**")
        st.write(profile["background"])
        st.caption(profile["context"])
        st.markdown(f"[Company source]({profile['source']})")

    # Display the main financial metrics together
    revenue_col, growth_col, year_col = st.columns(3)

    revenue_col.metric(
        "Annual revenue",
        f"${current['revenue'] / 1_000_000_000:.2f} billion"
    )

    growth_col.metric(
        "Annual revenue growth",
        f"{current['revenue_growth']:.2%}"
    )

    year_col.metric(
        "Fiscal year",
        str(int(current["fiscal_year"]))
    )

    retrieved_time = pd.to_datetime(
        current["retrieved_at_utc"], utc=True
    ).strftime("%b %d, %Y, %H:%M UTC")

    fiscal_end = pd.Timestamp(
        current["fiscal_period_end"]
    ).strftime("%b %d, %Y")

    st.caption(
        f"Fiscal year ended {fiscal_end}. "
        f"{data_status}. Retrieved: {retrieved_time}."
    )

    st.divider()
    st.subheader("Annual revenue trend")
    st.caption("Reported company revenue in US dollars.")

    # Create a copy used only for chart formatting
    chart_data = company_history.sort_values("fiscal_year").copy()

    chart_data["year_label"] = (
        chart_data["fiscal_year"].astype(int).astype(str)
    )

    chart_data["revenue_billions"] = (
        chart_data["revenue"] / 1_000_000_000
    )

    # Add fiscal closing dates to the hover information
    chart_data["date_label"] = pd.to_datetime(
        chart_data["fiscal_period_end"]
    ).dt.strftime("%b %d, %Y")

    # Emphasize the latest observation with a larger marker
    marker_sizes = [9] * len(chart_data)
    marker_sizes[-1] = 13

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=chart_data["year_label"],
        y=chart_data["revenue_billions"],
        customdata=chart_data[["date_label"]],
        mode="lines+markers+text",

        # Keep straight segments between the annual observations
        line=dict(color="#38BDF8", width=3, shape="linear"),

        marker=dict(
            size=marker_sizes,
            color="#38BDF8",
            line=dict(color="#FFFFFF", width=1)
        ),

        text=[
            f"${value:.2f}B"
            for value in chart_data["revenue_billions"]
        ],
        textposition="top center",
        textfont=dict(size=13),
        cliponaxis=False,

        hovertemplate=(
            "<b>Fiscal %{x}</b><br>"
            "Revenue: $%{y:,.3f} billion<br>"
            "Year ended: %{customdata[0]}"
            "<extra></extra>"
        )
    ))

    # Use a zero baseline and leave space above the revenue labels
    upper_limit = max(
        float(chart_data["revenue_billions"].max()) * 1.20,
        0.1
    )

    fig.update_layout(
        height=350,
        margin=dict(l=20, r=35, t=25, b=20),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        xaxis=dict(
            title="Fiscal year",
            type="category",
            categoryorder="array",
            categoryarray=chart_data["year_label"].tolist(),
            tickangle=0,
            showgrid=False,
            fixedrange=True
        ),

        yaxis=dict(
            title="Revenue ($ billions)",
            range=[0, upper_limit],
            tickprefix="$",
            ticksuffix="B",
            gridcolor="rgba(128,128,128,0.18)",
            zeroline=False,
            fixedrange=True
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.caption(
        "Each point represents one annual observation; "
        "the connecting lines do not represent monthly data."
    )

    # Keep the detailed table available without crowding the overview
    with st.expander("View annual financial data"):

        history_display = company_history[
            [
                "fiscal_year", "revenue",
                "revenue_growth", "stock_price_change"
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

# Compare multiple companies using the same forecasting model
with comparison:
    st.subheader("Compare restaurant companies")

    selected_tickers = st.multiselect(
        "Choose two or more companies",
        options=companies["ticker"].tolist(),
        default=["MCD", "CMG", "TXRH"],
        format_func=lambda symbol: (
            f"{company_names[symbol]} ({symbol})"
        )
    )

    st.caption(
        "Uses saved public data or each company's most recent successful "
        "refresh in this session. Revenue covers the consolidated company."
    )

    if len(selected_tickers) < 2:
        st.info("Select at least two companies to compare.")

    else:
        comparison_rows = []

        for symbol in selected_tickers:

            # Use refreshed inputs when available
            refreshed = st.session_state["refreshed_data"].get(symbol)

            if refreshed is not None:
                inputs = refreshed["current"]
                source_status = "Refreshed this session"
            else:
                inputs = forecasts.loc[
                    forecasts["ticker"] == symbol
                ].iloc[0]
                source_status = "Saved snapshot"

            # Calculate each forecast using the final model
            prediction = predict_growth(
                inputs["revenue_growth"],
                inputs["stock_price_change"],
                parameters
            )

            category = companies.loc[
                companies["ticker"] == symbol, "category"
            ].iloc[0]

            comparison_rows.append({
                "Company": company_names[symbol],
                "Category": category,
                "Input fiscal year": int(inputs["fiscal_year"]),
                "Target fiscal year": int(inputs["target_year"]),
                "Fiscal year ended": pd.Timestamp(
                    inputs["fiscal_period_end"]
                ).strftime("%b %d, %Y"),
                "Annual revenue ($ billions)": (
                    float(inputs["revenue"]) / 1_000_000_000
                ),
                "Current revenue growth": inputs["revenue_growth"],
                "Stock-price change": inputs["stock_price_change"],
                "Predicted growth": prediction["predicted_growth"],
                "Predicted revenue ($ billions)": (
                    inputs["revenue"]
                    * (1 + prediction["predicted_growth"])
                    / 1_000_000_000
                ),
                "Lower growth bound": prediction["lower_growth"],
                "Upper growth bound": prediction["upper_growth"],
                "Inputs capped": prediction["inputs_capped"],
                "Data status": source_status,
                "Retrieved (UTC)": pd.to_datetime(
                    inputs["retrieved_at_utc"], utc=True
                ).strftime("%b %d, %Y, %H:%M")
            })

        comparison_df = pd.DataFrame(comparison_rows)

        # Warn when companies' forecasts refer to different fiscal years
        if comparison_df["Target fiscal year"].nunique() > 1:
            st.warning(
                "These forecasts target different fiscal years. "
                "Check the target-year column before comparing them."
            )

        st.caption(
            "Even matching fiscal-year labels may cover different dates. "
            "These are descriptive comparisons, not investment rankings."
        )

        # Show the principal inputs and forecasts side by side
        main_columns = [
            "Company", "Category",
            "Input fiscal year", "Target fiscal year",
            "Annual revenue ($ billions)",
            "Current revenue growth", "Stock-price change",
            "Predicted growth", "Predicted revenue ($ billions)"
        ]

        st.dataframe(
            comparison_df[main_columns].style.format({
                "Annual revenue ($ billions)": "${:,.2f}",
                "Current revenue growth": "{:.2%}",
                "Stock-price change": "{:.2%}",
                "Predicted growth": "{:.2%}",
                "Predicted revenue ($ billions)": "${:,.2f}"
            }),
            hide_index=True
        )

        # Separate charts by target year to avoid mixing forecast horizons
        for target_year, group in comparison_df.groupby("Target fiscal year"):

            st.subheader(f"Growth comparison — target fiscal {target_year}")

            growth_chart = (
                group.set_index("Company")[
                    ["Current revenue growth", "Predicted growth"]
                ] * 100
            ).rename(columns={
                "Current revenue growth": "Current growth (%)",
                "Predicted growth": "Predicted growth (%)"
            })

            st.bar_chart(growth_chart)

        # Keep uncertainty and source details available without crowding the page
        with st.expander("Prediction intervals and data details"):
            st.dataframe(
                comparison_df[
                    [
                        "Company", "Target fiscal year",
                        "Lower growth bound", "Upper growth bound",
                        "Fiscal year ended", "Inputs capped",
                        "Data status", "Retrieved (UTC)"
                    ]
                ].style.format({
                    "Lower growth bound": "{:.2%}",
                    "Upper growth bound": "{:.2%}"
                }),
                hide_index=True
            )

            st.caption(
                "Bounds are model-based 95% prediction intervals from "
                "a regression trained on winsorized outcomes. "
                "Future coverage is not guaranteed."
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
