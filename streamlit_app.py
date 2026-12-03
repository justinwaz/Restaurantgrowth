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
overview, forecast_tab, historical_tab, comparison, scenarios, performance_tab, method = st.tabs([
     "🍽️ Company overview",
    "📈 Forecast",
    "🔎 Historical forecast check",
    "⚖️ Company comparison",
    "🎛️ Scenarios",
    "📊 Model performance",
    "📚 Method & sources"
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

# TAB 2: Explain the forecast and its uncertainty
with forecast_tab:

    # Generate the selected company's forecast
    result = predict_growth(
        current["revenue_growth"],
        current["stock_price_change"],
        parameters
    )

    company_name = company_info["company"]
    input_year = int(current["fiscal_year"])
    target_year = int(current["target_year"])

    revenue = float(current["revenue"])
    growth = result["predicted_growth"]
    predicted_revenue = revenue * (1 + growth)
    revenue_change = predicted_revenue - revenue

    lower = result["lower_growth"]
    upper = result["upper_growth"]

    benchmark_growth = float(current["revenue_growth"])
    benchmark_revenue = revenue * (1 + benchmark_growth)
    difference_pp = (growth - benchmark_growth) * 100

    st.subheader(f"{company_name}: fiscal {target_year} forecast")

    st.caption(
        f"Based on fiscal {input_year} annual data. "
        "The forecast covers the consolidated company."
    )

    # Lead with a plain-language interpretation
    direction = "increase" if growth >= 0 else "decrease"

    st.info(
        f"The model estimates that {company_name}'s annual revenue "
        f"will {direction} by {abs(growth):.2%}, "
        f"from ${revenue / 1_000_000_000:.2f} billion "
        f"to ${predicted_revenue / 1_000_000_000:.2f} billion "
        f"in fiscal {target_year}. "
        "This is an estimate, not a guaranteed result."
    )

    # Put a short explanation directly below each headline number
    growth_col, revenue_col = st.columns(2)

    with growth_col:
        st.metric("Predicted revenue growth", f"{growth:.2%}")
        st.caption(
            f"The estimated percentage change in annual revenue "
            f"from fiscal {input_year} to fiscal {target_year}."
        )

    with revenue_col:
        st.metric(
            "Predicted annual revenue",
            f"${predicted_revenue / 1_000_000_000:.2f} billion"
        )
        st.caption(
            f"An estimated ${abs(revenue_change) / 1_000_000:.1f} million "
            f"{'increase' if revenue_change >= 0 else 'decrease'} "
            f"from fiscal {input_year}. "
            "Revenue measures sales, not profit."
        )

    st.divider()

    # Explain the two inputs without suggesting they prove causation
    st.markdown("#### What information drives this forecast?")

    input_growth_col, input_stock_col = st.columns(2)

    with input_growth_col:
        st.metric(
            "Recent revenue growth",
            f"{current['revenue_growth']:.2%}"
        )
        st.write(
            f"How much the company's revenue changed in fiscal "
            f"{input_year} compared with the previous fiscal year. "
            "The model uses this as a measure of recent growth."
        )

    with input_stock_col:
        st.metric(
            "Annual stock-price change",
            f"{current['stock_price_change']:.2%}"
        )
        st.write(
            "The change in the split-adjusted share price between "
            "the previous and latest fiscal year-ends, excluding dividends. "
            "It may reflect investors' expectations about the business."
        )

    st.caption(
        "The model combines these inputs using relationships estimated "
        "from historical restaurant-company data. These relationships "
        "do not prove that either input causes future revenue growth."
    )

    # Explain any difference between entered inputs and model inputs
    if result["inputs_capped"]:
        st.info(
            "An unusually high or low input was capped at the model's "
            "training limits to reduce the influence of extreme values."
        )
        st.write({
            "Revenue growth used": (
                f"{result['inputs_used']['revenue_growth']:.2%}"
            ),
            "Stock-price change used": (
                f"{result['inputs_used']['stock_price_change']:.2%}"
            )
        })

    st.divider()

    # Explain uncertainty separately from the point forecast
    st.markdown("#### How uncertain is the forecast?")

    st.metric(
        "Model-based 95% prediction interval",
        f"{lower:.2%} to {upper:.2%}"
    )

    st.write(
        "If the model's assumptions hold, next year's growth should land "
        "inside this range about 95% of the time."
    )
    st.caption(  
        "The range is wide because restaurant revenue growth is hard "
            "to predict, and it includes both declines and strong growth. "
            "Treat the point forecast as a rough estimate, not a precise "
            "prediction."
    )
    st.write(
        f"Applied to the current revenue base, the bounds correspond to "
        f"**${revenue * (1 + lower) / 1_000_000_000:.2f} billion "
        f"to ${revenue * (1 + upper) / 1_000_000_000:.2f} billion** "
        "in annual revenue."
    )

    if lower < 0 < upper:
        st.write(
            "**Both a revenue decline and an increase fall within this "
            "range.** The positive or negative point forecast should "
            "therefore be interpreted cautiously."
        )

    st.caption(
        "The model was trained on capped growth outcomes, so this is "
        "an approximate range for actual growth. The earlier evaluation "
        f"model covered {evaluation['interval_coverage']:.1%} of observed "
        "outcomes; that does not guarantee coverage for this final model."
    )

    if lower < -1:
        st.warning(
            "The lower statistical bound implies negative revenue. "
            "This is a limitation of the linear model, not a realistic "
            "business outcome."
        )

    st.divider()

    # Explain the simple alternative alongside the regression forecast
    st.markdown("#### How does this compare with a simple forecast?")

    st.write(
        "The **repeat-current-growth benchmark** assumes that next "
        "year's revenue grows at the same rate as the latest year."
    )

    benchmark_col, difference_col = st.columns(2)

    with benchmark_col:
        st.metric("Benchmark growth", f"{benchmark_growth:.2%}")
        st.caption(
            f"Equivalent to ${benchmark_revenue / 1_000_000_000:.2f} "
            "billion in annual revenue."
        )

    with difference_col:
        st.metric(
            "Model minus benchmark",
            f"{difference_pp:+.2f} percentage points"
        )
        st.caption(
            "A positive value means the model predicts faster growth "
            "than the benchmark; a negative value means slower growth. "
            "It does not show which forecast will be correct."
        )

    st.caption(
        "The target fiscal year may already be underway. "
        "These forecasts use annual inputs, not today's stock price "
        "or the latest quarterly results."
    )
# Compare historical predictions with known actual outcomes
with historical_tab:
    st.subheader(f"Historical forecast check: {company_info['company']}")

    st.write(
        "Choose a target fiscal year to compare the model's prediction "
        "with what actually happened."
    )

    # Load the earlier model, not the final full-sample model
    with open(BASE_DIR / "historical_model_parameters.json") as file:
        historical_parameters = json.load(file)

    # Build examples from the selected company's public annual data
    examples = company_history.sort_values("fiscal_year").copy()

    examples["target_year"] = examples["fiscal_year"].shift(-1)
    examples["actual_revenue"] = examples["revenue"].shift(-1)
    examples["outcome_period_end"] = examples["fiscal_period_end"].shift(-1)

    examples["actual_growth"] = (
        examples["actual_revenue"] / examples["revenue"] - 1
    )

    # Require consecutive years, valid revenues, and complete inputs
    valid = (
        (examples["target_year"] == examples["fiscal_year"] + 1)
        & (examples["target_year"] > historical_parameters[
            "last_training_target_year"
        ])
        & (examples["revenue"] > 0)
        & (examples["actual_revenue"] >= 0)
    )

    examples = examples.loc[valid].dropna(subset=[
        "revenue_growth",
        "stock_price_change",
        "actual_growth"
    ])

    if examples.empty:
        st.info(
            "There are not enough consecutive public annual records "
            "to create a historical example for this company."
        )

    else:
        target_year = st.selectbox(
            "Year whose growth you want to predict",
            sorted(examples["target_year"].astype(int).unique()),
            key=f"historical_year_{ticker}"
        )

        example = examples.loc[
            examples["target_year"] == target_year
        ].iloc[0]

        # Forecast using only the example's input-year variables
        historical_result = predict_growth(
            example["revenue_growth"],
            example["stock_price_change"],
            historical_parameters
        )

        predicted = historical_result["predicted_growth"]
        actual = float(example["actual_growth"])
        benchmark = float(example["revenue_growth"])

        st.caption(
            f"Inputs: fiscal {int(example['fiscal_year'])}, "
            f"ended {pd.Timestamp(example['fiscal_period_end']):%b %d, %Y}. "
            f"Outcome: fiscal {target_year}, "
            f"ended {pd.Timestamp(example['outcome_period_end']):%b %d, %Y}."
        )

        # Show the forecast beside the actual result
        predicted_col, actual_col, error_col = st.columns(3)

        predicted_col.metric("Predicted growth", f"{predicted:.2%}")
        actual_col.metric("Actual growth", f"{actual:.2%}")
        error_col.metric(
            "Absolute prediction error",
            f"{abs(predicted - actual) * 100:.2f} percentage points"
        )

        st.write(
            f"The model predicted **{predicted:.2%}** growth, "
            f"while actual revenue grew **{actual:.2%}**."
        )

        # Compare predicted and actual dollar revenues
        predicted_revenue = float(example["revenue"]) * (1 + predicted)

        revenue_comparison = pd.DataFrame({
            "Measure": ["Predicted revenue", "Actual revenue"],
            "Revenue": [
                predicted_revenue,
                float(example["actual_revenue"])
            ]
        })

        st.dataframe(
            revenue_comparison.style.format({
                "Revenue": "${:,.0f}"
            }),
            hide_index=True
        )

        # Display uncertainty and whether the outcome fell inside it
        lower = historical_result["lower_growth"]
        upper = historical_result["upper_growth"]
        inside = lower <= actual <= upper

        st.write(
            f"**Model-based 95% prediction interval:** "
            f"{lower:.2%} to {upper:.2%}."
        )

        st.write(
            f"The actual outcome fell "
            f"**{'inside' if inside else 'outside'}** this interval."
        )

        st.caption(
            "Intervals come from a model trained on winsorized outcomes. "
            "An outcome inside a wide interval does not necessarily "
            "mean the point prediction was close."
        )

        st.markdown("#### Compare with repeating current growth")

        benchmark_error = abs(benchmark - actual) * 100

        st.write(
            f"Benchmark prediction: **{benchmark:.2%}**. "
            f"Benchmark absolute error: **{benchmark_error:.2f} "
            "percentage points**."
        )

        with st.expander("Inputs used for this historical example"):
            st.write(
                f"Current revenue growth: "
                f"**{example['revenue_growth']:.2%}**"
            )
            st.write(
                f"Stock-price change: "
                f"**{example['stock_price_change']:.2%}**"
            )
            st.write(
                f"Inputs capped: "
                f"**{'Yes' if historical_result['inputs_capped'] else 'No'}**"
            )

        st.caption(
            "Retrospective demonstration using current public-data "
            "snapshots and a model trained on outcomes through 2021. "
            "These are not forecasts recorded at the historical dates. "
            "Some years overlap the model-selection period, so this "
            "is not an independent final test."
        )
#Tab 2.5
# Company comparison tab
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
        "Compare consolidated company revenue and growth forecasts. "
        "Each company uses its latest available annual inputs."
    )

    if len(selected_tickers) < 2:
        st.info("Select at least two companies.")

    else:
        comparison_rows = []

        for symbol in selected_tickers:

            # Use a successful refresh when available
            refreshed = st.session_state.get(
                "refreshed_data", {}
            ).get(symbol)

            if refreshed is not None:
                inputs = refreshed["current"]
                source_status = "Refreshed this session"
            else:
                inputs = forecasts.loc[
                    forecasts["ticker"] == symbol
                ].iloc[0]
                source_status = "Saved snapshot"

            # Calculate the forecast using the same final model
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
                "Target fiscal year": int(inputs["target_year"]),
                "Annual revenue ($ billions)": (
                    float(inputs["revenue"]) / 1_000_000_000
                ),
                "Current growth": float(inputs["revenue_growth"]),
                "Predicted growth": prediction["predicted_growth"],
                "Predicted revenue ($ billions)": (
                    float(inputs["revenue"])
                    * (1 + prediction["predicted_growth"])
                    / 1_000_000_000
                ),
                "Lower growth bound": prediction["lower_growth"],
                "Upper growth bound": prediction["upper_growth"],
                "Input fiscal year ended": pd.Timestamp(
                    inputs["fiscal_period_end"]
                ).strftime("%b %d, %Y"),
                "Inputs capped": prediction["inputs_capped"],
                "Data status": source_status
            })

        comparison_df = pd.DataFrame(comparison_rows)

        # Flag comparisons that use different forecast years
        if comparison_df["Target fiscal year"].nunique() > 1:
            st.warning(
                "These companies have different target fiscal years. "
                "Their forecasts are grouped by year below."
            )

        st.dataframe(
            comparison_df[
                [
                    "Company", "Category", "Target fiscal year",
                    "Annual revenue ($ billions)",
                    "Current growth", "Predicted growth",
                    "Predicted revenue ($ billions)"
                ]
            ].style.format({
                "Annual revenue ($ billions)": "${:,.2f}",
                "Current growth": "{:.2%}",
                "Predicted growth": "{:.2%}",
                "Predicted revenue ($ billions)": "${:,.2f}"
            }),
            hide_index=True
        )

                # Compare growth rates side by side, rather than adding them
        for target_year, group in comparison_df.groupby(
            "Target fiscal year"
        ):
            st.markdown(
                f"#### Growth comparison — fiscal {target_year}"
            )

            st.caption(
                "Compare the latest observed annual growth with "
                "the model's forecast for the following fiscal year."
            )

            fig = go.Figure()

            # Latest observed revenue growth
            fig.add_trace(go.Bar(
                name="Latest actual growth",
                y=group["Company"],
                x=group["Current growth"] * 100,
                orientation="h",
                marker_color="#94A3B8",
                text=[
                    f"{value:.2%}"
                    for value in group["Current growth"]
                ],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Latest actual growth: %{x:.2f}%"
                    "<extra></extra>"
                )
            ))

            # Model forecast for the next fiscal year
            fig.add_trace(go.Bar(
                name="Predicted growth",
                y=group["Company"],
                x=group["Predicted growth"] * 100,
                orientation="h",
                marker_color="#38BDF8",
                text=[
                    f"{value:.2%}"
                    for value in group["Predicted growth"]
                ],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Predicted growth: %{x:.2f}%"
                    "<extra></extra>"
                )
            ))

            # Leave room for labels, including negative growth values
            all_values = pd.concat([
                group["Current growth"],
                group["Predicted growth"]
            ]) * 100

            low = min(0.0, float(all_values.min()))
            high = max(0.0, float(all_values.max()))
            padding = max((high - low) * 0.20, 1.0)

            fig.update_layout(
                barmode="group",
                height=max(300, len(group) * 100 + 100),
                margin=dict(l=15, r=65, t=55, b=35),
                bargap=0.30,
                bargroupgap=0.12,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",

                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.05,
                    xanchor="left",
                    x=0
                ),

                xaxis=dict(
                    title="Annual revenue growth (%)",
                    ticksuffix="%",
                    range=[
                        low - padding if low < 0 else 0,
                        high + padding
                    ],
                    gridcolor="rgba(128,128,128,0.18)",
                    zeroline=True,
                    zerolinecolor="#94A3B8",
                    fixedrange=True
                ),

                yaxis=dict(
                    title=None,
                    autorange="reversed",
                    showgrid=False,
                    fixedrange=True
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"displayModeBar": False},
                key=f"comparison_growth_{target_year}"
            )

            st.caption(
                "Bars show point estimates, not uncertainty ranges. "
                "Prediction intervals are available below."
            )
                    # Show uncertainty ranges and the data used for each company
        with st.expander("Prediction intervals and data details"):
            st.dataframe(
                comparison_df[
                    [
                        "Company",
                        "Target fiscal year",
                        "Lower growth bound",
                        "Upper growth bound",
                        "Input fiscal year ended",
                        "Inputs capped",
                        "Data status"
                    ]
                ].style.format({
                    "Lower growth bound": "{:.2%}",
                    "Upper growth bound": "{:.2%}"
                }),
                hide_index=True
            )

            st.caption(
                "Lower and upper bounds form the model-based 95% "
                "prediction interval for next-year revenue growth. "
                "Wider intervals indicate greater uncertainty. "
                "The model was trained on winsorized outcomes, "
                "so future coverage is not guaranteed."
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
# Explain historical accuracy and uncertainty
with performance_tab:
    st.subheader("How well does the model predict revenue growth?")

    st.write(
        "We compared several forecasting approaches using the same "
        "historical company-year observations. This helps us assess "
        "whether the regression adds value beyond a simple forecast."
    )

    # Read the selected model's result from the saved comparison table
    mae_column = "MAE (percentage points)"

    selected_result = performance.loc[
        (performance["Data"] == "Winsorized")
        & (performance["Model"] == "Growth + stock-price change")
    ].iloc[0]

    selected_mae = float(selected_result[mae_column])
    evaluation_count = int(selected_result["Observations"])

    st.info(
        f"The selected growth + stock-price model missed actual growth "
        f"by an average of {selected_mae:.2f} percentage points across "
        f"{evaluation_count} historical company-year observations."
    )

    # Explain the evaluation process before showing the results
    with st.expander("How did we evaluate the models?", expanded=True):
        st.write(
            "**Training:** Models learned relationships using historical "
            "revenue-growth outcomes from 2004–2021."
        )

        st.write(
            "**Evaluation:** We used those fitted models to predict "
            "growth outcomes from 2022–2025, then compared predictions "
            "with actual growth."
        )

        st.write(
            "**Final app model:** After choosing an approach, we "
            "retrained it using all complete historical observations."
        )

        st.caption(
            "The results below helped select the model. They are not "
            "an independent test of the final model used in the Forecast tab. "
            "Evaluation uses fiscal-year groups rather than exact "
            "historical financial-report publication dates."
        )

    st.markdown("#### Understanding prediction error")

    st.write(
        "**MAE means mean absolute error:** the average distance between "
        "predicted and actual growth, ignoring whether the model "
        "predicted too high or too low. Lower is better."
    )

    st.write(
        "**Example:** If predicted growth is 6% and actual growth is 10%, "
        "the absolute error is **4 percentage points**."
    )

    st.caption(
        f"An MAE of {selected_mae:.2f} points is not an accuracy percentage "
        "or a maximum error. Individual forecasts can miss by more or less."
    )

    st.divider()
    st.markdown("#### Which forecasting approach performed best?")

    # Present readable column names while preserving the original data
    performance_display = (
        performance.sort_values(mae_column)
        .rename(columns={
            "Data": "Data treatment",
            "Model": "Forecasting approach",
            "Observations": "Company-year observations",
            mae_column: "Average error (percentage points)"
        })
    )

    st.dataframe(
        performance_display.style.format({
            "Company-year observations": "{:.0f}",
            "Average error (percentage points)": "{:.2f}"
        }),
        hide_index=True
    )

    with st.expander("What do the approaches and data labels mean?"):
        st.write(
            "- **Growth only:** A regression using current revenue growth.\n"
            "- **Growth + stock-price change:** Adds annual share-price "
            "change as a predictor.\n"
            "- **Growth + CAPEX change:** Adds the change in capital "
            "expenditure relative to assets.\n"
            "- **Repeat current growth:** A simple benchmark that assumes "
            "next year's growth equals this year's."
        )

        st.write(
            "**Original:** Uses the uncapped values in the prepared sample."
        )

        st.write(
            "**Winsorized regressions:** Cap extreme predictor values and "
            "training outcomes at the training sample's 1st and 99th "
            "percentiles. Evaluation predictors use those same limits."
        )

        st.write(
            "**Winsorized benchmark:** Repeats capped current growth. "
            "It does not estimate regression coefficients."
        )

        st.caption(
            "Actual evaluation outcomes remain uncapped for every approach."
        )

    # Compare the selected regression with each available benchmark
    benchmarks = performance.loc[
        performance["Model"] == "Repeat current growth"
    ]

    for _, benchmark in benchmarks.iterrows():
        benchmark_mae = float(benchmark[mae_column])

        if benchmark_mae > 0:
            reduction = (
                (benchmark_mae - selected_mae) / benchmark_mae * 100
            )

            if reduction >= 0:
                st.write(
                    f"Compared with the **{benchmark['Data'].lower()} "
                    f"benchmark**, the selected model's average error "
                    f"was **{reduction:.1f}% lower** "
                    f"({selected_mae:.2f} versus {benchmark_mae:.2f} points)."
                )
            else:
                st.write(
                    f"Compared with the **{benchmark['Data'].lower()} "
                    f"benchmark**, the selected model's average error "
                    f"was **{abs(reduction):.1f}% higher**."
                )

    # Show how much the stock-price variable added beyond growth alone
    growth_only = performance.loc[
        (performance["Data"] == "Winsorized")
        & (performance["Model"] == "Growth only")
    ]

    if not growth_only.empty:
        improvement = (
            float(growth_only.iloc[0][mae_column]) - selected_mae
        )

        st.caption(
            f"Adding stock-price change reduced MAE by "
            f"{improvement:.2f} percentage points compared with the "
            "winsorized growth-only regression. This is a modest "
            "observed improvement, not proof of statistical significance."
        )

    st.divider()
    st.markdown("#### How useful are the uncertainty ranges?")

    coverage = float(evaluation["interval_coverage"])
    width = float(evaluation["average_interval_width_pp"])

    coverage_col, width_col = st.columns(2)

    with coverage_col:
        st.metric(
            "Actual outcomes inside the intervals",
            f"{coverage:.1%}"
        )

        st.write(
            "The share of actual growth outcomes that fell between "
            "the earlier model's lower and upper prediction bounds. "
            "The nominal coverage target was 95%."
        )

    with width_col:
        st.metric(
            "Average interval width",
            f"{width:.2f} percentage points"
        )

        st.write(
            "The average distance between the lower and upper bounds. "
            "For example, a range from −30% to +40% is 70 percentage "
            "points wide."
        )

    st.warning(
        "Coverage was close to 95%, but the intervals were wide. "
        "The model can improve average prediction accuracy while "
        "remaining uncertain about an individual company's outcome."
    )

    st.caption(
        "These coverage results belong to the earlier evaluation model. "
        "They do not guarantee future coverage for the final refitted model."
    )

    st.divider()
    st.markdown("#### Was performance consistent across years?")

    st.write(
        "This table separates the results by the fiscal year being "
        "predicted. It shows whether the overall average hides "
        "particularly difficult years."
    )

    # Identify the benchmark explicitly: these yearly values are uncapped
    yearly_display = yearly.rename(columns={
        "target_year": "Target fiscal year",
        "observations": "Company-year observations",
        "model_mae_pp": "Model MAE",
        "benchmark_mae_pp": "Original benchmark MAE",
        "interval_coverage": "Interval coverage"
    })

    st.dataframe(
        yearly_display.style.format({
            "Target fiscal year": "{:.0f}",
            "Company-year observations": "{:.0f}",
            "Model MAE": "{:.2f}",
            "Original benchmark MAE": "{:.2f}",
            "Interval coverage": "{:.1%}"
        }),
        hide_index=True
    )

    st.caption(
        "Both MAE columns are measured in percentage points. "
        "The yearly benchmark uses uncapped current growth."
    )

    # Generate the interpretation from the saved yearly results
    years_better = int(
        (yearly["model_mae_pp"] < yearly["benchmark_mae_pp"]).sum()
    )

    hardest = yearly.loc[yearly["model_mae_pp"].idxmax()]
    easiest = yearly.loc[yearly["model_mae_pp"].idxmin()]

    st.write(
        f"The model beat the original benchmark in "
        f"**{years_better} of {len(yearly)} evaluation years**. "
        f"Its largest average error occurred in "
        f"**{int(hardest['target_year'])} "
        f"({hardest['model_mae_pp']:.2f} points)**, "
        f"and its smallest in "
        f"**{int(easiest['target_year'])} "
        f"({easiest['model_mae_pp']:.2f} points)**."
    )

# Explain the model, data preparation, and limitations
with method:
    st.subheader("How the model works")

    st.write(
        "This app estimates a restaurant company's next-fiscal-year "
        "revenue growth using its recent revenue growth and annual "
        "stock-price change. The predicted growth rate is then applied "
        "to current annual revenue to estimate next-year revenue."
    )

    with st.expander("1. What does the model predict?", expanded=True):
        st.write(
            "**The outcome is next-year revenue growth:** the percentage "
            "change between current-year and following-year revenue."
        )

        st.latex(
            r"g_{t+1} = \frac{Revenue_{t+1}}{Revenue_t} - 1"
        )

        st.write(
            "For example, if revenue increases from $100 million to "
            "$110 million, next-year revenue growth is 10%."
        )

        st.write(
            "Forecasts cover the reporting company's consolidated "
            "revenue. For companies with multiple restaurant brands, "
            "the forecast includes the combined business rather than "
            "an individual brand."
        )

        st.caption(
            "Revenue is not profit. For franchised businesses, reported "
            "corporate revenue also differs from total sales across "
            "all franchised and company-operated restaurants."
        )

    with st.expander("2. Which inputs does it use?"):
        st.markdown("**Current revenue growth**")

        st.write(
            "The change in revenue from the previous fiscal year to "
            "the current fiscal year. This measures recent growth "
            "and tests whether that growth tends to persist."
        )

        st.latex(
            r"g_t = \frac{Revenue_t}{Revenue_{t-1}} - 1"
        )

        st.markdown("**Annual stock-price change**")

        st.write(
            "The change in the split-adjusted stock price between "
            "consecutive fiscal year-ends, excluding dividends. "
            "Stock prices may contain information about investors' "
            "expectations for future business performance."
        )

        st.latex(
            r"r_t = \frac{Price_t}{Price_{t-1}} - 1"
        )

        st.write(
            "For public app inputs, we use the last available closing "
            "price on or before the verified fiscal closing date, "
            "within a seven-day window."
        )

        st.markdown("**Why not include CAPEX change?**")

        st.write(
            "We also tested the change in capital expenditures divided "
            "by assets. The tested CAPEX specification did not improve "
            "evaluation accuracy over the selected growth + stock-price "
            "model, so it was not retained."
        )

        st.caption(
            "These predictors capture historical associations. "
            "They do not establish that stock-price changes or past "
            "revenue growth cause future growth."
        )

    with st.expander("3. How were the coefficients estimated?"):
        st.write(
            "We used ordinary least squares (OLS), which chooses "
            "coefficients to minimize the sum of squared differences "
            "between predicted and observed training outcomes."
        )

        st.latex(
            r"\widehat{g}_{t+1}"
            r" = \beta_0 + \beta_1 g_t + \beta_2 r_t"
        )

        st.write(
            "The intercept provides a baseline prediction. The other "
            "coefficients determine how the prediction changes as "
            "each input changes, holding the other input constant."
        )

        # Read the actual saved coefficients rather than rounded examples
        coefficient_lookup = dict(zip(
            parameters["feature_order"],
            parameters["coefficients"]
        ))

        coefficient_display = pd.DataFrame({
            "Model term": [
                "Intercept",
                "Current revenue growth",
                "Stock-price change"
            ],
            "Coefficient": [
                coefficient_lookup["Intercept"],
                coefficient_lookup["revenue_growth"],
                coefficient_lookup["stock_price_change"]
            ]
        })

        st.dataframe(
            coefficient_display.style.format({
                "Coefficient": "{:.4f}"
            }),
            hide_index=True
        )

        st.caption(
            "Growth inputs are stored as decimals: 0.10 represents 10%. "
            "The model applies the saved input limits before calculating "
            "predictions."
        )

        st.write(
            "The same coefficients are used for every selectable company. "
            "Restaurant categories provide context; they are not separate "
            "models or additional predictors."
        )

    with st.expander("4. How was the historical data prepared?"):
        st.write(
            "The starting WRDS/Compustat download contained "
            "**1,715 annual observations across 176 companies**, "
            "selected using restaurant industry code SIC 5812."
        )

        st.write(
            "We retained historical records from both active and inactive "
            "companies. We excluded Restaurant Brands International LP "
            "and retained Restaurant Brands International Inc. to avoid "
            "giving overlapping financial results additional weight."
        )

        st.write(
            "Records were ordered by company and fiscal year. Growth "
            "was calculated only across consecutive fiscal years with "
            "valid revenue or price denominators. Infinite values were "
            "treated as missing."
        )

        st.write(
            "The initial model comparisons used observations with all "
            "candidate variables available, ensuring that each approach "
            "was compared on the same company-year examples."
        )

        st.write(
            "The final model required only revenue growth, stock-price "
            "change, and a known following-year growth outcome. "
            "It therefore did not require CAPEX data."
        )

        st.write(
            f"**Final training sample:** "
            f"{parameters['training_observations']:,} observations "
            f"across {parameters['training_companies']} companies."
        )

        st.caption(
            "One observation represents one company-year. "
            "A company can contribute multiple years of data. "
            "SIC selection defines the initial sample but does not "
            "guarantee identical business activities across all years."
        )

    with st.expander("5. Why did we use winsorization?"):
        st.write(
            "Growth percentages can become extremely large when revenue "
            "starts from a very small amount. Such observations can "
            "strongly influence an OLS regression."
        )

        st.write(
            "Winsorization replaces values below a variable's 1st "
            "percentile with that lower limit and values above its "
            "99th percentile with that upper limit. It keeps the rows "
            "while limiting the influence of extreme values."
        )

        st.write(
            "**During model evaluation:** Limits were calculated using "
            "training data only. We capped the training predictors and "
            "training outcome, then applied the same predictor limits "
            "to evaluation inputs."
        )

        st.write(
            "**Actual evaluation outcomes were not capped.** "
            "Prediction errors were measured against what actually "
            "happened, including extreme growth."
        )

        st.write(
            "**For the final app model:** Limits were recalculated using "
            "the full final training sample. New inputs are capped at "
            "those saved predictor limits."
        )

        st.caption(
            "Winsorizing the training outcome means the model learns "
            "a capped version of growth. This can reduce sensitivity "
            "to extremes but may understate unusually large outcomes."
        )

    with st.expander("6. How did we choose and evaluate the model?"):
        st.write(
            "**Training outcome years: 2004–2021.** "
            "The initial regressions used 962 company-year observations."
        )

        st.write(
            "**Evaluation outcome years: 2022–2025.** "
            "We compared predictions with unchanged actual outcomes "
            "for 178 observations across 53 companies."
        )

        st.write(
            "We compared growth-only, growth + CAPEX change, and "
            "growth + stock-price change regressions using original "
            "and winsorized data."
        )

        st.write(
            "We also compared them with a benchmark that repeats "
            "current revenue growth, including an additional version "
            "that repeats capped current growth."
        )

        st.write(
            "**Mean absolute error (MAE)** measures the average "
            "absolute difference between predicted and actual growth. "
            "For example, predicting 6% when actual growth is 10% "
            "produces an error of 4 percentage points."
        )

        st.write(
            "The winsorized growth + stock-price model had the lowest "
            "MAE among the initial six regression candidates. "
            "The selected approach was then refitted using all complete "
            "historical observations for the app."
        )

        st.caption(
            "Because evaluation results informed model selection, "
            "they are development results rather than an independent "
            "final test of the refitted app model."
        )

    with st.expander("7. What do the prediction intervals mean?"):
        st.write(
            "The point forecast is a single estimated growth rate. "
            "The prediction interval adds a range reflecting uncertainty "
            "about an individual company's future outcome."
        )

        st.write(
            "Our OLS calculation includes estimated coefficient "
            "uncertainty and residual variation—the differences between "
            "historical outcomes and fitted predictions."
        )

        st.write(
            "If the interval extends below and above 0%, both a revenue "
            "decline and an increase fall within the predicted range. "
            "This is not a hypothesis test of whether a predictor's "
            "coefficient equals zero."
        )

        st.write(
            "The intervals are nominal 95% model-based ranges. "
            "Their interpretation depends on the regression assumptions, "
            "and the model was trained on winsorized outcomes."
        )

        st.write(
            "Repeated observations from the same companies, changing "
            "conditions, and extreme outcomes can affect coverage. "
            "Historical coverage is reported in the Model performance "
            "tab, but it does not guarantee future coverage."
        )

    with st.expander("8. Where do the app's inputs come from?"):
        st.write(
            "- **WRDS/Compustat:** Historical financial and stock-price "
            "data used to train and evaluate the models.\n"
            "- **Yahoo Finance through yfinance:** Public annual revenue "
            "and historical stock prices used by the app.\n"
            "- **Company filings and earnings releases:** Verification "
            "of actual fiscal closing dates."
        )

        st.write(
            "The app initially loads saved public-data snapshots. "
            "The refresh button retrieves available public data again "
            "and updates the current session after a successful refresh."
        )

        st.write(
            "If a newly returned annual period does not have a verified "
            "fiscal closing date in our reference data, refreshing stops "
            "until that date is checked and added."
        )

        st.caption(
            "Refreshing does not retrain the model or convert it into "
            "a forecast based on today's stock price. It continues to "
            "use annual inputs aligned with fiscal reporting periods."
        )

    with st.expander("9. What are the main limitations?"):
        st.write(
            "- **Limited inputs:** The model does not directly include "
            "restaurant openings, same-store sales, pricing changes, "
            "or consumer demand.\n"
            "- **Different business models:** Franchised chains and "
            "company-operated restaurants report revenue differently.\n"
            "- **Business changes:** Acquisitions, disposals, and "
            "refranchising can change reported revenue independently "
            "of underlying customer demand.\n"
            "- **Timing:** Evaluation uses fiscal-year groups and "
            "current snapshots, not exact historical filing dates or "
            "the data versions available at those dates.\n"
            "- **Wide uncertainty:** A useful average forecast can still "
            "be inaccurate for a particular company or year.\n"
            "- **Sample scope:** Results from publicly traded restaurant "
            "companies may not apply to small private restaurants."
        )

    st.caption(
        "Developed by Justin Wang and Chris Xuan. "
    )
