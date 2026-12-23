import os
import tempfile

import altair as alt
import pandas as pd
import streamlit as st

from backtester import PortfolioBacktester
from data_downloader import MarketDataLoader
from optimizer import PortfolioOptimizer
from profiler import InvestorProfiler

# =====================================================================
# AUTOMATIC THEME CONFIG (Ensures green primaryColor instead of red)
# =====================================================================
os.makedirs(".streamlit", exist_ok=True)
_config_path = os.path.join(".streamlit", "config.toml")
if not os.path.exists(_config_path):
    with open(_config_path, "w", encoding="utf-8") as _f:
        _f.write(
            '[theme]\n'
            'base = "dark"\n'
            'primaryColor = "#13c636"\n'
            'backgroundColor = "#0b132b"\n'
            'secondaryBackgroundColor = "#111b36"\n'
            'textColor = "#f0f4f8"\n'
        )

st.set_page_config(
    page_title="SmartPortfolio",
    page_icon="🟢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# DARK BLUE FINTECH THEME & CUSTOM CSS
# =====================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root,
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stSidebar"] {
        --primary-color: #13c636 !important;
        --st-primary-color: #13c636 !important;
        --background-color: #0b132b !important;
        --secondary-background-color: #16213e !important;
        --text-color: #f0f4f8 !important;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background-color: #0b132b !important;
        color: #f0f4f8 !important;
    }

    header[data-testid="stHeader"] {
        background: rgba(11, 19, 43, 0.92) !important;
        backdrop-filter: blur(8px);
        border-bottom: 1px solid #24345c;
    }

    section[data-testid="stSidebar"] {
        background-color: #111b36 !important;
        border-right: 1px solid #24345c;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p {
        color: #e2e8f0 !important;
    }

    h1, h2, h3, h4, p, label {
        color: #f0f4f8;
    }

    .fintech-topbar {
        background: #16213e;
        border: 1px solid #24345c;
        border-radius: 12px;
        padding: 18px 24px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
    }
    .fintech-brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .fintech-logo-pill {
        background: linear-gradient(135deg, #13c636 0%, #0ea82c 100%);
        color: #ffffff;
        font-weight: 800;
        font-size: 1.05rem;
        padding: 6px 14px;
        border-radius: 8px;
        letter-spacing: -0.3px;
    }
    .fintech-title-text {
        font-size: 1.25rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0;
    }
    .fintech-subtitle-text {
        font-size: 0.85rem;
        color: #94a3b8;
        margin: 2px 0 0 0;
    }
    .fintech-status-badge {
        background-color: rgba(19, 198, 54, 0.15);
        color: #2ce650;
        font-weight: 600;
        font-size: 0.8rem;
        padding: 6px 12px;
        border-radius: 20px;
        border: 1px solid rgba(44, 230, 80, 0.35);
    }

    div[data-testid="stTextInput"] div[data-baseweb="input"],
    div[data-testid="stTextInput"] div[data-baseweb="base-input"],
    div[data-testid="stNumberInput"] div[data-baseweb="input"],
    div[data-testid="stNumberInput"] div[data-baseweb="base-input"] {
        background-color: #1e2d52 !important;
        border: 1px solid #354c82 !important;
        border-radius: 8px !important;
        color: #ffffff !important;
    }
    div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input {
        background-color: #1e2d52 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-weight: 500 !important;
    }
    div[data-testid="stNumberInput"] button {
        background-color: #263966 !important;
        color: #ffffff !important;
        border-left: 1px solid #354c82 !important;
    }

    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div,
    div[data-testid="stMultiSelect"] > div > div {
        background-color: #1e2d52 !important;
        border-color: #354c82 !important;
        border-radius: 8px !important;
        color: #ffffff !important;
    }
    div[data-testid="stSelectbox"] div[data-baseweb="select"] span,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] div,
    div[data-testid="stMultiSelect"] input {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    span[data-baseweb="tag"],
    [data-baseweb="tag"] {
        background-color: #128a2e !important;
        border: 1px solid #2ce650 !important;
        border-radius: 6px !important;
        color: #ffffff !important;
    }
    [data-baseweb="tag"] span,
    [data-baseweb="tag"] div,
    [data-baseweb="tag"] p {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-weight: 600 !important;
    }

    div[data-testid="stExpander"] {
        background-color: #16213e !important;
        border: 1px solid #24345c !important;
        border-radius: 12px !important;
        overflow: hidden;
    }
    div[data-testid="stExpander"] details summary {
        background-color: #1c2a4d !important;
        color: #ffffff !important;
        border-bottom: 1px solid #24345c !important;
        padding: 12px 16px !important;
    }

    div.stButton > button[kind="primary"],
    div[data-testid="stDownloadButton"] > button {
        background: linear-gradient(180deg, #16cf3b 0%, #11b330 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
    }

    div[data-testid="stMetric"] {
        background-color: #16213e;
        border: 1px solid #24345c;
        border-radius: 10px;
        padding: 14px 18px;
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 800 !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #2ce650 !important;
        border-bottom-color: #13c636 !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: #13c636 !important;
    }

    .question-block {
        margin-bottom: 14px;
        padding-bottom: 10px;
        border-bottom: 1px solid rgba(53, 76, 130, 0.35);
    }
    .question-opt {
        color: #cbd5e1;
        font-size: 0.86rem;
        line-height: 1.45;
        margin: 2px 0 2px 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================================
# TOP HEADER BAR
# =====================================================================
st.markdown(
    """
    <div class="fintech-topbar">
        <div class="fintech-brand">
            <div class="fintech-logo-pill">SmartPortfolio</div>
            <div>
                <p class="fintech-title-text">8-Portfolio Markowitz & Sharpe Builder</p>
                <p class="fintech-subtitle-text">4 Min-Var & 4 Max-Sharpe • Bounds: 0-100%, 0-50%, 0-25%, 8-25% • Out-of-Sample Backtest</p>
            </div>
        </div>
        <div class="fintech-status-badge">● Live Market Engine (FRED & Yahoo)</div>
    </div>
    """,
    unsafe_allow_html=True,
)

profiler = InvestorProfiler()
loader = MarketDataLoader()

# =====================================================================
# SIDEBAR: WATCHLIST & ACCOUNT PARAMETERS
# =====================================================================
with st.sidebar:
    st.markdown("### 👤 Account & Capital")
    investor_name = st.text_input("Name", value="Investor").strip() or "Investor"
    capital = st.number_input("Available Capital ($)", min_value=100.0, value=10000.0, step=500.0)

    st.divider()
    st.markdown("### 📊 Stock Picker ")
    all_options = []
    label_to_ticker = {}
    ticker_to_company = {}
    for sector, stocks in loader.SECTOR_UNIVERSE.items():
        for ticker, company in stocks:
            label = f"{ticker} — {company} ({sector})"
            all_options.append(label)
            label_to_ticker[label] = ticker
            ticker_to_company[ticker] = company

    selected_labels = st.multiselect(
        "Select 8 to 12 stocks:",
        options=all_options,
        default=[],
    )
    selected_tickers = [label_to_ticker[lbl] for lbl in selected_labels]

# =====================================================================
# STAGE 1: RISK SCORE QUESTIONNAIRE (3 PILLARS — NO DEFAULT, NO TEXT)
# =====================================================================
SCORE_CHOICES = [1.0, 3.0, 5.0, 7.0, 9.0]

with st.expander("Investor Risk Profile & Investment Horizon (MiFID II / ESMA Assessment)", expanded=True):
    cap_answers: list[float | None] = [None] * len(profiler.CAPACITY_QUESTIONS)
    will_answers: list[float | None] = [None] * len(profiler.WILLINGNESS_QUESTIONS)
    question_meta: list[tuple[int, str, int]] = []

    pillar_sections = profiler.get_ui_sections()
    pillar_cols = st.columns(3, gap="medium")

    q_num = 1
    for col, section in zip(pillar_cols, pillar_sections):
        with col:
            st.markdown(f"#### {section['title']}")
            st.caption(section["subtitle"])
            for offset, (q_text, _, opts) in enumerate(section["questions"]):
                st.markdown('<div class="question-block">', unsafe_allow_html=True)
                st.markdown(f"**{q_num}. {q_text.strip()}**")
                for opt in opts:
                    st.markdown(f'<div class="question-opt">{opt}</div>', unsafe_allow_html=True)

                if hasattr(st, "pills"):
                    selected_score = st.pills(
                        label=f"Βαθμολογία Ερώτησης {q_num}",
                        options=SCORE_CHOICES,
                        default=None,
                        selection_mode="single",
                        format_func=lambda s: f"{int(s)}",
                        key=f"{section['id']}_{offset}",
                        label_visibility="collapsed",
                    )
                else:
                    selected_score = st.radio(
                        label=f"Βαθμολογία Ερώτησης {q_num}",
                        options=SCORE_CHOICES,
                        index=None,
                        horizontal=True,
                        format_func=lambda s: f"{int(s)}",
                        key=f"{section['id']}_{offset}",
                        label_visibility="collapsed",
                    )
                st.markdown("</div>", unsafe_allow_html=True)

                target_list = section["target_list"]
                target_idx = section["start_index"] + offset
                if target_list == "capacity_answers":
                    cap_answers[target_idx] = selected_score
                else:
                    will_answers[target_idx] = selected_score

                question_meta.append((q_num, target_list, target_idx))
                q_num += 1

# =====================================================================
# PRIMARY ACTION BUTTON
# =====================================================================
run_btn = st.button("⚡ Build All 8 Portfolios & Run Backtest", type="primary", width="stretch")

if run_btn:
    missing_questions = [
        q_idx
        for q_idx, target_list, target_idx in question_meta
        if (cap_answers[target_idx] if target_list == "capacity_answers" else will_answers[target_idx]) is None
    ]

    if missing_questions:
        missing_str = ", ".join(f"Ε{n}" for n in missing_questions)
        st.error(
            f"Δεν έχουν απαντηθεί όλες οι ερωτήσεις του ερωτηματολογίου. "
            f"Παρακαλώ επιλέξτε βαθμολογία (1, 3, 5, 7 ή 9) για: {missing_str}."
        )
        st.stop()

    if not (8 <= len(selected_tickers) <= 12):
        st.error(f"You have selected {len(selected_tickers)} stocks. Please select strictly between 8 and 12 stocks.")
        st.stop()

    clean_cap_answers = [float(x) for x in cap_answers if x is not None]
    clean_will_answers = [float(x) for x in will_answers if x is not None]

    with st.spinner("Downloading market data and optimizing all 8 portfolios..."):
        try:
            profile_result = profiler.evaluate_answers(
                investor_name=investor_name,
                capacity_answers=clean_cap_answers,
                willingness_answers=clean_will_answers,
            )

            market_data = loader.prepare_market_data(
                equity_tickers=selected_tickers,
                bond_ticker=profile_result.bond_ticker,
                bond_name=profile_result.bond_name,
                lockup_years=profile_result.lockup_years,
                frequency="daily",
            )

            optimizer = PortfolioOptimizer()
            eight_results = optimizer.run_all_eight_portfolios(
                data=market_data,
                profile=profile_result,
            )

            backtester = PortfolioBacktester(optimizer=optimizer)
            multi_backtest = backtester.run_multi_portfolio_backtest(
                data=market_data,
                profile=profile_result,
                capital=capital,
                test_ratio=0.20,
            )
        except Exception as e:
            st.error(f"Execution error: {e}")
            st.stop()

    st.session_state["eight_results"] = eight_results
    st.session_state["multi_backtest"] = multi_backtest
    st.session_state["market_data"] = market_data
    st.session_state["profile_result"] = profile_result
    st.session_state["capital"] = capital
    st.session_state["investor_name"] = investor_name
    st.session_state["ef_pair_cache"] = {}

if "eight_results" in st.session_state:
    eight_results = st.session_state["eight_results"]
    multi_backtest = st.session_state["multi_backtest"]
    market_data = st.session_state["market_data"]
    profile_result = st.session_state["profile_result"]
    capital = st.session_state["capital"]
    investor_name = st.session_state["investor_name"]
    optimizer = PortfolioOptimizer()

    st.markdown(f"### 📌 Profile: `{profile_result.profile_category}` — 8 Optimized Portfolios")
    st.dataframe(optimizer.build_comparison_table(eight_results), width="stretch", hide_index=True)

    tab_detail, tab_matrix, tab_capm, tab_bt, tab_report = st.tabs([
        "💼 Portfolio Details",
        "📊 Weight Matrix",
        "📐 Stats & CAPM",
        "⏳ Backtest (All 8)",
        "📄 Full Report (.txt)",
    ])

    with tab_detail:
        keys = list(eight_results.keys())
        selected_key = st.selectbox(
            "Select portfolio to inspect:",
            options=keys,
            format_func=lambda k: f"{eight_results[k].method_label} — Bounds {eight_results[k].bound_label}",
        )
        res = eight_results[selected_key]
        eq = res.equity_portfolio

        alloc = optimizer.allocate_capital_amounts(
            capital=capital,
            w_rf=profile_result.w_rf,
            eq_weights=eq.weights,
            bond_ticker=market_data.bond_ticker,
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Target Split (Bond / Eq.)", f"{profile_result.w_rf:.0%} / {profile_result.w_ra:.0%}")
        m2.metric("Bond Allocation ($100 step)", f"${alloc['bond_amount']:,.0f}", f"{alloc['effective_w_rf']:.1%}")
        m3.metric("Equity Allocation ($1 step)", f"${alloc['equity_amount']:,.0f}", f"{alloc['effective_w_ra']:.1%}")
        m4.metric("Cash Residual", f"${alloc['cash_residual']:,.2f}")
        m5.metric("Total Sharpe", f"{res.total_sharpe_ratio:.3f}")

        st.caption(
            f"Metrics — Eq. Return: **{eq.expected_return:+.2%}** | "
            f"Eq. Volatility (σ): **{eq.volatility:.2%}** | "
            f"Eq. Sharpe: **{eq.sharpe_ratio:.3f}** | "
            f"Rounding: Bond in multiples of **$100**, Equities in multiples of **$1**."
        )

        rows = []
        for asset, weight in res.total_weights.items():
            is_bond = asset == market_data.bond_ticker
            amt = alloc["asset_amounts"][asset]
            eff_w = (amt / capital) if capital > 0 else 0.0
            rows.append({
                "Ticker": asset,
                "Asset Class": "Treasury Bond" if is_bond else "Equity",
                "Company": profile_result.bond_name if is_bond else ticker_to_company.get(asset, asset),
                "Equity Weight": "-" if is_bond else f"{eq.weights[asset]:.2%}",
                "Target Weight": f"{weight:.2%}",
                "Effective Weight": f"{eff_w:.2%}",
                "Amount ($)": f"${amt:,.0f}",
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        ef_cache = st.session_state.setdefault("ef_pair_cache", {})
        bound_lbl = res.bound_label
        if bound_lbl not in ef_cache:
            mv_res = eight_results[f"min_var_{bound_lbl}"]
            ms_res = eight_results[f"max_sharpe_{bound_lbl}"]
            with tempfile.TemporaryDirectory() as tmpdir:
                ef_png = os.path.join(tmpdir, f"ef_{bound_lbl}.png")
                optimizer.save_efficient_frontier_pair_plot(
                    min_var_result=mv_res,
                    max_sharpe_result=ms_res,
                    data=market_data,
                    investor_name=investor_name,
                    png_filename=ef_png,
                )
                with open(ef_png, "rb") as f:
                    ef_cache[bound_lbl] = f.read()

        st.image(
            ef_cache[bound_lbl],
            caption=f"Efficient Frontier & CAL — Bounds {bound_lbl} (Min-Var vs. Max Sharpe)",
            width="stretch",
        )

    with tab_matrix:
        with tempfile.TemporaryDirectory() as tmpdir:
            w_png = os.path.join(tmpdir, "weights_8.png")
            optimizer.save_multi_portfolio_weights_plot(eight_results, market_data.tickers, investor_name, w_png)
            st.image(w_png, caption="8-Portfolio Weight Matrix (%)", width="stretch")

    with tab_capm:
        col_left, col_right = st.columns([1.1, 1.0])
        with col_left:
            capm_display = pd.DataFrame({
                "Exp. Return": market_data.mean_returns.map("{:+.2%}".format),
                "Volatility": market_data.volatilities.map("{:.2%}".format),
                "Beta": market_data.capm_metrics["Beta (Slope)"].map("{:.3f}".format),
                "Alpha": market_data.capm_metrics["Alpha (Intercept)"].map("{:+.2%}".format),
                "R²": market_data.capm_metrics["R_Squared"].map("{:.2%}".format),
            })
            st.dataframe(capm_display, width="stretch")
        with col_right:
            with tempfile.TemporaryDirectory() as tmpdir:
                corr_png = os.path.join(tmpdir, "corr.png")
                optimizer.save_correlation_heatmap(market_data, investor_name, corr_png)
                st.image(corr_png, caption="Asset Correlation Matrix", width="stretch")

    with tab_bt:
        st.markdown(
            f"**Train:** `{multi_backtest['train_start']}` → `{multi_backtest['train_end']}` ({multi_backtest['train_obs']} obs)  |  "
            f"**Test:** `{multi_backtest['test_start']}` → `{multi_backtest['test_end']}` ({multi_backtest['test_obs']} obs)"
        )
        st.dataframe(multi_backtest["summary_table"], width="stretch", hide_index=True)

        curves_df = multi_backtest["equity_curves"].copy()
        date_col = curves_df.index.name or "Date"
        df_long = (
            curves_df.reset_index()
            .rename(columns={curves_df.reset_index().columns[0]: date_col})
            .melt(id_vars=date_col, var_name="Strategy", value_name="Value")
        )

        y_min = float(df_long["Value"].min())
        y_max = float(df_long["Value"].max())
        pad = max((y_max - y_min) * 0.12, 100.0)

        color_domain = [
            "Markowitz Min-Var (0-100%)",
            "Markowitz Min-Var (0-50%)",
            "Markowitz Min-Var (0-25%)",
            "Markowitz Min-Var (8-25%)",
            "Max Sharpe (0-100%)",
            "Max Sharpe (0-50%)",
            "Max Sharpe (0-25%)",
            "Max Sharpe (8-25%)",
            f"Benchmark ({market_data.market_ticker})",
        ]
        color_range = [
            "#7f1d1d",
            "#dc2626",
            "#f87171",
            "#fca5a5",
            "#1e3a8a",
            "#2563eb",
            "#60a5fa",
            "#93c5fd",
            "#e2e8f0",
        ]

        active_pairs = [(d, r) for d, r in zip(color_domain, color_range) if d in curves_df.columns]
        active_domain = [p[0] for p in active_pairs]
        active_range = [p[1] for p in active_pairs]

        chart = (
            alt.Chart(df_long)
            .mark_line(strokeWidth=2.1)
            .encode(
                x=alt.X(f"{date_col}:T", title="Date"),
                y=alt.Y(
                    "Value:Q",
                    title="Portfolio Value ($)",
                    scale=alt.Scale(domain=[y_min - pad, y_max + pad]),
                ),
                color=alt.Color(
                    "Strategy:N",
                    scale=alt.Scale(domain=active_domain, range=active_range),
                    legend=alt.Legend(orient="bottom", columns=3, title="Χαρτοφυλάκια"),
                ),
                strokeDash=alt.condition(
                    alt.datum.Strategy == f"Benchmark ({market_data.market_ticker})",
                    alt.value([6, 4]),
                    alt.value([1, 0]),
                ),
                tooltip=[
                    f"{date_col}:T",
                    "Strategy:N",
                    alt.Tooltip("Value:Q", format=",.2f"),
                ],
            )
            .properties(height=440)
            .interactive()
        )
        st.altair_chart(chart, width="stretch")

    with tab_report:
        with tempfile.TemporaryDirectory() as tmpdir:
            txt_path = os.path.join(tmpdir, "report.txt")
            optimizer.save_multi_report(
                results=eight_results,
                data=market_data,
                profile=profile_result,
                capital=capital,
                investor_name=investor_name,
                txt_filename=txt_path,
                backtest_table=multi_backtest["summary_table"],
            )
            with open(txt_path, "r", encoding="utf-8") as f:
                report_text = f.read()

        st.download_button(
            label="⬇️ Download 8-Portfolio Report (.txt)",
            data=report_text.encode("utf-8"),
            file_name=f"{investor_name.replace(' ', '_')}_8_portfolios_report.txt",
            mime="text/plain",
        )
        st.code(report_text, language="text")
