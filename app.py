import io
import os
import tempfile
import pandas as pd
import streamlit as st

from backtester import PortfolioBacktester
from data_downloader import MarketDataLoader
from optimizer import PortfolioOptimizer
from profiler import InvestorProfiler

# =====================================================================
# AUTOMATIC THEME CONFIG (Εξασφαλίζει πράσινο primaryColor αντί κόκκινου)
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
    page_title="SmartPortfolio — Markowitz & CAPM Optimizer",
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

    /* Top Brand Banner */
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

    /* Dark Blue Inputs */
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
    div[data-testid="stNumberInput"] button:hover {
        background-color: #324a82 !important;
    }

    /* Selectboxes & Multiselect Container */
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
    div[data-testid="stSelectbox"] svg,
    div[data-testid="stMultiSelect"] svg {
        fill: #cbd5e1 !important;
        color: #cbd5e1 !important;
    }

    ul[data-baseweb="menu"] {
        background-color: #1a2747 !important;
        border: 1px solid #354c82 !important;
    }
    ul[data-baseweb="menu"] li {
        color: #f0f4f8 !important;
    }
    ul[data-baseweb="menu"] li:hover {
        background-color: #273a69 !important;
    }

    /* =================================================================
       GREEN STOCK TAGS IN WATCHLIST
       ================================================================= */
    span[data-baseweb="tag"],
    [data-baseweb="tag"],
    [data-testid="stSidebar"] [data-baseweb="tag"],
    [data-testid="stMultiSelect"] [data-baseweb="tag"] {
        background-color: #128a2e !important;
        background: #128a2e !important;
        border: 1px solid #2ce650 !important;
        border-radius: 6px !important;
        color: #ffffff !important;
    }
    [data-baseweb="tag"] span,
    [data-baseweb="tag"] div,
    [data-baseweb="tag"] p {
        background-color: transparent !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-weight: 600 !important;
    }
    [data-baseweb="tag"] svg {
        fill: #ffffff !important;
        color: #ffffff !important;
    }

    /* Expander & Containers */
    div[data-testid="stExpander"] {
        background-color: #16213e !important;
        border: 1px solid #24345c !important;
        border-radius: 12px !important;
        overflow: hidden;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    div[data-testid="stExpander"] details summary {
        background-color: #1c2a4d !important;
        color: #ffffff !important;
        border-bottom: 1px solid #24345c !important;
        padding: 12px 16px !important;
    }
    div[data-testid="stExpander"] details summary p,
    div[data-testid="stExpander"] details summary span {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    div[data-testid="stExpander"] details summary svg {
        fill: #2ce650 !important;
    }

    /* Primary CTA Button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(180deg, #16cf3b 0%, #11b330 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 24px !important;
        font-weight: 700 !important;
        font-size: 0.98rem !important;
        padding: 0.65rem 1.5rem !important;
        box-shadow: 0 4px 14px rgba(19, 198, 54, 0.35) !important;
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(180deg, #14bd35 0%, #0e9c29 100%) !important;
        box-shadow: 0 6px 18px rgba(19, 198, 54, 0.5) !important;
        transform: translateY(-1px);
    }

    /* Download Report Button */
    div[data-testid="stDownloadButton"] > button {
        background: linear-gradient(180deg, #16cf3b 0%, #11b330 100%) !important;
        color: #ffffff !important;
        border: 1px solid #2ce650 !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        font-size: 0.98rem !important;
        padding: 0.65rem 1.5rem !important;
        box-shadow: 0 4px 12px rgba(19, 198, 54, 0.3) !important;
        transition: all 0.2s ease;
    }
    div[data-testid="stDownloadButton"] > button:hover {
        background: linear-gradient(180deg, #14bd35 0%, #0e9c29 100%) !important;
        box-shadow: 0 6px 16px rgba(19, 198, 54, 0.45) !important;
        transform: translateY(-1px);
    }
    div[data-testid="stDownloadButton"] > button p,
    div[data-testid="stDownloadButton"] > button span {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-weight: 700 !important;
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #16213e;
        border: 1px solid #24345c;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.2);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.4px;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 800 !important;
        font-size: 1.45rem !important;
    }

    /* Navigation Tabs */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        color: #94a3b8 !important;
        font-size: 0.92rem !important;
        padding-bottom: 10px !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #2ce650 !important;
        border-bottom-color: #13c636 !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: #13c636 !important;
    }

    /* Dataframes */
    div[data-testid="stDataFrame"] {
        background-color: #16213e;
        border-radius: 10px;
        border: 1px solid #24345c;
        overflow: hidden;
    }

    /* Bottom Portfolio Footer Bar */
    .fintech-bottom-bar {
        background: #16213e;
        border: 1px solid #24345c;
        border-top: 3px solid #13c636;
        border-radius: 10px;
        padding: 14px 24px;
        margin-top: 24px;
        display: flex;
        justify-content: space-around;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
        box-shadow: 0 -2px 14px rgba(0, 0, 0, 0.25);
    }
    .fintech-footer-item {
        text-align: center;
    }
    .fintech-footer-val {
        font-size: 1.15rem;
        font-weight: 800;
        color: #ffffff;
    }
    .fintech-footer-val.green {
        color: #2ce650;
    }
    .fintech-footer-lbl {
        font-size: 0.72rem;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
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
                <p class="fintech-title-text">Markowitz & CAPM Portfolio Builder</p>
                <p class="fintech-subtitle-text">Investor Profiling • Mean-Variance Optimization • Hold-to-Maturity Treasury CAL • Out-of-Sample Backtest</p>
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
    st.markdown("### 👤 Λογαριασμός & Κεφάλαιο")
    investor_name = st.text_input("Όνομα Επενδυτή", value="Investor").strip() or "Investor"
    capital = st.number_input("Διαθέσιμο Κεφάλαιο ($/€)", min_value=100.0, value=10000.0, step=500.0)

    st.divider()
    st.markdown("### 📊 Watchlist Επιλογής (5–10)")
    all_options = []
    label_to_ticker = {}
    ticker_to_company = {}
    for sector, stocks in loader.SECTOR_UNIVERSE.items():
        for ticker, company in stocks:
            label = f"{ticker} — {company} ({sector})"
            all_options.append(label)
            label_to_ticker[label] = ticker
            ticker_to_company[ticker] = company

    default_selection = [
        opt for opt in all_options
        if any(opt.startswith(t + " ") for t in ["AAPL", "MSFT", "JNJ", "JPM", "PG", "XOM"])
    ]
    selected_labels = st.multiselect(
        "Επιλέξτε 5 έως 10 τίτλους:",
        options=all_options,
        default=default_selection,
    )
    selected_tickers = [label_to_ticker[lbl] for lbl in selected_labels]

# =====================================================================
# STAGE 1: RISK SCORE QUESTIONNAIRE (3 PILLARS)
# =====================================================================
with st.expander("🛡️ Βήμα 1: Προφίλ Κινδύνου & Ορίζοντας Επένδυσης (Risk Score Assessment)", expanded=True):
    cap_answers = [5.0] * len(profiler.CAPACITY_QUESTIONS)
    will_answers = [5.0] * len(profiler.WILLINGNESS_QUESTIONS)

    pillar_sections = profiler.get_ui_sections()
    pillar_cols = st.columns(3, gap="medium")

    q_num = 1
    for col, section in zip(pillar_cols, pillar_sections):
        with col:
            st.markdown(f"#### {section['title']}")
            st.caption(section["subtitle"])
            for offset, (q_text, _, opts) in enumerate(section["questions"]):
                choice = st.selectbox(
                    f"{q_num}. {q_text.strip()}",
                    options=opts,
                    index=2,
                    key=f"{section['id']}_{offset}",
                )
                score = float(choice.split("-")[0].strip())
                if section["target_list"] == "capacity_answers":
                    cap_answers[section["start_index"] + offset] = score
                else:
                    will_answers[section["start_index"] + offset] = score
                q_num += 1

# =====================================================================
# PRIMARY ACTION BUTTON
# =====================================================================
run_btn = st.button("⚡ Δημιουργία Smart Portfolio & Backtest", type="primary", use_container_width=True)

if run_btn:
    if not (5 <= len(selected_tickers) <= 10):
        st.error(f"Έχετε επιλέξει {len(selected_tickers)} μετοχές. Παρακαλώ επιλέξτε αυστηρά από 5 έως 10 μετοχές.")
        st.stop()

    with st.spinner("Συγχρονισμός τιμών αγοράς (Yahoo Finance & FRED) και υπολογισμός βέλτιστου χαρτοφυλακίου..."):
        try:
            profile_result = profiler.evaluate_answers(
                investor_name=investor_name,
                capacity_answers=cap_answers,
                willingness_answers=will_answers,
            )

            market_data = loader.prepare_market_data(
                equity_tickers=selected_tickers,
                bond_ticker=profile_result.bond_ticker,
                bond_name=profile_result.bond_name,
                lockup_years=profile_result.lockup_years,
                frequency="daily",
            )

            optimizer = PortfolioOptimizer()
            final_result = optimizer.run_optimization(data=market_data, profile=profile_result)

            backtester = PortfolioBacktester(optimizer=optimizer)
            backtest_result = backtester.run_out_of_sample_backtest(
                data=market_data,
                profile=profile_result,
                capital=capital,
                test_ratio=0.20,
            )
        except Exception as e:
            st.error(f"Σφάλμα κατά την εκτέλεση: {e}")
            st.stop()

    # =================================================================
    # TOP PORTFOLIO KPI STRIP
    # =================================================================
    st.markdown(f"### 📌 Επισκόπηση Χαρτοφυλακίου — `{profile_result.profile_category}`")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Κατανομή (Ομόλογο / Μετοχές)", f"{profile_result.w_rf:.0%} / {profile_result.w_ra:.0%}")
    m2.metric("Αναμενόμενη Απόδοση", f"{final_result.total_expected_return:+.2%}")
    m3.metric("Ετήσια Μεταβλητότητα (σ)", f"{final_result.total_volatility:.2%}")
    m4.metric("Sharpe Ratio", f"{final_result.total_sharpe_ratio:.3f}")
    m5.metric("Portfolio Beta (vs SPY)", f"{final_result.total_portfolio_beta:.3f}")

    st.success(
        f"**Στρατηγική Σύσταση:** {profile_result.behavioral_alert}  |  "
        f"**Risk-Free Ομόλογο (HTM):** {profile_result.bond_name} (`{profile_result.bond_ticker}`)"
    )

    # =================================================================
    # NAVIGATION TABS
    # =================================================================
    tab_alloc, tab_charts, tab_capm, tab_bt, tab_report = st.tabs([
        "💼 Portfolio Holdings",
        "📈 Efficient Frontier & Weights",
        "📐 Stats & CAPM",
        "⏳ Backtest Performance",
        "📄 Full Report (.txt)",
    ])

    with tab_alloc:
        eq_port = final_result.equity_portfolio
        alloc_rows = []
        for asset, weight in final_result.total_weights.items():
            is_bond = asset == market_data.bond_ticker
            company_label = (
                f"{profile_result.bond_name} (HTM {profile_result.lockup_years}Y)"
                if is_bond
                else ticker_to_company.get(asset, asset)
            )
            alloc_rows.append({
                "Ticker": asset,
                "Asset / Εταιρεία": company_label,
                "Κατηγορία": "Treasury Bond" if is_bond else "Equity",
                "Βάρος Equity": "-" if is_bond else f"{eq_port.weights[asset]:.2%}",
                "Beta": "0.000" if is_bond else f"{market_data.capm_metrics.loc[asset, 'Beta (Slope)']:.3f}",
                "Alpha": "0.00%" if is_bond else f"{market_data.capm_metrics.loc[asset, 'Alpha (Intercept)']:+.2%}",
                "Κατανομή (%)": f"{weight:.2%}",
                "Επένδυση ($/€)": f"{weight * capital:,.2f}",
            })
        st.dataframe(pd.DataFrame(alloc_rows), use_container_width=True, hide_index=True)

    with tab_charts:
        with tempfile.TemporaryDirectory() as tmpdir:
            w_png = os.path.join(tmpdir, "weights.png")
            ef_png = os.path.join(tmpdir, "ef.png")
            optimizer.save_scenario_weights_plot(final_result, market_data, investor_name, w_png)
            optimizer.save_efficient_frontier_plot(final_result, market_data, investor_name, ef_png)

            c1, c2 = st.columns(2)
            with c1:
                st.image(w_png, caption="Κατανομή Βαρών & Όρια Κινδύνου", use_container_width=True)
            with c2:
                st.image(ef_png, caption="Markowitz Efficient Frontier & Capital Allocation Line", use_container_width=True)

    with tab_capm:
        col_left, col_right = st.columns([1.1, 1.0])
        with col_left:
            st.markdown("**Single-Index CAPM Regression vs SPY**")
            capm_display = pd.DataFrame({
                "Exp. Return": market_data.mean_returns.map("{:+.2%}".format),
                "Volatility": market_data.volatilities.map("{:.2%}".format),
                "Beta": market_data.capm_metrics["Beta (Slope)"].map("{:.3f}".format),
                "Alpha": market_data.capm_metrics["Alpha (Intercept)"].map("{:+.2%}".format),
                "R²": market_data.capm_metrics["R_Squared"].map("{:.2%}".format),
            })
            st.dataframe(capm_display, use_container_width=True)

        with col_right:
            with tempfile.TemporaryDirectory() as tmpdir:
                corr_png = os.path.join(tmpdir, "corr.png")
                optimizer.save_correlation_heatmap(market_data, investor_name, corr_png)
                st.image(corr_png, caption="Πίνακας Συσχετίσεων (Correlation Matrix)", use_container_width=True)

    with tab_bt:
        st.markdown(
            f"**Training Window:** `{backtest_result.train_start}` → `{backtest_result.train_end}` ({backtest_result.train_obs} obs)  |  "
            f"**Test Window:** `{backtest_result.test_start}` → `{backtest_result.test_end}` ({backtest_result.test_obs} obs)"
        )
        st.dataframe(backtest_result.summary_table, use_container_width=True, hide_index=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            bt_png = os.path.join(tmpdir, "bt.png")
            backtester.save_backtest_plot(backtest_result, capital, investor_name, bt_png)
            st.image(bt_png, caption="Out-of-Sample Buy & Hold Performance", use_container_width=True)

    with tab_report:
        report_text = optimizer.build_full_report_text(
            result=final_result,
            data=market_data,
            profile=profile_result,
            capital=capital,
            investor_name=investor_name,
            backtest=backtest_result,
        )
        st.info("Η αναλυτική αναφορά βελτιστοποίησης και backtesting είναι έτοιμη για λήψη σε μορφή κειμένου (.txt).")
        st.download_button(
            label="⬇️ Λήψη Πλήρους Αναφοράς (.txt)",
            data=report_text.encode("utf-8"),
            file_name=f"{investor_name.replace(' ', '_')}_portfolio_report.txt",
            mime="text/plain",
        )

    # =================================================================
    # BOTTOM PORTFOLIO EQUITY SUMMARY BAR
    # =================================================================
    est_annual_profit = final_result.total_expected_return * capital
    st.markdown(
        f"""
        <div class="fintech-bottom-bar">
            <div class="fintech-footer-item">
                <div class="fintech-footer-val">{capital * profile_result.w_rf:,.2f}</div>
                <div class="fintech-footer-lbl">Treasury Reserve ({profile_result.w_rf:.0%})</div>
            </div>
            <div class="fintech-footer-item">
                <div class="fintech-footer-val">{capital * profile_result.w_ra:,.2f}</div>
                <div class="fintech-footer-lbl">Allocated Equities ({profile_result.w_ra:.0%})</div>
            </div>
            <div class="fintech-footer-item">
                <div class="fintech-footer-val green">{est_annual_profit:+,.2f} ({final_result.total_expected_return:+.2%})</div>
                <div class="fintech-footer-lbl">Est. Annual Return</div>
            </div>
            <div class="fintech-footer-item">
                <div class="fintech-footer-val">{capital + est_annual_profit:,.2f}</div>
                <div class="fintech-footer-lbl">Projected 1Y Portfolio Value</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
