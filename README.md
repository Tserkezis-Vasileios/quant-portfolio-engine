# Quantitative Robo-Advisor & Portfolio Optimization Engine

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Quantitative%20Finance-success)
![Solver](https://img.shields.io/badge/Solver-SciPy%20SLSQP-orange)


An end-to-end automated portfolio optimization, web dashboard, and backtesting engine built in Python. The system bridges Behavioral Finance and Modern Portfolio Theory by translating an investor's financial capacity, psychological risk tolerance, and lock-up horizon into a personalized, out-of-sample validated portfolio combining US Treasury securities and US equities.

🔗 **Live Interactive App:** [Launch on Streamlit Cloud](https://quant-portfolio-engine-vmhpkcwjvud4jq7z8rajf7.streamlit.app/)

---

## Pipeline Architecture
The application runs a 5-stage quantitative pipeline accessible via both an interactive **Streamlit Web UI (`app.py`)** and a **CLI orchestrator (`main.py`)**:

### 1. Behavioral & Financial Risk Profiling (`profiler.py`)
* Evaluates **Objective Risk Capacity** (7 weighted factors) and **Subjective Risk Willingness** (5 weighted factors) on a 1.0–9.0 scale.
* Applies the conservative Min-Rule ($\min(\text{Capacity}, \text{Willingness})$) to set target allocations ($w_{rf}$ vs. $w_{ra}$) and maps the lock-up horizon (1–10 years) to Hold-to-Maturity US Treasuries (`DGS1`–`DGS10`).

### 2. Market Data & Single-Index CAPM (`data_downloader.py`)
* Pulls 5 years of daily prices from **Yahoo Finance** (24 blue-chip stocks across 8 sectors + `SPY`) and constant-maturity yields from **FRED** with local 24-hour TTL caching and zero look-ahead bias alignment.
* Computes single-index CAPM regressions ($\alpha, \beta, R^2$) against `SPY` and effective risk-free yields without coupon reinvestment:
  $$r_{\text{eff}} = (1 + \text{YTM} \cdot T)^{1/T} - 1$$

### 3. Constrained Equity Optimization (`optimizer.py`)
* Maximizes the Sharpe Ratio ($\frac{w^T\mu - r_{\text{eff}}}{\sqrt{w^T\Sigma w}}$) via multi-start **SLSQP** (SciPy) under dynamic, profile-scaled concentration bounds ($w_{\min} \le w_i \le w_{\max}$).
* Automatically switches to **Global Minimum Variance (GMV)** ($\min w^T\Sigma w$) when expected equity risk premia are non-positive ($\text{Sharpe} \le 0$).

### 4. Capital Allocation Line (CAL) Synthesis (`optimizer.py`)
* Blends the optimal equity basket ($w_{ra}$) with the zero-volatility HTM Treasury bond ($w_{rf}$) along the CAL to output exact currency allocations and portfolio-level risk metrics ($\sigma_p, \beta_p, \alpha_p, \text{Sharpe}$).

### 5. Out-of-Sample Buy & Hold Backtesting (`backtester.py`)
* Splits data strictly into **80% In-Sample Train / 20% Out-of-Sample Test**, re-estimating all parameters exclusively on training data to eliminate look-ahead bias.
* Evaluates realized Buy & Hold performance on unseen test data against 100% Optimal Equities, Equal-Weight ($1/N$), and `SPY`.

---

## Project Structure

```text
quant-portfolio-engine/
├── app.py                    # Streamlit interactive web application & visualizations
├── main.py                   # CLI entry point & 5-stage pipeline orchestrator
├── profiler.py               # Stage 1: 12-question Capacity/Willingness profiler & Treasury mapper
├── data_downloader.py        # Stage 2: Yahoo Finance & FRED ingestion, TTL cache, CAPM engine
├── optimizer.py              # Stages 3 & 4: Multi-start SLSQP (Max Sharpe / GMV), CAL & reporting
├── backtester.py             # Stage 5: Strict 80/20 Out-of-Sample Buy & Hold validation engine
├── fred_treasury_yields.csv  # Fallback/cached US Treasury yield data from FRED 
├── requirements.txt          # Python dependencies
├── .market_cache/            # Local CSV cache (git-ignored)
└── reports/                  # Timestamped reports & PNG charts (git-ignored)
