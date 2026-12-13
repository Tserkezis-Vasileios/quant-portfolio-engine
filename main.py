import os
import re
from datetime import datetime
from data_downloader import MarketDataLoader
from profiler import InvestorProfiler
from optimizer import PortfolioOptimizer
from backtester import PortfolioBacktester

MIN_STOCKS: int = 5
MAX_STOCKS: int = 10


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/*?:"<>|]', "", name).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned if cleaned else "Investor"


def prompt_investment_capital() -> float:
    while True:
        raw_val = input("\nEnter investment capital (e.g. 10000): ").strip()
        try:
            capital = float(raw_val)
            if capital > 0:
                return capital
            print("   [!] Capital must be greater than 0.")
        except ValueError:
            print("   [!] Invalid input. Please enter a valid numeric amount (e.g. 10000).")


def main():
    raw_name = input("Enter your name: ").strip()
    investor_name = raw_name if raw_name else "Investor"
    safe_investor_dir = sanitize_filename(investor_name)

    # =================================================================
    # STAGE 1: INVESTOR HORIZON & RISK PROFILING (w_rf vs w_ra + Bond)
    # =================================================================
    profiler = InvestorProfiler()
    profile_result = profiler.run_questionnaire(investor_name=investor_name)

    capital = prompt_investment_capital()

    # =================================================================
    # STAGE 2: ASSET SELECTION & MARKET DATA (μ, σ, Σ, ρ, FRED Rf, SPY)
    # =================================================================
    loader = MarketDataLoader()
    selected_stocks = loader.prompt_user_selection(
        min_stocks=MIN_STOCKS,
        max_stocks=MAX_STOCKS,
        bond_ticker=profile_result.bond_ticker,
        bond_name=profile_result.bond_name
    )
    print(f"\nDownloading market data and {profile_result.bond_ticker} Treasury yields...")
    try:
        market_data = loader.prepare_market_data(
            equity_tickers=selected_stocks,
            bond_ticker=profile_result.bond_ticker,
            bond_name=profile_result.bond_name,
            lockup_years=profile_result.lockup_years,
            frequency="daily"
        )
    except ConnectionError as e:
        print(f"\n   [!] {e}")
        while True:
            raw_in = input(f"   Enter current {profile_result.bond_ticker} annual yield in % (e.g., 4.25): ").strip()
            try:
                manual_pct = float(raw_in)
                if 0.0 <= manual_pct <= 25.0:
                    market_data = loader.prepare_market_data(
                        equity_tickers=selected_stocks,
                        bond_ticker=profile_result.bond_ticker,
                        bond_name=profile_result.bond_name,
                        lockup_years=profile_result.lockup_years,
                        frequency="daily",
                        risk_free_rate=manual_pct / 100.0
                    )
                    print(f"   -> Using manual risk-free nominal YTM: {manual_pct:.2f}%")
                    break
                print("   [!] Please enter a realistic yield between 0.0% and 25.0%.")
            except ValueError:
                print("   [!] Invalid numeric input. Enter a percentage like 4.25.")

    # =================================================================
    # STAGES 3 & 4: MARKOWITZ OPTIMIZATION
    # =================================================================
    optimizer = PortfolioOptimizer()
    final_result = optimizer.run_optimization(
        data=market_data,
        profile=profile_result
    )

    # =================================================================
    # STAGE 5: OUT-OF-SAMPLE BACKTESTING (4Y TRAIN / 1Y TEST)
    # =================================================================
    backtester = PortfolioBacktester(optimizer=optimizer)
    backtest_result = backtester.run_out_of_sample_backtest(
        data=market_data,
        profile=profile_result,
        capital=capital,
        test_ratio=0.20
    )

    # =================================================================
    # EXPORT REPORT & DIAGNOSTIC VISUALIZATIONS
    # =================================================================
    base_dir = os.path.dirname(os.path.abspath(__file__))
    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    investor_folder = os.path.join(base_dir, "reports", f"{safe_investor_dir}_{timestamp_tag}")
    os.makedirs(investor_folder, exist_ok=True)

    output_txt = os.path.join(investor_folder, f"{safe_investor_dir}_portfolio.txt")
    output_corr_png = os.path.join(investor_folder, f"{safe_investor_dir}_correlation.png")
    output_weights_png = os.path.join(investor_folder, f"{safe_investor_dir}_allocation.png")
    output_ef_png = os.path.join(investor_folder, f"{safe_investor_dir}_efficient_frontier.png")
    output_backtest_png = os.path.join(investor_folder, f"{safe_investor_dir}_backtest.png")

    optimizer.save_report(
        result=final_result,
        data=market_data,
        profile=profile_result,
        capital=capital,
        investor_name=investor_name,
        txt_filename=output_txt,
        backtest=backtest_result
    )

    optimizer.save_correlation_heatmap(
        data=market_data,
        investor_name=investor_name,
        png_filename=output_corr_png
    )

    optimizer.save_scenario_weights_plot(
        result=final_result,
        data=market_data,
        investor_name=investor_name,
        png_filename=output_weights_png
    )

    optimizer.save_efficient_frontier_plot(
        result=final_result,
        data=market_data,
        investor_name=investor_name,
        png_filename=output_ef_png
    )

    backtester.save_backtest_plot(
        backtest=backtest_result,
        capital=capital,
        investor_name=investor_name,
        png_filename=output_backtest_png
    )


if __name__ == "__main__":
    main()