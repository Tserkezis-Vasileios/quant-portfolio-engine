from dataclasses import dataclass
from typing import Any, Dict
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_downloader import MarketDataBundle, MarketDataLoader
from optimizer import OPTIMIZATION_MODES, PORTFOLIO_BANDS, PortfolioOptimizer
from profiler import InvestorProfileResult


@dataclass
class BacktestResult:
    train_start: str
    train_end: str
    train_obs: int
    test_start: str
    test_end: str
    test_obs: int
    summary_table: pd.DataFrame
    equity_curves: pd.DataFrame


class PortfolioBacktester:
    """
    Stage 5: Strict Out-of-Sample Buy & Hold Backtesting Engine.
    Trains Markowitz weights exclusively on the in-sample window (e.g., 80%)
    and evaluates realized performance on unseen test data (e.g., 20%) with
    zero intervention (no daily rebalancing and no coupon reinvestment).
    """

    def __init__(self, optimizer: PortfolioOptimizer):
        self.optimizer = optimizer

    def _build_train_bundle(self, data: MarketDataBundle, split_idx: int) -> MarketDataBundle:
        ppy = data.periods_per_year
        train_ret = data.returns.iloc[:split_idx]
        train_mkt = data.market_returns.iloc[:split_idx]
        train_bond_yields = data.bond_yields.iloc[:split_idx]
        train_bond_ret = data.bond_returns.iloc[:split_idx]

        # Locked-in nominal YTM & effective annual yield (no coupon reinvestment) at end of train window
        train_nominal_ytm = round(float(train_bond_yields.iloc[-1]), 6)
        train_eff_rf = MarketDataLoader.compute_effective_no_reinvest_rate(
            train_nominal_ytm, data.lockup_years
        )

        train_bond_stats = {
            "ticker": data.bond_ticker,
            "name": data.bond_name,
            "nominal_ytm": train_nominal_ytm,
            "annual_return": train_eff_rf,
            "annual_volatility": 0.0,
        }

        train_mkt_stats = {
            "ticker": data.market_ticker,
            "name": data.market_stats["name"],
            "annual_return": round(float(train_mkt.mean() * ppy), 6),
            "annual_volatility": round(float(train_mkt.std() * np.sqrt(ppy)), 6),
        }

        # Recompute CAPM strictly on training window to avoid look-ahead bias
        train_capm = MarketDataLoader.compute_capm_regression(
            eq_returns=train_ret,
            market_returns=train_mkt,
            bond_returns=train_bond_ret,
            periods_per_year=ppy,
        )

        return MarketDataBundle(
            tickers=data.tickers,
            prices=data.prices.iloc[: split_idx + 1],
            returns=train_ret,
            mean_returns=train_ret.mean() * ppy,
            volatilities=train_ret.std() * np.sqrt(ppy),
            cov_matrix=train_ret.cov() * ppy,
            corr_matrix=train_ret.corr(),
            risk_free_rate=train_eff_rf,
            nominal_ytm=train_nominal_ytm,
            lockup_years=data.lockup_years,
            bond_ticker=data.bond_ticker,
            bond_name=data.bond_name,
            bond_yields=train_bond_yields,
            bond_returns=train_bond_ret,
            bond_stats=train_bond_stats,
            market_ticker=data.market_ticker,
            market_returns=train_mkt,
            market_stats=train_mkt_stats,
            capm_metrics=train_capm,
            periods_per_year=ppy,
        )

    @staticmethod
    def _curve_to_daily_returns(equity_curve: pd.Series, initial_capital: float) -> pd.Series:
        daily_ret = equity_curve.pct_change()
        daily_ret.iloc[0] = (equity_curve.iloc[0] / initial_capital) - 1.0
        return daily_ret

    @staticmethod
    def _compute_strategy_metrics(
        name: str,
        daily_returns: pd.Series,
        equity_curve: pd.Series,
        capital: float,
        rf_annual: float,
        ppy: int,
    ) -> Dict[str, str]:
        final_val = float(equity_curve.iloc[-1])
        total_ret = (final_val / capital) - 1.0

        # Geometric annualized return consistent with cumulative equity curve
        n_obs = max(len(daily_returns), 1)
        ann_ret = float((final_val / capital) ** (ppy / n_obs) - 1.0)
        ann_vol = float(daily_returns.std() * np.sqrt(ppy))
        sharpe = (ann_ret - rf_annual) / ann_vol if ann_vol > 1e-8 else 0.0

        running_max = equity_curve.cummax()
        drawdowns = (equity_curve - running_max) / running_max
        max_dd = float(drawdowns.min())

        return {
            "Strategy": name,
            "Final Value": f"{final_val:,.2f}",
            "Cum. Return": f"{total_ret:+.2%}",
            "Ann. Return": f"{ann_ret:+.2%}",
            "Ann. Vol (σ)": f"{ann_vol:.2%}",
            "Sharpe Ratio": f"{sharpe:.3f}",
            "Max Drawdown": f"{max_dd:.2%}",
        }

    def run_out_of_sample_backtest(
        self,
        data: MarketDataBundle,
        profile: InvestorProfileResult,
        capital: float,
        test_ratio: float = 0.20,
        method: str = "max_sharpe",
        bound_label: str = "0-100%",
        min_w: float = 0.0,
        max_w: float = 1.0,
    ) -> BacktestResult:
        n_total = len(data.returns)
        split_idx = int(n_total * (1.0 - test_ratio))
        if split_idx < 60 or (n_total - split_idx) < 20:
            raise ValueError("Insufficient observations for reliable Train/Test split.")

        # 1. Fit optimization strictly on training data
        train_bundle = self._build_train_bundle(data, split_idx)
        train_opt = self.optimizer.run_optimization(
            data=train_bundle,
            profile=profile,
            method=method,
            bound_label=bound_label,
            min_w=min_w,
            max_w=max_w,
        )

        # 2. Extract unseen test window
        test_eq_ret = data.returns.iloc[split_idx:]
        test_mkt_ret = data.market_returns.iloc[split_idx:]
        ppy = data.periods_per_year
        n_test = len(test_eq_ret)

        # 3. Strict Buy & Hold cumulative growth per individual stock (no rebalancing drift correction)
        individual_stock_growth = (1.0 + test_eq_ret).cumprod()

        eq_weights = train_opt.equity_portfolio.weights.values
        opt_eq_growth = pd.Series(individual_stock_growth.values @ eq_weights, index=test_eq_ret.index)
        opt_eq_curve = capital * opt_eq_growth
        opt_eq_daily = self._curve_to_daily_returns(opt_eq_curve, capital)

        # Final Portfolio: Buy & Hold Equities + Risk-Free simple interest (no coupon reinvestment)
        locked_nominal_ytm = train_bundle.nominal_ytm
        locked_eff_rf = train_bundle.risk_free_rate
        rf_daily_rate = locked_nominal_ytm / ppy
        days_elapsed = np.arange(1, n_test + 1, dtype=float)
        rf_simple_growth = 1.0 + days_elapsed * rf_daily_rate

        final_port_curve = pd.Series(
            capital * (profile.w_ra * opt_eq_growth.values + profile.w_rf * rf_simple_growth),
            index=test_eq_ret.index,
        )
        final_port_daily = self._curve_to_daily_returns(final_port_curve, capital)

        # Equal-Weight Stocks (1/N Buy & Hold Baseline)
        n_stocks = len(data.tickers)
        eq_weight_growth = pd.Series(
            individual_stock_growth.values @ np.full(n_stocks, 1.0 / n_stocks),
            index=test_eq_ret.index,
        )
        eq_weight_curve = capital * eq_weight_growth
        eq_weight_daily = self._curve_to_daily_returns(eq_weight_curve, capital)

        mkt_curve = capital * (1.0 + test_mkt_ret).cumprod()

        # 4. Build performance summary table & curves DataFrame
        strategies = [
            (
                f"Final Portfolio ({profile.w_rf:.0%} {data.bond_ticker} / {profile.w_ra:.0%} Eq.)",
                final_port_daily,
                final_port_curve,
            ),
            ("Optimal Equity Basket (100% Stocks B&H)", opt_eq_daily, opt_eq_curve),
            ("Equal-Weight Stocks (1/N B&H Baseline)", eq_weight_daily, eq_weight_curve),
            (f"Market Benchmark ({data.market_ticker})", test_mkt_ret, mkt_curve),
        ]

        rows = [
            self._compute_strategy_metrics(label, ret_s, curve_s, capital, locked_eff_rf, ppy)
            for label, ret_s, curve_s in strategies
        ]
        summary_df = pd.DataFrame(rows)

        curves = pd.DataFrame(index=test_eq_ret.index)
        for label, _, curve_s in strategies:
            curves[label] = curve_s

        return BacktestResult(
            train_start=str(data.returns.index[0].date()),
            train_end=str(data.returns.index[split_idx - 1].date()),
            train_obs=split_idx,
            test_start=str(test_eq_ret.index[0].date()),
            test_end=str(test_eq_ret.index[-1].date()),
            test_obs=n_test,
            summary_table=summary_df,
            equity_curves=curves,
        )

    def run_multi_portfolio_backtest(
        self,
        data: MarketDataBundle,
        profile: InvestorProfileResult,
        capital: float,
        test_ratio: float = 0.20,
    ) -> Dict[str, Any]:
        """
        Out-of-sample buy & hold backtest for all 8 portfolios:
        4 Markowitz Min-Var + 4 Max Sharpe across bounds 0-100%, 0-50%, 0-25%, 8-25%.
        """
        n_total = len(data.returns)
        split_idx = int(n_total * (1.0 - test_ratio))
        if split_idx < 60 or (n_total - split_idx) < 20:
            raise ValueError("Insufficient observations for reliable Train/Test split.")

        train_bundle = self._build_train_bundle(data, split_idx)
        test_eq_ret = data.returns.iloc[split_idx:]
        test_mkt_ret = data.market_returns.iloc[split_idx:]
        ppy = data.periods_per_year
        n_test = len(test_eq_ret)

        individual_stock_growth = (1.0 + test_eq_ret).cumprod()
        locked_nominal_ytm = train_bundle.nominal_ytm
        locked_eff_rf = train_bundle.risk_free_rate
        rf_simple_growth = 1.0 + np.arange(1, n_test + 1, dtype=float) * (locked_nominal_ytm / ppy)

        curves = pd.DataFrame(index=test_eq_ret.index)
        rows = []

        for method, method_label in OPTIMIZATION_MODES:
            for bound_label, min_w, max_w in PORTFOLIO_BANDS:
                train_opt = self.optimizer.run_optimization(
                    data=train_bundle,
                    profile=profile,
                    method=method,
                    bound_label=bound_label,
                    min_w=min_w,
                    max_w=max_w,
                )
                eq_weights = train_opt.equity_portfolio.weights.values
                opt_eq_growth = pd.Series(
                    individual_stock_growth.values @ eq_weights,
                    index=test_eq_ret.index,
                )
                curve = pd.Series(
                    capital * (profile.w_ra * opt_eq_growth.values + profile.w_rf * rf_simple_growth),
                    index=test_eq_ret.index,
                )
                label = f"{method_label} ({bound_label})"
                curves[label] = curve
                daily = self._curve_to_daily_returns(curve, capital)
                rows.append(
                    self._compute_strategy_metrics(label, daily, curve, capital, locked_eff_rf, ppy)
                )

        mkt_curve = capital * (1.0 + test_mkt_ret).cumprod()
        curves[f"Benchmark ({data.market_ticker})"] = mkt_curve
        rows.append(
            self._compute_strategy_metrics(
                f"Benchmark ({data.market_ticker})",
                test_mkt_ret,
                mkt_curve,
                capital,
                locked_eff_rf,
                ppy,
            )
        )

        return {
            "train_start": str(data.returns.index[0].date()),
            "train_end": str(data.returns.index[split_idx - 1].date()),
            "train_obs": split_idx,
            "test_start": str(test_eq_ret.index[0].date()),
            "test_end": str(test_eq_ret.index[-1].date()),
            "test_obs": n_test,
            "summary_table": pd.DataFrame(rows),
            "equity_curves": curves,
        }

    def save_backtest_plot(
        self,
        backtest: BacktestResult,
        capital: float,
        investor_name: str = "Investor",
        png_filename: str = "backtest_performance.png",
    ) -> str:
        fig, ax = plt.subplots(figsize=(11.2, 6.2), dpi=300)

        colors = ["#2980b9", "#e74c3c", "#7f8c8d", "#8e44ad"]
        styles = ["-", "--", ":", "-."]

        for idx, col in enumerate(backtest.equity_curves.columns):
            ax.plot(
                backtest.equity_curves.index,
                backtest.equity_curves[col],
                label=col,
                color=colors[idx % len(colors)],
                linestyle=styles[idx % len(styles)],
                linewidth=2.2 if idx == 0 else 1.5,
            )

        ax.axhline(capital, color="black", linestyle="--", linewidth=0.9, alpha=0.5, label="Initial Capital")
        ax.set_title(
            f"Out-of-Sample Buy & Hold Backtest ({backtest.test_start} to {backtest.test_end})\nInvestor: {investor_name}",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        ax.set_ylabel("Portfolio Value (€/$)", fontsize=10.5)
        ax.set_xlabel("Date (Unseen Test Period)", fontsize=10.5)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

        plt.tight_layout()
        plt.savefig(png_filename, dpi=300)
        plt.close(fig)

        print(f"[Saved] Out-of-Sample Backtest chart exported to:\n  {png_filename}")
        return png_filename
