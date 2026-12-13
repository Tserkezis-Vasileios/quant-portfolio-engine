from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from data_downloader import MarketDataBundle
from profiler import InvestorProfileResult


@dataclass
class OptimalEquityPortfolio:
    min_weight: float
    max_weight: float
    concentration_multiplier: float
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe_ratio: float
    risk_per_unit_excess_return: float
    risk_per_unit_total_return: float
    active_stocks_count: int
    effective_n_bets: float
    equity_beta: float
    equity_alpha: float


@dataclass
class FinalOptimizationResult:
    equity_portfolio: OptimalEquityPortfolio
    total_weights: pd.Series
    total_expected_return: float
    total_volatility: float
    eq_bond_correlation: float
    total_sharpe_ratio: float
    total_risk_per_unit_return: float
    total_portfolio_beta: float
    total_portfolio_alpha: float


class PortfolioOptimizer:
    """
    Stages 3 & 4: Personalized Markowitz Mean-Variance Optimization with dynamic
    profile- & universe-scaled upper weight bounds, CAPM Beta/Alpha attribution, and
    Hold-to-Maturity US Treasury Capital Allocation Line (CAL) integration without
    coupon reinvestment.
    """

    PROFILE_MULTIPLIERS: Dict[str, float] = {
        "Highly Conservative (Highly Risk-Averse)": 1.30,
        "Conservative (Risk-Averse)": 1.50,
        "Moderate (Balanced)": 1.80,
        "Growth-Oriented": 2.15,
        "Aggressive (Risk-Seeking)": 2.50,
    }

    def __init__(
        self,
        min_weight: float = 0.05,
        max_weight_cap: float = 0.45,
        active_threshold: float = 0.005
    ):
        self.base_min_weight = min_weight
        self.max_weight_cap = max_weight_cap
        self.active_threshold = active_threshold

    def _compute_personalized_bounds(
        self,
        n_stocks: int,
        profile: InvestorProfileResult
    ) -> Tuple[float, float, float]:
        if n_stocks < 2:
            raise ValueError("At least 2 stocks are required for portfolio optimization.")

        k = self.PROFILE_MULTIPLIERS.get(
            profile.profile_category,
            round(1.30 + 1.20 * profile.w_ra, 2)
        )

        min_w = min(self.base_min_weight, round(0.80 / n_stocks, 4))
        raw_max_w = k / n_stocks
        min_feasible_max_w = (1.0 - min_w) / (n_stocks - 1) + 1e-4

        effective_cap = max(self.max_weight_cap, (1.0 / n_stocks) + 0.05)
        max_w = min(effective_cap, max(raw_max_w, min_feasible_max_w))

        if n_stocks * min_w > 1.0 + 1e-6 or n_stocks * max_w < 1.0 - 1e-6:
            raise ValueError(
                f"Infeasible bounds [{min_w:.2%}, {max_w:.2%}] for {n_stocks} stocks."
            )

        return round(min_w, 6), round(max_w, 6), k

    def _portfolio_metrics(
        self,
        weights: np.ndarray,
        mean_returns: np.ndarray,
        cov_matrix: np.ndarray,
        rf: float
    ) -> Tuple[float, float, float]:
        port_ret = float(np.dot(weights, mean_returns))
        port_vol = float(np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))))
        sharpe = (port_ret - rf) / port_vol if port_vol > 1e-8 else 0.0
        return port_ret, port_vol, sharpe

    def _generate_feasible_starts(
        self,
        n: int,
        min_w: float,
        max_w: float,
        n_random: int = 14,
        seed: int = 42
    ) -> List[np.ndarray]:
        """Generates equal-weight plus random feasible initial weight vectors within [min_w, max_w]."""
        starts: List[np.ndarray] = [np.full(n, 1.0 / n)]
        rng = np.random.default_rng(seed)

        for _ in range(n_random):
            w = rng.uniform(min_w, max_w, size=n)
            for _ in range(50):
                w = np.clip(w, min_w, max_w)
                diff = 1.0 - np.sum(w)
                if abs(diff) < 1e-12:
                    break
                if diff > 0:
                    free = w < max_w - 1e-12
                else:
                    free = w > min_w + 1e-12
                if not np.any(free):
                    break
                w[free] += diff / np.sum(free)

            w = np.clip(w, min_w, max_w)
            w /= np.sum(w)
            starts.append(w)

        return starts

    def _solve_min_variance_weights(
        self,
        sigma: np.ndarray,
        min_w: float,
        max_w: float
    ) -> np.ndarray:
        """
        Global Minimum Variance (GMV) fallback solver.
        Used when all feasible equity portfolios underperform the risk-free rate (Sharpe <= 0)
        to prevent volatility-seeking distortion.
        """
        n = sigma.shape[0]

        def port_variance(w: np.ndarray) -> float:
            return float(np.dot(w.T, np.dot(sigma, w)))

        bounds = tuple((min_w, max_w) for _ in range(n))
        constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
        initial_guesses = self._generate_feasible_starts(n, min_w, max_w, n_random=14)

        best_w: Optional[np.ndarray] = None
        best_var: float = np.inf

        for init_w in initial_guesses:
            result = minimize(
                port_variance,
                init_w,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-12, "maxiter": 1000}
            )
            if result.success:
                candidate_w = np.clip(result.x, min_w, max_w)
                candidate_w /= np.sum(candidate_w)
                cand_var = port_variance(candidate_w)
                if cand_var < best_var:
                    best_var = cand_var
                    best_w = candidate_w

        if best_w is None:
            for init_w in initial_guesses:
                cand_var = port_variance(init_w)
                if cand_var < best_var:
                    best_var = cand_var
                    best_w = init_w.copy()

        if best_w is None:
            raise RuntimeError("Global Minimum Variance optimization failed across all initializations.")

        return best_w

    def _solve_max_sharpe_weights(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
        rf: float,
        min_w: float,
        max_w: float
    ) -> np.ndarray:
        if float(np.max(mu)) <= rf + 1e-8:
            return self._solve_min_variance_weights(sigma, min_w, max_w)

        n = len(mu)

        def neg_sharpe(w: np.ndarray) -> float:
            _, _, sharpe = self._portfolio_metrics(w, mu, sigma, rf)
            return -sharpe

        bounds = tuple((min_w, max_w) for _ in range(n))
        constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
        initial_guesses = self._generate_feasible_starts(n, min_w, max_w, n_random=14)

        best_w: Optional[np.ndarray] = None
        best_sharpe: float = -np.inf

        for init_w in initial_guesses:
            result = minimize(
                neg_sharpe,
                init_w,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-10, "maxiter": 1000}
            )
            if result.success:
                candidate_w = np.clip(result.x, min_w, max_w)
                candidate_w /= np.sum(candidate_w)
                _, _, cand_sharpe = self._portfolio_metrics(candidate_w, mu, sigma, rf)
                if cand_sharpe > best_sharpe:
                    best_sharpe = cand_sharpe
                    best_w = candidate_w

        if best_w is None:
            for init_w in initial_guesses:
                _, _, cand_sharpe = self._portfolio_metrics(init_w, mu, sigma, rf)
                if cand_sharpe > best_sharpe:
                    best_sharpe = cand_sharpe
                    best_w = init_w.copy()

        if best_w is None:
            raise RuntimeError("Portfolio optimization failed across all multi-start initializations.")

        if best_sharpe <= 0.0:
            return self._solve_min_variance_weights(sigma, min_w, max_w)

        return best_w

    def _optimize_equity_basket(
        self,
        data: MarketDataBundle,
        profile: InvestorProfileResult
    ) -> OptimalEquityPortfolio:
        n = len(data.tickers)
        min_w, max_w, k = self._compute_personalized_bounds(n, profile)

        mu = data.mean_returns.values
        sigma = data.cov_matrix.values
        rf = data.risk_free_rate

        clean_w = self._solve_max_sharpe_weights(mu, sigma, rf, min_w, max_w)

        port_ret, port_vol, sharpe = self._portfolio_metrics(clean_w, mu, sigma, rf)
        excess_ret = port_ret - rf

        risk_per_excess = (port_vol / excess_ret) if excess_ret > 1e-6 else float("inf")
        risk_per_total = (port_vol / port_ret) if port_ret > 1e-6 else float("inf")

        active_count = int(np.sum(clean_w >= self.active_threshold))
        eff_n = float(1.0 / np.sum(clean_w ** 2))

        weights_series = pd.Series(clean_w, index=data.tickers, dtype=float)

        aligned_capm = data.capm_metrics.loc[data.tickers]
        eq_beta = float(np.dot(clean_w, aligned_capm["Beta (Slope)"].values))
        eq_alpha = float(np.dot(clean_w, aligned_capm["Alpha (Intercept)"].values))

        return OptimalEquityPortfolio(
            min_weight=min_w,
            max_weight=max_w,
            concentration_multiplier=k,
            weights=weights_series,
            expected_return=round(port_ret, 6),
            volatility=round(port_vol, 6),
            sharpe_ratio=round(sharpe, 4),
            risk_per_unit_excess_return=round(risk_per_excess, 4),
            risk_per_unit_total_return=round(risk_per_total, 4),
            active_stocks_count=active_count,
            effective_n_bets=round(eff_n, 2),
            equity_beta=round(eq_beta, 4),
            equity_alpha=round(eq_alpha, 6)
        )

    def run_optimization(
        self,
        data: MarketDataBundle,
        profile: InvestorProfileResult
    ) -> FinalOptimizationResult:
        eq_portfolio = self._optimize_equity_basket(data, profile)

        w_rf = float(profile.w_rf)
        w_ra = float(profile.w_ra)
        rf = data.risk_free_rate  # Effective Annual Yield without coupon reinvestment

        final_dict: Dict[str, float] = {data.bond_ticker: w_rf}
        for ticker, eq_w in eq_portfolio.weights.items():
            final_dict[ticker] = w_ra * float(eq_w)

        total_weights = pd.Series(final_dict, dtype=float)

        bond_eff_ret = data.bond_stats["annual_return"]
        total_ret = w_rf * bond_eff_ret + w_ra * eq_portfolio.expected_return

        bond_vol = data.bond_stats["annual_volatility"]  # 0.0
        total_vol = float(np.sqrt((w_ra ** 2) * (eq_portfolio.volatility ** 2) + (w_rf ** 2) * (bond_vol ** 2)))

        total_sharpe = (total_ret - rf) / total_vol if total_vol > 1e-8 else 0.0
        total_risk_per_ret = total_vol / total_ret if total_ret > 1e-8 else float("inf")

        total_beta = w_ra * eq_portfolio.equity_beta
        total_alpha = w_ra * eq_portfolio.equity_alpha

        return FinalOptimizationResult(
            equity_portfolio=eq_portfolio,
            total_weights=total_weights,
            total_expected_return=round(total_ret, 6),
            total_volatility=round(total_vol, 6),
            eq_bond_correlation=0.0,
            total_sharpe_ratio=round(total_sharpe, 4),
            total_risk_per_unit_return=round(total_risk_per_ret, 4),
            total_portfolio_beta=round(total_beta, 4),
            total_portfolio_alpha=round(total_alpha, 6)
        )

    def save_correlation_heatmap(
        self,
        data: MarketDataBundle,
        investor_name: str = "Investor",
        png_filename: str = "correlation_heatmap.png"
    ) -> str:
        combined_returns = data.returns.copy()

        market_ret_series = getattr(data, "market_returns", None)
        if market_ret_series is not None:
            combined_returns[data.market_ticker] = market_ret_series

        corr_matrix = combined_returns.corr()
        labels = list(corr_matrix.columns)
        n = len(labels)

        fig, ax = plt.subplots(figsize=(max(8.5, n * 0.9), max(7.0, n * 0.78)), dpi=300)
        im = ax.imshow(corr_matrix.values, cmap="RdYlBu_r", vmin=-1.0, vmax=1.0)

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Correlation Coefficient (ρ)", fontsize=10)

        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9.5, fontweight="bold")
        ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")

        for i in range(n):
            for j in range(n):
                val = corr_matrix.values[i, j]
                text_color = "white" if abs(val) > 0.65 else "black"
                ax.text(
                    j, i, f"{val:.2f}",
                    ha="center", va="center",
                    color=text_color, fontsize=8.8, fontweight="normal"
                )

        ax.set_title(
            f"Risky Asset Return Correlation Matrix (Diversification Map)\nInvestor: {investor_name}",
            fontsize=12,
            fontweight="bold",
            pad=14
        )
        plt.tight_layout()
        plt.savefig(png_filename, dpi=300)
        plt.close(fig)

        print(f"[Saved] Correlation heatmap exported to:\n  {png_filename}")
        return png_filename

    def save_scenario_weights_plot(
        self,
        result: FinalOptimizationResult,
        data: MarketDataBundle,
        investor_name: str = "Investor",
        png_filename: str = "portfolio_allocation.png"
    ) -> str:
        eq_port = result.equity_portfolio
        tickers = list(eq_port.weights.index)
        eq_vals = [float(eq_port.weights[t]) * 100.0 for t in tickers]
        min_pct = eq_port.min_weight * 100.0
        max_pct = eq_port.max_weight * 100.0

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=300)

        y_pos1 = np.arange(len(tickers))
        bars1 = ax1.barh(y_pos1, eq_vals, color="#2b5c8f", height=0.58, edgecolor="white")
        ax1.axvline(min_pct, color="#d9534f", linestyle="--", linewidth=1.3, label=f"Min Bound ({min_pct:.1f}%)")
        ax1.axvline(max_pct, color="#e67e22", linestyle="--", linewidth=1.3, label=f"Max Bound ({max_pct:.1f}%)")

        x1_limit = max(max_pct * 1.22, max(eq_vals) * 1.22, 10.0)
        ax1.set_yticks(y_pos1)
        ax1.set_yticklabels(tickers, fontweight="bold", fontsize=9.5)
        ax1.invert_yaxis()
        ax1.set_xlim(0, x1_limit)
        ax1.set_xlabel("Weight in Equity Basket (%)", fontsize=10)
        ax1.set_title("Equity Basket Optimization & Dynamic Bounds", fontsize=11, fontweight="bold")
        ax1.grid(axis="x", linestyle=":", alpha=0.6)
        ax1.legend(loc="lower right", fontsize=8.5)

        for bar, v in zip(bars1, eq_vals):
            ax1.text(
                v + (x1_limit * 0.015),
                bar.get_y() + bar.get_height() / 2.0,
                f"{v:.1f}%",
                va="center", ha="left", fontsize=8.5, fontweight="bold"
            )

        total_assets = list(result.total_weights.index)
        total_vals = [float(result.total_weights[a]) * 100.0 for a in total_assets]
        colors2 = ["#2e8b57" if a == data.bond_ticker else "#4a7ebb" for a in total_assets]

        x2_limit = max(max(total_vals) * 1.22, 10.0)
        y_pos2 = np.arange(len(total_assets))
        bars2 = ax2.barh(y_pos2, total_vals, color=colors2, height=0.58, edgecolor="white")
        ax2.set_yticks(y_pos2)
        ax2.set_yticklabels(total_assets, fontweight="bold", fontsize=9.5)
        ax2.invert_yaxis()
        ax2.set_xlim(0, x2_limit)
        ax2.set_xlabel("Total Portfolio Weight (%)", fontsize=10)
        ax2.set_title(f"Final Combined Allocation ({data.bond_ticker} HTM + Equities)", fontsize=11, fontweight="bold")
        ax2.grid(axis="x", linestyle=":", alpha=0.6)

        for bar, v in zip(bars2, total_vals):
            ax2.text(
                v + (x2_limit * 0.015),
                bar.get_y() + bar.get_height() / 2.0,
                f"{v:.1f}%",
                va="center", ha="left", fontsize=8.5, fontweight="bold"
            )

        fig.suptitle(
            f"Personalized Markowitz Portfolio Allocation — Investor: {investor_name}",
            fontsize=12.5,
            fontweight="bold",
            y=0.99
        )
        plt.tight_layout()
        plt.savefig(png_filename, dpi=300)
        plt.close(fig)

        print(f"[Saved] Portfolio allocation chart exported to:\n  {png_filename}")
        return png_filename

    def save_efficient_frontier_plot(
        self,
        result: FinalOptimizationResult,
        data: MarketDataBundle,
        investor_name: str = "Investor",
        png_filename: str = "efficient_frontier.png",
        num_samples: int = 4000
    ) -> str:
        eq_port = result.equity_portfolio
        n = len(data.tickers)
        mu = data.mean_returns.values
        sigma = data.cov_matrix.values
        rf = data.risk_free_rate

        min_w = eq_port.min_weight
        max_w = eq_port.max_weight

        feasible_samples = self._generate_feasible_starts(
            n=n,
            min_w=min_w,
            max_w=max_w,
            n_random=num_samples,
            seed=42
        )

        sim_rets: List[float] = []
        sim_vols: List[float] = []
        sim_sharpes: List[float] = []

        for w in feasible_samples:
            r, v, s = self._portfolio_metrics(w, mu, sigma, rf)
            sim_rets.append(r * 100.0)
            sim_vols.append(v * 100.0)
            sim_sharpes.append(s)

        fig, ax = plt.subplots(figsize=(10.8, 6.6), dpi=300)

        if sim_rets:
            sc = ax.scatter(
                sim_vols,
                sim_rets,
                c=sim_sharpes,
                cmap="viridis",
                alpha=0.45,
                s=14,
                label="Feasible Equity Portfolios"
            )
            cbar = plt.colorbar(sc, ax=ax, pad=0.02)
            cbar.set_label("Sharpe Ratio", fontsize=9.5)

        stock_vols = data.volatilities.values * 100.0
        stock_rets = data.mean_returns.values * 100.0
        ax.scatter(
            stock_vols,
            stock_rets,
            color="#7f8c8d",
            s=48,
            zorder=4,
            label="Individual Stocks"
        )

        sorted_indices = np.argsort(stock_vols)
        offsets = [(6, 5), (6, -10), (-6, 6), (6, 2)]
        for rank, idx in enumerate(sorted_indices):
            dx, dy = offsets[rank % len(offsets)]
            ha_align = "right" if dx < 0 else "left"
            ax.annotate(
                data.tickers[idx],
                (stock_vols[idx], stock_rets[idx]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha_align,
                fontsize=8.5,
                fontweight="bold",
                color="#2c3e50"
            )

        spy_vol_pct = data.market_stats["annual_volatility"] * 100.0
        spy_ret_pct = data.market_stats["annual_return"] * 100.0
        ax.scatter(
            [spy_vol_pct],
            [spy_ret_pct],
            color="#8e44ad",
            marker="D",
            s=85,
            zorder=5,
            label=f"Benchmark ({data.market_ticker})"
        )

        rf_vol_pct = 0.0
        rf_ret_pct = data.bond_stats["annual_return"] * 100.0
        eq_vol_pct = eq_port.volatility * 100.0
        eq_ret_pct = eq_port.expected_return * 100.0

        max_x = max(eq_vol_pct * 1.15, spy_vol_pct * 1.05)
        cal_x = np.linspace(rf_vol_pct, max_x, 100)
        slope = (eq_ret_pct - rf_ret_pct) / max(eq_vol_pct - rf_vol_pct, 1e-6)
        cal_y = rf_ret_pct + slope * (cal_x - rf_vol_pct)
        ax.plot(
            cal_x,
            cal_y,
            color="#e67e22",
            linestyle="--",
            linewidth=1.7,
            zorder=4,
            label=f"Capital Allocation Line (CAL Slope = Sharpe {eq_port.sharpe_ratio:.2f})"
        )

        ax.scatter(
            [rf_vol_pct],
            [rf_ret_pct],
            color="#27ae60",
            marker="s",
            s=85,
            zorder=6,
            label=f"Risk-Free HTM ({data.bond_ticker}: Eff. {rf_ret_pct:.2f}%, σ=0%)"
        )
        ax.scatter(
            [eq_vol_pct],
            [eq_ret_pct],
            color="#e74c3c",
            marker="*",
            s=220,
            zorder=7,
            label=f"Tangency Equity Basket (Sharpe={eq_port.sharpe_ratio:.2f})"
        )
        ax.scatter(
            [result.total_volatility * 100.0],
            [result.total_expected_return * 100.0],
            color="#2980b9",
            marker="P",
            s=165,
            zorder=7,
            label=f"Final Combined Portfolio (CAL Sharpe={result.total_sharpe_ratio:.2f})"
        )

        ax.set_xlabel("Annualized Volatility / Risk σ (%)", fontsize=10.5)
        ax.set_ylabel("Expected Annual Return E(R) (%)", fontsize=10.5)
        ax.set_title(
            f"Markowitz Feasible Set & Capital Allocation Line (CAL)\nInvestor: {investor_name}",
            fontsize=12,
            fontweight="bold",
            pad=12
        )
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8.2, framealpha=0.92)

        plt.tight_layout()
        plt.savefig(png_filename, dpi=300)
        plt.close(fig)

        print(f"[Saved] Efficient Frontier & CAL chart exported to:\n  {png_filename}")
        return png_filename

    def build_full_report_text(
        self,
        result: FinalOptimizationResult,
        data: MarketDataBundle,
        profile: InvestorProfileResult,
        capital: float,
        investor_name: str = "Investor",
        backtest: Optional[Any] = None
    ) -> str:
        lines: List[str] = []
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        eq_port = result.equity_portfolio
        n_stocks = len(data.tickers)

        lines.append("=" * 88)
        lines.append("           AUTOMATED PORTFOLIO ALLOCATION & OPTIMIZATION REPORT")
        lines.append(f"           Investor: {investor_name} | Generated on: {timestamp}")
        lines.append("=" * 88)

        # --- STAGE 1: INVESTOR RISK & HORIZON PROFILE ---
        lines.append("\n" + "=" * 88)
        lines.append("           STAGE 1: INVESTOR RISK & HORIZON PROFILE SUMMARY")
        lines.append("=" * 88)
        lines.append(f"Investor Name:               {investor_name}")
        lines.append(f"Non-Intervention Horizon:    {profile.lockup_years} Year(s)")
        lines.append(f"Selected Risk-Free Bond:     {profile.bond_name} [{profile.bond_ticker}]")
        lines.append(f"Profile Category:            {profile.profile_category}")
        lines.append(f"Capacity Score / Tolerance:  {profile.capacity_weighted_score:.2f}/9.00 ({profile.capacity_risk_tolerance:.2%})")
        lines.append(f"Willingness Score / Tol.:    {profile.willingness_weighted_score:.2f}/9.00 ({profile.willingness_risk_tolerance:.2%})")
        lines.append(f"Limiting Factor (min rule):  {profile.limiting_factor}")
        lines.append(f"Target Allocation:           {profile.w_rf:.2%} {data.bond_ticker} (HTM) | {profile.w_ra:.2%} Equities")
        lines.append(f"Advisory Note:               {profile.behavioral_alert}")

        # --- STAGE 2: MARKET DATA & CAPM ---
        lines.append("\n" + "=" * 88)
        lines.append(f"           STAGE 2: SINGLE-INDEX CAPM REGRESSION vs {data.market_ticker} (BETA & ALPHA)")
        lines.append("=" * 88)
        capm_df = pd.DataFrame({
            "Exp. Return": data.mean_returns.map("{:.2%}".format),
            "Volatility": data.volatilities.map("{:.2%}".format),
            "Beta (Slope)": data.capm_metrics["Beta (Slope)"].map("{:.3f}".format),
            "Alpha (Intercept)": data.capm_metrics["Alpha (Intercept)"].map("{:+.2%}".format),
            "R-Squared": data.capm_metrics["R_Squared"].map("{:.2%}".format),
        })
        lines.append(capm_df.to_string())
        lines.append(
            f"\nBenchmark ({data.market_ticker}): Annual Return = {data.market_stats['annual_return']:.2%}, "
            f"Volatility = {data.market_stats['annual_volatility']:.2%}"
        )
        lines.append(
            f"Risk-Free ({data.bond_ticker} HTM): Nominal YTM = {data.bond_stats['nominal_ytm']:.2%} | "
            f"Effective Annual Yield (No Coupon Reinv.) = {data.bond_stats['annual_return']:.2%}, Volatility = 0.00%"
        )

        # --- STAGE 3: MARKOWITZ OPTIMIZATION ---
        lines.append("\n" + "=" * 88)
        lines.append("           STAGE 3: PERSONALIZED MARKOWITZ EQUITY OPTIMIZATION")
        lines.append("=" * 88)
        lines.append(f"Selected Stocks (N):          {n_stocks} (Equal-Weight Baseline = {1.0 / n_stocks:.2%})")
        lines.append(f"Profile Multiplier (k):       {eq_port.concentration_multiplier:.2f}x ({profile.profile_category})")
        lines.append(f"Dynamic Weight Bounds:        [{eq_port.min_weight:.2%}, {eq_port.max_weight:.2%}] per stock")
        lines.append(f"Equity Basket Exp. Return:    {eq_port.expected_return:.2%}")
        lines.append(f"Equity Basket Volatility:     {eq_port.volatility:.2%}")
        lines.append(f"Equity Basket Sharpe Ratio:   {eq_port.sharpe_ratio:.3f}")
        lines.append(f"Risk / Unit Excess Return:    {eq_port.risk_per_unit_excess_return:.3f}")
        lines.append(f"Equity Basket Beta / Alpha:   Beta = {eq_port.equity_beta:.3f} | Alpha = {eq_port.equity_alpha:+.2%}")
        lines.append(f"Effective N Bets (1/Σw²):     {eq_port.effective_n_bets:.2f} / {n_stocks}")

        # --- STAGE 4: FINAL PORTFOLIO ---
        lines.append("\n" + "=" * 88)
        lines.append(f"           STAGE 4: FINAL PERSONALIZED PORTFOLIO ({data.bond_ticker} HTM + EQUITIES)")
        lines.append("=" * 88)
        lines.append(f"Investor Name:            {investor_name}")
        lines.append(f"Investment Capital:       {capital:,.2f}")
        lines.append(f"Investor Profile:         {profile.profile_category}")
        lines.append(
            f"Asset Split:              {profile.w_rf:.2%} {data.bond_ticker} "
            f"(Nom. YTM: {data.bond_stats['nominal_ytm']:.2%}, Eff. Yield: {data.bond_stats['annual_return']:.2%}) / "
            f"{profile.w_ra:.2%} Equities"
        )
        lines.append(f"Expected Annual Return:   {result.total_expected_return:.2%} ({result.total_expected_return * capital:+,.2f} / yr)")
        lines.append(f"Exact Portfolio Vol (σ):  {result.total_volatility:.2%}")
        lines.append(f"Portfolio Sharpe Ratio:   {result.total_sharpe_ratio:.3f}")
        lines.append(f"Portfolio Beta (vs SPY):  {result.total_portfolio_beta:.3f}")
        lines.append(f"Portfolio Alpha (vs SPY): {result.total_portfolio_alpha:+.2%}")
        lines.append("-" * 88)

        alloc_rows = []
        for asset, weight in result.total_weights.items():
            role = f"US Treasury HTM ({profile.lockup_years}Y)" if asset == data.bond_ticker else "Equity"
            beta_val = "0.000" if asset == data.bond_ticker else f"{data.capm_metrics.loc[asset, 'Beta (Slope)']:.3f}"
            alpha_val = "0.00%" if asset == data.bond_ticker else f"{data.capm_metrics.loc[asset, 'Alpha (Intercept)']:+.2%}"
            eq_w_str = "-" if asset == data.bond_ticker else f"{eq_port.weights[asset]:.2%}"

            alloc_rows.append({
                "Asset": asset,
                "Role": role,
                "Eq. Weight": eq_w_str,
                "Beta": beta_val,
                "Alpha": alpha_val,
                "Final Weight": f"{weight:.2%}",
                "Amount (€/$)": f"{weight * capital:,.2f}"
            })

        lines.append(pd.DataFrame(alloc_rows).to_string(index=False))

        # --- IN-SAMPLE BENCHMARK COMPARISON ---
        spy_ret = data.market_stats["annual_return"]
        spy_vol = data.market_stats["annual_volatility"]
        spy_sharpe = (spy_ret - data.risk_free_rate) / spy_vol if spy_vol > 1e-8 else 0.0

        lines.append("\n" + "-" * 88)
        lines.append(f"           IN-SAMPLE PERFORMANCE COMPARISON vs MARKET BENCHMARK ({data.market_ticker})")
        lines.append("-" * 88)

        comp_rows = [
            {
                "Portfolio / Benchmark": f"Market Benchmark ({data.market_ticker})",
                "Exp. Return": f"{spy_ret:.2%}",
                "Volatility": f"{spy_vol:.2%}",
                "Sharpe Ratio": f"{spy_sharpe:.3f}",
                "Sharpe vs SPY": "0.000 (Base)"
            },
            {
                "Portfolio / Benchmark": "Equity Basket (100% Stocks)",
                "Exp. Return": f"{eq_port.expected_return:.2%}",
                "Volatility": f"{eq_port.volatility:.2%}",
                "Sharpe Ratio": f"{eq_port.sharpe_ratio:.3f}",
                "Sharpe vs SPY": f"{eq_port.sharpe_ratio - spy_sharpe:+.3f}"
            },
            {
                "Portfolio / Benchmark": f"Final Portfolio ({profile.w_rf:.0%} {data.bond_ticker} / {profile.w_ra:.0%} Eq.)",
                "Exp. Return": f"{result.total_expected_return:.2%}",
                "Volatility": f"{result.total_volatility:.2%}",
                "Sharpe Ratio": f"{result.total_sharpe_ratio:.3f}",
                "Sharpe vs SPY": f"{result.total_sharpe_ratio - spy_sharpe:+.3f}"
            }
        ]
        lines.append(pd.DataFrame(comp_rows).to_string(index=False))

        # --- STAGE 5: OUT-OF-SAMPLE BACKTESTING ---
        if backtest is not None:
            lines.append("\n" + "=" * 88)
            lines.append("           STAGE 5: OUT-OF-SAMPLE BACKTESTING VALIDATION (UNSEEN TEST PERIOD)")
            lines.append("=" * 88)
            lines.append(f"Training Window (In-Sample):  {backtest.train_start} to {backtest.train_end} ({backtest.train_obs} obs)")
            lines.append(f"Testing Window (Unseen):      {backtest.test_start} to {backtest.test_end} ({backtest.test_obs} obs)")
            lines.append(f"Initial Test Capital:         {capital:,.2f}")
            lines.append("-" * 88)
            lines.append(backtest.summary_table.to_string(index=False))

        lines.append("=" * 88)
        return "\n".join(lines)

    def save_report(
        self,
        result: FinalOptimizationResult,
        data: MarketDataBundle,
        profile: InvestorProfileResult,
        capital: float,
        investor_name: str = "Investor",
        txt_filename: str = "portfolio_final_results.txt",
        backtest: Optional[Any] = None
    ) -> str:
        report_text = self.build_full_report_text(
            result=result,
            data=data,
            profile=profile,
            capital=capital,
            investor_name=investor_name,
            backtest=backtest
        )

        with open(txt_filename, "w", encoding="utf-8") as f:
            f.write(report_text + "\n")

        print(f"\n[Saved] Full report exported to:\n  {txt_filename}")
        return txt_filename