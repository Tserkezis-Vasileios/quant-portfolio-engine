import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from data_downloader import MarketDataBundle
from profiler import InvestorProfileResult

PORTFOLIO_BANDS: List[Tuple[str, float, float]] = [
    ("0-100%", 0.00, 1.00),
    ("0-50%", 0.00, 0.50),
    ("0-25%", 0.00, 0.25),
    ("8-25%", 0.08, 0.25),
]

OPTIMIZATION_MODES: List[Tuple[str, str]] = [
    ("min_var", "Markowitz Min-Var"),
    ("max_sharpe", "Max Sharpe"),
]


@dataclass
class OptimalEquityPortfolio:
    method: str
    method_label: str
    bound_label: str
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
    portfolio_key: str
    method: str
    method_label: str
    bound_label: str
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
    Stages 3 & 4: Personalized Markowitz Mean-Variance Optimization (Min-Var & Max Sharpe)
    across fixed equity weight bounds (0-100%, 0-50%, 0-25%, 8-25%), CAPM Beta/Alpha
    attribution, and Hold-to-Maturity US Treasury Capital Allocation Line (CAL) integration
    without coupon reinvestment.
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
        active_threshold: float = 0.005,
    ):
        self.base_min_weight = min_weight
        self.max_weight_cap = max_weight_cap
        self.active_threshold = active_threshold

    @staticmethod
    def allocate_capital_amounts(
        capital: float,
        w_rf: float,
        eq_weights: pd.Series,
        bond_ticker: str,
        bond_step: float = 100.0,
        stock_step: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Rounds capital allocation into executable USD buckets:
        - US Treasury bond: multiple of $100 (closest to target, capped so it never exceeds total capital)
        - Individual equities: multiple of $1 (Largest Remainder Method so total matches remaining capital)
        """
        total_cap = max(float(capital), 0.0)
        max_bond_amt = math.floor(total_cap / bond_step) * bond_step
        raw_bond_amt = total_cap * float(w_rf)
        bond_amt = min(round(raw_bond_amt / bond_step) * bond_step, max_bond_amt)
        bond_amt = float(max(0.0, bond_amt))

        remaining_for_eq = max(0.0, total_cap - bond_amt)
        target_eq_units = int(math.floor(remaining_for_eq / stock_step))

        raw_stock_units: Dict[str, float] = {}
        floored_units: Dict[str, int] = {}
        remainders: List[Tuple[float, str]] = []

        weights_sum = float(eq_weights.sum())
        norm_weights = eq_weights / weights_sum if weights_sum > 1e-12 else eq_weights

        for ticker, w in norm_weights.items():
            exact_units = target_eq_units * float(w)
            fl_u = int(math.floor(exact_units))
            raw_stock_units[ticker] = exact_units
            floored_units[ticker] = fl_u
            remainders.append((exact_units - fl_u, ticker))

        units_to_distribute = target_eq_units - sum(floored_units.values())
        remainders.sort(key=lambda x: x[0], reverse=True)
        for i in range(max(0, units_to_distribute)):
            _, t = remainders[i % len(remainders)]
            floored_units[t] += 1

        asset_amounts: Dict[str, float] = {bond_ticker: bond_amt}
        equity_total = 0.0
        for ticker in eq_weights.index:
            amt = float(floored_units[ticker] * stock_step)
            asset_amounts[ticker] = amt
            equity_total += amt

        allocated_total = bond_amt + equity_total
        cash_residual = round(total_cap - allocated_total, 2)

        return {
            "bond_amount": bond_amt,
            "equity_amount": equity_total,
            "allocated_total": allocated_total,
            "cash_residual": cash_residual,
            "effective_w_rf": (bond_amt / total_cap) if total_cap > 0 else 0.0,
            "effective_w_ra": (equity_total / total_cap) if total_cap > 0 else 0.0,
            "asset_amounts": asset_amounts,
        }

    def _validate_bounds(self, n_stocks: int, min_w: float, max_w: float, label: str) -> None:
        if n_stocks < 2:
            raise ValueError("At least 2 stocks are required for portfolio optimization.")
        if min_w < 0.0 or max_w > 1.0 or min_w > max_w:
            raise ValueError(f"Invalid bounds [{min_w:.2%}, {max_w:.2%}] for {label}.")
        if n_stocks * min_w > 1.0 + 1e-6 or n_stocks * max_w < 1.0 - 1e-6:
            raise ValueError(
                f"Infeasible bounds {label} [{min_w:.2%}, {max_w:.2%}] for {n_stocks} stocks."
            )

    def _portfolio_metrics(
        self,
        weights: np.ndarray,
        mean_returns: np.ndarray,
        cov_matrix: np.ndarray,
        rf: float,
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
        n_random: int = 20,
        seed: int = 42,
    ) -> List[np.ndarray]:
        """Generates equal-weight plus random feasible initial weight vectors within [min_w, max_w]."""
        starts: List[np.ndarray] = [np.clip(np.full(n, 1.0 / n), min_w, max_w)]
        starts[0] /= np.sum(starts[0])
        rng = np.random.default_rng(seed)

        for _ in range(n_random):
            w = rng.uniform(min_w, max_w, size=n)
            for _ in range(80):
                w = np.clip(w, min_w, max_w)
                diff = 1.0 - np.sum(w)
                if abs(diff) < 1e-12:
                    break
                free = (w < max_w - 1e-12) if diff > 0 else (w > min_w + 1e-12)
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
        max_w: float,
    ) -> np.ndarray:
        """Global Minimum Variance (Markowitz risk minimization) solver."""
        n = sigma.shape[0]

        def port_variance(w: np.ndarray) -> float:
            return float(np.dot(w.T, np.dot(sigma, w)))

        bounds = tuple((min_w, max_w) for _ in range(n))
        constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
        initial_guesses = self._generate_feasible_starts(n, min_w, max_w, n_random=20)

        best_w: Optional[np.ndarray] = None
        best_var: float = np.inf

        for init_w in initial_guesses:
            result = minimize(
                port_variance,
                init_w,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-12, "maxiter": 1500},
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
        max_w: float,
    ) -> np.ndarray:
        if float(np.max(mu)) <= rf + 1e-8:
            return self._solve_min_variance_weights(sigma, min_w, max_w)

        n = len(mu)

        def neg_sharpe(w: np.ndarray) -> float:
            _, _, sharpe = self._portfolio_metrics(w, mu, sigma, rf)
            return -sharpe

        bounds = tuple((min_w, max_w) for _ in range(n))
        constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
        initial_guesses = self._generate_feasible_starts(n, min_w, max_w, n_random=20)

        best_w: Optional[np.ndarray] = None
        best_sharpe: float = -np.inf

        for init_w in initial_guesses:
            result = minimize(
                neg_sharpe,
                init_w,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-11, "maxiter": 1500},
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

        if best_w is None or best_sharpe <= 0.0:
            return self._solve_min_variance_weights(sigma, min_w, max_w)

        return best_w

    def _optimize_equity_basket(
        self,
        data: MarketDataBundle,
        profile: InvestorProfileResult,
        method: str = "max_sharpe",
        bound_label: str = "0-100%",
        min_w: float = 0.0,
        max_w: float = 1.0,
    ) -> OptimalEquityPortfolio:
        n = len(data.tickers)
        self._validate_bounds(n, min_w, max_w, bound_label)

        k = self.PROFILE_MULTIPLIERS.get(
            profile.profile_category,
            round(1.30 + 1.20 * profile.w_ra, 2),
        )

        mu = data.mean_returns.values
        sigma = data.cov_matrix.values
        rf = data.risk_free_rate

        method_map = dict(OPTIMIZATION_MODES)
        if method not in method_map:
            raise ValueError(f"Unsupported optimization method: {method}")

        if method == "min_var":
            clean_w = self._solve_min_variance_weights(sigma, min_w, max_w)
        else:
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
            method=method,
            method_label=method_map[method],
            bound_label=bound_label,
            min_weight=round(min_w, 6),
            max_weight=round(max_w, 6),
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
            equity_alpha=round(eq_alpha, 6),
        )

    def run_optimization(
        self,
        data: MarketDataBundle,
        profile: InvestorProfileResult,
        method: str = "max_sharpe",
        bound_label: str = "0-100%",
        min_w: float = 0.0,
        max_w: float = 1.0,
    ) -> FinalOptimizationResult:
        eq_portfolio = self._optimize_equity_basket(
            data=data,
            profile=profile,
            method=method,
            bound_label=bound_label,
            min_w=min_w,
            max_w=max_w,
        )

        w_rf = float(profile.w_rf)
        w_ra = float(profile.w_ra)
        rf = data.risk_free_rate

        final_dict: Dict[str, float] = {data.bond_ticker: w_rf}
        for ticker, eq_w in eq_portfolio.weights.items():
            final_dict[ticker] = w_ra * float(eq_w)

        total_weights = pd.Series(final_dict, dtype=float)
        bond_eff_ret = data.bond_stats["annual_return"]
        total_ret = w_rf * bond_eff_ret + w_ra * eq_portfolio.expected_return

        bond_vol = data.bond_stats["annual_volatility"]
        total_vol = float(
            np.sqrt((w_ra ** 2) * (eq_portfolio.volatility ** 2) + (w_rf ** 2) * (bond_vol ** 2))
        )

        total_sharpe = (total_ret - rf) / total_vol if total_vol > 1e-8 else 0.0
        total_risk_per_ret = total_vol / total_ret if total_ret > 1e-8 else float("inf")

        total_beta = w_ra * eq_portfolio.equity_beta
        total_alpha = w_ra * eq_portfolio.equity_alpha

        return FinalOptimizationResult(
            portfolio_key=f"{method}_{bound_label}",
            method=method,
            method_label=eq_portfolio.method_label,
            bound_label=bound_label,
            equity_portfolio=eq_portfolio,
            total_weights=total_weights,
            total_expected_return=round(total_ret, 6),
            total_volatility=round(total_vol, 6),
            eq_bond_correlation=0.0,
            total_sharpe_ratio=round(total_sharpe, 4),
            total_risk_per_unit_return=round(total_risk_per_ret, 4),
            total_portfolio_beta=round(total_beta, 4),
            total_portfolio_alpha=round(total_alpha, 6),
        )

    def run_all_eight_portfolios(
        self,
        data: MarketDataBundle,
        profile: InvestorProfileResult,
    ) -> Dict[str, FinalOptimizationResult]:
        """Builds 8 portfolios: 4 Markowitz Min-Var + 4 Max Sharpe across 0-100%, 0-50%, 0-25%, 8-25%."""
        results: Dict[str, FinalOptimizationResult] = {}
        for method, _ in OPTIMIZATION_MODES:
            for bound_label, min_w, max_w in PORTFOLIO_BANDS:
                res = self.run_optimization(
                    data=data,
                    profile=profile,
                    method=method,
                    bound_label=bound_label,
                    min_w=min_w,
                    max_w=max_w,
                )
                results[res.portfolio_key] = res
        return results

    @staticmethod
    def build_comparison_table(results: Dict[str, FinalOptimizationResult]) -> pd.DataFrame:
        rows = []
        for key, res in results.items():
            eq = res.equity_portfolio
            rows.append({
                "Key": key,
                "Method": res.method_label,
                "Bounds": res.bound_label,
                "Eq. Return": f"{eq.expected_return:.2%}",
                "Eq. Vol (σ)": f"{eq.volatility:.2%}",
                "Eq. Sharpe": f"{eq.sharpe_ratio:.3f}",
                "Total Return": f"{res.total_expected_return:.2%}",
                "Total Vol (σ)": f"{res.total_volatility:.2%}",
                "Total Sharpe": f"{res.total_sharpe_ratio:.3f}",
                "Eff. N Bets": f"{eq.effective_n_bets:.2f}",
                "Beta": f"{res.total_portfolio_beta:.3f}",
            })
        return pd.DataFrame(rows)

    def save_correlation_heatmap(
        self,
        data: MarketDataBundle,
        investor_name: str = "Investor",
        png_filename: str = "correlation_heatmap.png",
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
                    color=text_color, fontsize=8.8, fontweight="normal",
                )

        ax.set_title(
            f"Risky Asset Return Correlation Matrix (Diversification Map)\nInvestor: {investor_name}",
            fontsize=12,
            fontweight="bold",
            pad=14,
        )
        plt.tight_layout()
        plt.savefig(png_filename, dpi=300)
        plt.close(fig)

        print(f"[Saved] Correlation heatmap exported to:\n  {png_filename}")
        return png_filename

    def save_multi_portfolio_weights_plot(
        self,
        results: Dict[str, FinalOptimizationResult],
        tickers: List[str],
        investor_name: str = "Investor",
        png_filename: str = "all_8_portfolios_weights.png",
    ) -> str:
        keys = list(results.keys())
        weight_matrix = pd.DataFrame(
            {res.portfolio_key: res.equity_portfolio.weights.reindex(tickers) * 100.0 for res in results.values()}
        )

        fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=300)
        vmax = max(50.0, float(weight_matrix.values.max()))
        im = ax.imshow(weight_matrix.values, cmap="YlGnBu", aspect="auto", vmin=0, vmax=vmax)

        cbar = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
        cbar.set_label("Equity Weight (%)", fontsize=10)

        ax.set_xticks(np.arange(len(keys)))
        ax.set_xticklabels(
            [f"{r.method_label}\n({r.bound_label})" for r in results.values()],
            rotation=25,
            ha="right",
            fontsize=8.5,
            fontweight="bold",
        )
        ax.set_yticks(np.arange(len(tickers)))
        ax.set_yticklabels(tickers, fontsize=9.5, fontweight="bold")

        for i in range(len(tickers)):
            for j, _ in enumerate(keys):
                val = weight_matrix.iloc[i, j]
                ax.text(
                    j, i, f"{val:.1f}%",
                    ha="center", va="center",
                    fontsize=8,
                    color="black" if val < 35 else "white",
                )

        ax.set_title(f"8 Equity Portfolios Weight Matrix — {investor_name}", fontsize=12, fontweight="bold", pad=12)
        plt.tight_layout()
        plt.savefig(png_filename, dpi=300)
        plt.close(fig)
        return png_filename

    def save_efficient_frontier_plot(
        self,
        result: FinalOptimizationResult,
        data: MarketDataBundle,
        investor_name: str = "Investor",
        png_filename: str = "efficient_frontier.png",
        num_samples: int = 4000,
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
            seed=42,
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
                label="Feasible Equity Portfolios",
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
            label="Individual Stocks",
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
                color="#2c3e50",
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
            label=f"Benchmark ({data.market_ticker})",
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
            label=f"Capital Allocation Line (CAL Slope = Sharpe {eq_port.sharpe_ratio:.2f})",
        )

        ax.scatter(
            [rf_vol_pct],
            [rf_ret_pct],
            color="#27ae60",
            marker="s",
            s=85,
            zorder=6,
            label=f"Risk-Free HTM ({data.bond_ticker}: Eff. {rf_ret_pct:.2f}%, σ=0%)",
        )
        ax.scatter(
            [eq_vol_pct],
            [eq_ret_pct],
            color="#e74c3c",
            marker="*",
            s=220,
            zorder=7,
            label=f"Equity Basket ({eq_port.method_label}, Sharpe={eq_port.sharpe_ratio:.2f})",
        )
        ax.scatter(
            [result.total_volatility * 100.0],
            [result.total_expected_return * 100.0],
            color="#2980b9",
            marker="P",
            s=165,
            zorder=7,
            label=f"Final Combined Portfolio (CAL Sharpe={result.total_sharpe_ratio:.2f})",
        )

        ax.set_xlabel("Annualized Volatility / Risk σ (%)", fontsize=10.5)
        ax.set_ylabel("Expected Annual Return E(R) (%)", fontsize=10.5)
        ax.set_title(
            f"Markowitz Feasible Set & Capital Allocation Line (CAL)\nInvestor: {investor_name}",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8.2, framealpha=0.92)

        plt.tight_layout()
        plt.savefig(png_filename, dpi=300)
        plt.close(fig)

        print(f"[Saved] Efficient Frontier & CAL chart exported to:\n  {png_filename}")
        return png_filename

    def save_efficient_frontier_pair_plot(
        self,
        min_var_result: FinalOptimizationResult,
        max_sharpe_result: FinalOptimizationResult,
        data: MarketDataBundle,
        investor_name: str = "Investor",
        png_filename: str = "efficient_frontier_pair.png",
        num_samples: int = 2000,
    ) -> str:
        """
        Plots a single feasible-set cloud for a given weight-bound band and overlays
        BOTH Markowitz Min-Var and Max Sharpe equity baskets + their CALs.
        """
        n = len(data.tickers)
        mu = data.mean_returns.values
        sigma = data.cov_matrix.values
        rf = data.risk_free_rate

        eq_mv = min_var_result.equity_portfolio
        eq_ms = max_sharpe_result.equity_portfolio
        bound_label = eq_ms.bound_label
        min_w = eq_ms.min_weight
        max_w = eq_ms.max_weight

        feasible_samples = self._generate_feasible_starts(
            n=n,
            min_w=min_w,
            max_w=max_w,
            n_random=num_samples,
            seed=42,
        )

        sim_rets: List[float] = []
        sim_vols: List[float] = []
        sim_sharpes: List[float] = []
        for w in feasible_samples:
            r, v, s = self._portfolio_metrics(w, mu, sigma, rf)
            sim_rets.append(r * 100.0)
            sim_vols.append(v * 100.0)
            sim_sharpes.append(s)

        fig, ax = plt.subplots(figsize=(10.4, 6.2), dpi=180)

        if sim_rets:
            sc = ax.scatter(
                sim_vols,
                sim_rets,
                c=sim_sharpes,
                cmap="viridis",
                alpha=0.42,
                s=14,
                label=f"Feasible Set ({bound_label})",
            )
            cbar = plt.colorbar(sc, ax=ax, pad=0.02)
            cbar.set_label("Sharpe Ratio", fontsize=9.5)

        stock_vols = data.volatilities.values * 100.0
        stock_rets = data.mean_returns.values * 100.0
        ax.scatter(stock_vols, stock_rets, color="#7f8c8d", s=44, zorder=4, label="Individual Stocks")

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
                fontsize=8.2,
                fontweight="bold",
                color="#2c3e50",
            )

        spy_vol_pct = data.market_stats["annual_volatility"] * 100.0
        spy_ret_pct = data.market_stats["annual_return"] * 100.0
        ax.scatter(
            [spy_vol_pct], [spy_ret_pct],
            color="#8e44ad", marker="D", s=80, zorder=5,
            label=f"Benchmark ({data.market_ticker})",
        )

        rf_vol_pct = 0.0
        rf_ret_pct = data.bond_stats["annual_return"] * 100.0
        ax.scatter(
            [rf_vol_pct], [rf_ret_pct],
            color="#27ae60", marker="s", s=80, zorder=6,
            label=f"Risk-Free HTM ({data.bond_ticker}: {rf_ret_pct:.2f}%)",
        )

        ms_vol_pct = eq_ms.volatility * 100.0
        ms_ret_pct = eq_ms.expected_return * 100.0
        mv_vol_pct = eq_mv.volatility * 100.0
        mv_ret_pct = eq_mv.expected_return * 100.0

        max_x = max(ms_vol_pct, mv_vol_pct, spy_vol_pct) * 1.12
        cal_x = np.linspace(rf_vol_pct, max_x, 100)
        slope_ms = (ms_ret_pct - rf_ret_pct) / max(ms_vol_pct - rf_vol_pct, 1e-6)
        ax.plot(
            cal_x, rf_ret_pct + slope_ms * cal_x,
            color="#2563eb", linestyle="--", linewidth=1.6, zorder=4,
            label=f"CAL Max Sharpe (Sharpe={eq_ms.sharpe_ratio:.2f})",
        )

        ax.scatter(
            [ms_vol_pct], [ms_ret_pct],
            color="#2563eb", marker="*", s=220, zorder=7,
            label=f"Max Sharpe Eq. ({bound_label})",
        )
        ax.scatter(
            [max_sharpe_result.total_volatility * 100.0],
            [max_sharpe_result.total_expected_return * 100.0],
            color="#1d4ed8", marker="P", s=140, zorder=7,
            label=f"Max Sharpe Total (Sharpe={max_sharpe_result.total_sharpe_ratio:.2f})",
        )

        ax.scatter(
            [mv_vol_pct], [mv_ret_pct],
            color="#dc2626", marker="*", s=220, zorder=7,
            label=f"Min-Var Eq. ({bound_label}, Sharpe={eq_mv.sharpe_ratio:.2f})",
        )
        ax.scatter(
            [min_var_result.total_volatility * 100.0],
            [min_var_result.total_expected_return * 100.0],
            color="#b91c1c", marker="P", s=140, zorder=7,
            label=f"Min-Var Total (Sharpe={min_var_result.total_sharpe_ratio:.2f})",
        )

        ax.set_xlabel("Annualized Volatility / Risk σ (%)", fontsize=10.2)
        ax.set_ylabel("Expected Annual Return E(R) (%)", fontsize=10.2)
        ax.set_title(
            f"Efficient Frontier & CAL — Bounds {bound_label} (Min-Var vs. Max Sharpe)\nInvestor: {investor_name}",
            fontsize=11.5, fontweight="bold", pad=11,
        )
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

        plt.tight_layout()
        plt.savefig(png_filename, dpi=180)
        plt.close(fig)
        return png_filename

    def save_multi_report(
        self,
        results: Dict[str, FinalOptimizationResult],
        data: MarketDataBundle,
        profile: InvestorProfileResult,
        capital: float,
        investor_name: str = "Investor",
        txt_filename: str = "portfolio_8_results.txt",
        backtest_table: Optional[pd.DataFrame] = None,
    ) -> str:
        lines: List[str] = []
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines.append("=" * 96)
        lines.append("        8-PORTFOLIO OPTIMIZATION REPORT (4 MIN-VAR & 4 MAX-SHARPE)")
        lines.append(f"        Investor: {investor_name} | Capital: ${capital:,.2f} | Generated: {timestamp}")
        lines.append("=" * 96)
        lines.append(
            f"Profile: {profile.profile_category} | "
            f"Target Split: {profile.w_rf:.0%} {data.bond_ticker} / {profile.w_ra:.0%} Equities"
        )
        lines.append(
            "Rounding Rules: Treasury Bond -> multiple of $100 | Equities -> multiple of $1"
        )
        lines.append("\n" + self.build_comparison_table(results).to_string(index=False))

        for _, res in results.items():
            eq = res.equity_portfolio
            alloc = self.allocate_capital_amounts(
                capital=capital,
                w_rf=profile.w_rf,
                eq_weights=eq.weights,
                bond_ticker=data.bond_ticker,
            )
            lines.append("\n" + "-" * 96)
            lines.append(
                f"[{res.method_label} | Bounds: {res.bound_label}] "
                f"Eq. Ret={eq.expected_return:.2%}, Vol={eq.volatility:.2%}, Sharpe={eq.sharpe_ratio:.3f}"
            )
            lines.append(
                f"Rounded Capital Split: {data.bond_ticker}=${alloc['bond_amount']:,.0f} "
                f"({alloc['effective_w_rf']:.2%}) | Equities=${alloc['equity_amount']:,.0f} "
                f"({alloc['effective_w_ra']:.2%}) | Cash Residual=${alloc['cash_residual']:,.2f}"
            )
            rows = []
            for t in data.tickers:
                w_eq = float(eq.weights[t])
                w_tot = float(res.total_weights[t])
                amt = alloc["asset_amounts"][t]
                eff_w = (amt / capital) if capital > 0 else 0.0
                rows.append({
                    "Ticker": t,
                    "Eq. Weight": f"{w_eq:.2%}",
                    "Target Total %": f"{w_tot:.2%}",
                    "Effective %": f"{eff_w:.2%}",
                    "Amount ($)": f"${amt:,.0f}",
                })
            bond_amt = alloc["bond_amount"]
            bond_eff_w = (bond_amt / capital) if capital > 0 else 0.0
            rows.append({
                "Ticker": data.bond_ticker,
                "Eq. Weight": "-",
                "Target Total %": f"{res.total_weights[data.bond_ticker]:.2%}",
                "Effective %": f"{bond_eff_w:.2%}",
                "Amount ($)": f"${bond_amt:,.0f}",
            })
            lines.append(pd.DataFrame(rows).to_string(index=False))

        if backtest_table is not None:
            lines.append("\n" + "=" * 96)
            lines.append("        OUT-OF-SAMPLE BACKTEST COMPARISON (ALL 8 PORTFOLIOS)")
            lines.append("=" * 96)
            lines.append(backtest_table.to_string(index=False))

        with open(txt_filename, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return txt_filename
