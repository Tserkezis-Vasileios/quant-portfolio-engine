import os
import hashlib
import io
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class MarketDataBundle:
    tickers: List[str]
    prices: pd.DataFrame               # Clean aligned closing prices (stocks)
    returns: pd.DataFrame              # Periodic simple returns of stocks (daily or monthly)
    mean_returns: pd.Series            # Annualized expected returns (μ)
    volatilities: pd.Series            # Annualized standard deviations (σ)
    cov_matrix: pd.DataFrame           # Annualized covariance matrix (Σ)
    corr_matrix: pd.DataFrame          # Correlation matrix (ρ)
    risk_free_rate: float              # Effective annualized Rf (no coupon reinvestment)
    nominal_ytm: float                 # Raw locked-in nominal YTM from FRED
    lockup_years: int                  # Investment horizon T (years)
    bond_ticker: str                   # Selected FRED Treasury ticker (e.g., "DGS5")
    bond_name: str                     # Descriptive name of selected Treasury
    bond_yields: pd.Series             # Historical annualized yields (decimal) aligned to dates
    bond_returns: pd.Series            # Periodic risk-free accrual returns (for CAPM & Backtest)
    bond_stats: dict                   # Locked effective YTM & 0.0 volatility (Hold-to-Maturity)
    market_ticker: str                 # Market Benchmark ("SPY")
    market_returns: pd.Series          # Periodic returns of SPY
    market_stats: dict                 # Annualized return & vol of SPY
    capm_metrics: pd.DataFrame         # Slope (Beta), Intercept (Alpha), R-Squared per stock
    periods_per_year: int              # 252 for daily, 12 for monthly


class MarketDataLoader:
    """
    Stage 2: Curated Multi-Sector Asset Universe, Data Ingestion (Yahoo Finance for Equities/SPY
    + Federal Reserve FRED API for Hold-to-Maturity US Treasury Yields), Local Caching,
    and Single-Index CAPM Regression.
    """

    MARKET_BENCHMARK_TICKER: str = "SPY"
    MARKET_BENCHMARK_NAME: str = "SPDR S&P 500 ETF Trust (US Market)"

    DEFAULT_TREASURY_YIELDS: Dict[str, float] = {
        "DGS1": 0.0420,
        "DGS2": 0.0415,
        "DGS5": 0.0425,
        "DGS7": 0.0435,
        "DGS10": 0.0445,
    }

    SECTOR_UNIVERSE: Dict[str, List[Tuple[str, str]]] = {
        "Technology": [
            ("AAPL", "Apple Inc."),
            ("MSFT", "Microsoft Corp."),
            ("NVDA", "NVIDIA Corp.")
        ],
        "Communication Services": [
            ("GOOGL", "Alphabet Inc."),
            ("META", "Meta Platforms Inc."),
            ("DIS", "Walt Disney Co.")
        ],
        "Healthcare": [
            ("JNJ", "Johnson & Johnson"),
            ("UNH", "UnitedHealth Group"),
            ("PFE", "Pfizer Inc.")
        ],
        "Financials": [
            ("JPM", "JPMorgan Chase & Co."),
            ("V", "Visa Inc."),
            ("BRK-B", "Berkshire Hathaway")
        ],
        "Consumer Staples": [
            ("PG", "Procter & Gamble"),
            ("KO", "Coca-Cola Co."),
            ("WMT", "Walmart Inc.")
        ],
        "Consumer Discretionary": [
            ("AMZN", "Amazon.com Inc."),
            ("HD", "Home Depot Inc."),
            ("MCD", "McDonald's Corp.")
        ],
        "Energy & Materials": [
            ("XOM", "Exxon Mobil Corp."),
            ("CVX", "Chevron Corp."),
            ("LIN", "Linde plc")
        ],
        "Industrials & Utilities": [
            ("CAT", "Caterpillar Inc."),
            ("HON", "Honeywell International"),
            ("NEE", "NextEra Energy Inc.")
        ]
    }

    def __init__(self, cache_dir: str = ".market_cache", cache_ttl_hours: int = 24):
        self.cache_dir = cache_dir
        self.cache_ttl = timedelta(hours=cache_ttl_hours)
        os.makedirs(self.cache_dir, exist_ok=True)

    @staticmethod
    def compute_effective_no_reinvest_rate(nominal_ytm: float, years: int) -> float:
        """
        Converts nominal YTM into Realized Compound Annual Yield assuming coupons
        are NOT reinvested (simple interest accumulation over T years):
        r_eff = (1 + YTM * T)^(1/T) - 1
        """
        t = max(int(years), 1)
        if t == 1:
            return round(float(nominal_ytm), 6)
        total_simple_multiplier = max(1.0 + float(nominal_ytm) * t, 1e-8)
        eff_rate = (total_simple_multiplier ** (1.0 / t)) - 1.0
        return round(float(eff_rate), 6)

    @staticmethod
    def get_default_date_range(years: int = 5) -> Tuple[str, str]:
        today = date.today()
        try:
            start = today.replace(year=today.year - years)
        except ValueError:
            start = today.replace(year=today.year - years, day=28)

        return start.strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d")

    def prompt_user_selection(
        self,
        min_stocks: int = 5,
        max_stocks: int = 10,
        bond_ticker: str = "DGS5",
        bond_name: str = "US 5-Year Treasury Note (Hold-to-Maturity)"
    ) -> List[str]:
        print("\n" + "=" * 72)
        print("           CURATED MULTI-SECTOR STOCK UNIVERSE (24 BLUE-CHIPS)")
        print("=" * 72)

        index_to_ticker: Dict[str, str] = {}
        valid_tickers: set = set()
        counter = 1

        for sector, stocks in self.SECTOR_UNIVERSE.items():
            print(f"\n[{sector}]")
            for ticker, company in stocks:
                idx_str = str(counter)
                index_to_ticker[idx_str] = ticker
                valid_tickers.add(ticker)
                print(f"  {counter:>2}. {ticker:<6} - {company}")
                counter += 1

        print("\n" + "-" * 72)
        print(f"Select between {min_stocks} and {max_stocks} stocks from the list above.")
        print("You can enter numbers (e.g., 1, 7, 10, 13, 19) OR tickers (e.g., AAPL, JNJ, JPM, PG, XOM).")

        while True:
            raw_input = input(f"\nYour selection ({min_stocks}-{max_stocks} stocks): ").strip()
            if not raw_input:
                print("   [!] Selection cannot be empty.")
                continue

            tokens = [tok.strip().upper() for tok in raw_input.split(",") if tok.strip()]
            selected_tickers: List[str] = []
            invalid_tokens: List[str] = []

            for tok in tokens:
                if tok in index_to_ticker:
                    t = index_to_ticker[tok]
                    if t not in selected_tickers:
                        selected_tickers.append(t)
                elif tok in valid_tickers:
                    if tok not in selected_tickers:
                        selected_tickers.append(tok)
                else:
                    invalid_tokens.append(tok)

            if invalid_tokens:
                print(f"   [!] Unrecognized entries: {invalid_tokens}. Please choose only from the 24 listed stocks.")
                continue

            if not (min_stocks <= len(selected_tickers) <= max_stocks):
                print(f"   [!] You selected {len(selected_tickers)} stocks. Please choose between {min_stocks} and {max_stocks} distinct stocks.")
                continue

            print(f"   -> Confirmed Equity Universe ({len(selected_tickers)} stocks): {', '.join(selected_tickers)}")
            print(f"   -> Risk-Free Asset (HTM): {bond_ticker} ({bond_name})")
            print(f"   -> Market Benchmark: {self.MARKET_BENCHMARK_TICKER} ({self.MARKET_BENCHMARK_NAME})")
            return selected_tickers

    def _get_cache_path(self, prefix: str, key_str: str) -> str:
        file_hash = hashlib.md5(key_str.encode()).hexdigest()[:12]
        return os.path.join(self.cache_dir, f"{prefix}_{file_hash}.csv")

    def _is_cache_valid(self, cache_path: str) -> bool:
        if not os.path.exists(cache_path):
            return False
        file_mtime = datetime.fromtimestamp(os.path.getmtime(cache_path))
        return (datetime.now() - file_mtime) < self.cache_ttl

    @staticmethod
    def _safe_remove_file(path: str) -> None:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass

    def fetch_prices(
        self,
        tickers: List[str],
        start_date: str,
        end_date: str,
        interval: str = "1d",
        use_cache: bool = True
    ) -> pd.DataFrame:
        clean_tickers = [t.strip().upper() for t in tickers]
        key_str = f"{'_'.join(sorted(clean_tickers))}_{start_date}_{end_date}_{interval}"
        cache_path = self._get_cache_path("prices", key_str)

        if use_cache and self._is_cache_valid(cache_path):
            try:
                df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                if not df.empty and all(col in df.columns for col in clean_tickers):
                    return df[clean_tickers]
                raise ValueError("Cached price table is empty or missing expected columns.")
            except Exception:
                self._safe_remove_file(cache_path)

        raw_data = yf.download(
            tickers=clean_tickers,
            start=start_date,
            end=end_date,
            interval=interval,
            auto_adjust=True,
            progress=False
        )

        if raw_data.empty:
            raise ValueError(f"No data returned from Yahoo Finance for tickers: {clean_tickers}")

        if isinstance(raw_data.columns, pd.MultiIndex):
            prices = raw_data["Close"].copy()
        else:
            prices = raw_data[["Close"]].copy()
            prices.columns = clean_tickers

        missing_cols = [t for t in clean_tickers if t not in prices.columns]
        if missing_cols:
            raise ValueError(f"Missing data from Yahoo Finance for tickers: {missing_cols}")

        prices = prices.ffill()

        min_obs = 504 if interval == "1d" else 24
        short_history = {
            col: int(prices[col].notna().sum())
            for col in clean_tickers
            if prices[col].notna().sum() < min_obs
        }

        if short_history:
            details = ", ".join(f"{t} ({days} obs)" for t, days in short_history.items())
            raise ValueError(
                f"Insufficient historical data (minimum {min_obs} observations required): {details}. "
                "Please replace recent IPO tickers with more established stocks."
            )

        prices = prices.dropna()
        if prices.empty:
            raise ValueError("Price dataset became empty after cleaning missing values.")

        prices = prices[clean_tickers]
        prices.to_csv(cache_path)
        return prices

    def fetch_fred_treasury_yield(
        self,
        bond_ticker: str,
        target_index: pd.DatetimeIndex,
        use_cache: bool = True,
        timeout_sec: int = 25,
        fallback_rf: Optional[float] = None
    ) -> pd.Series:
        """
        Fetches historical US Treasury Constant Maturity yield (%) from FRED CSV endpoint
        restricted to the required date window (cosd/coed) for fast, reliable downloads.
        """
        clean_bond = bond_ticker.strip().upper()
        query_start = (target_index.min() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        query_end = (target_index.max() + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        cache_path = self._get_cache_path("fred", f"{clean_bond}_{query_start}_{query_end}")
        raw_df: Optional[pd.DataFrame] = None

        if use_cache and self._is_cache_valid(cache_path):
            try:
                cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                if clean_bond not in cached.columns or cached[clean_bond].dropna().empty:
                    raise ValueError("Invalid FRED cache schema.")
                raw_df = cached
            except Exception:
                self._safe_remove_file(cache_path)
                raw_df = None

        if raw_df is None:
            url = (
                f"https://fred.stlouisfed.org/graph/fredgraph.csv"
                f"?id={clean_bond}&cosd={query_start}&coed={query_end}"
            )
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/124.0.0.0 Safari/537.36"
                        ),
                        "Accept": "text/csv,text/plain,*/*",
                        "Accept-Language": "en-US,en;q=0.9",
                    }
                )
                with urllib.request.urlopen(req, timeout=timeout_sec) as response:
                    csv_text = response.read().decode("utf-8")

                parsed_df = pd.read_csv(io.StringIO(csv_text), index_col=0, parse_dates=True)
                parsed_df.columns = [clean_bond]
                parsed_df[clean_bond] = pd.to_numeric(parsed_df[clean_bond], errors="coerce") / 100.0

                if parsed_df[clean_bond].dropna().empty:
                    raise ValueError(f"FRED returned empty/invalid series for {clean_bond}.")

                parsed_df.to_csv(cache_path)
                raw_df = parsed_df

            except Exception:
                if os.path.exists(cache_path):
                    try:
                        stale = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                        if clean_bond in stale.columns and not stale[clean_bond].dropna().empty:
                            raw_df = stale
                        else:
                            self._safe_remove_file(cache_path)
                    except Exception:
                        self._safe_remove_file(cache_path)

                if raw_df is None:
                    eff_rf = (
                        float(fallback_rf)
                        if fallback_rf is not None
                        else self.DEFAULT_TREASURY_YIELDS.get(clean_bond, 0.0425)
                    )
                    raw_df = pd.DataFrame({clean_bond: eff_rf}, index=target_index)

        buffer_start = target_index.min() - pd.Timedelta(days=14)
        padded_index = pd.date_range(start=buffer_start, end=target_index.max(), freq="D")

        yield_series = raw_df[clean_bond].sort_index()
        aligned_yields = (
            yield_series
            .reindex(yield_series.index.union(padded_index))
            .ffill()
            .reindex(target_index)
        )

        if aligned_yields.isna().any():
            eff_rf = (
                float(fallback_rf)
                if fallback_rf is not None
                else self.DEFAULT_TREASURY_YIELDS.get(clean_bond, 0.0425)
            )
            aligned_yields = aligned_yields.fillna(eff_rf)

        return aligned_yields

    @staticmethod
    def compute_capm_regression(
        eq_returns: pd.DataFrame,
        market_returns: pd.Series,
        bond_returns: pd.Series,
        periods_per_year: int
    ) -> pd.DataFrame:
        mkt_excess = market_returns - bond_returns
        mkt_var = float(mkt_excess.var())

        rows = []
        for ticker in eq_returns.columns:
            stock_excess = eq_returns[ticker] - bond_returns
            cov_im = float(stock_excess.cov(mkt_excess))

            beta = cov_im / mkt_var if mkt_var > 1e-12 else 0.0
            alpha_periodic = float(stock_excess.mean() - beta * mkt_excess.mean())
            alpha_annual = alpha_periodic * periods_per_year

            corr = float(stock_excess.corr(mkt_excess))
            r_squared = corr ** 2

            rows.append({
                "Ticker": ticker,
                "Beta (Slope)": round(beta, 4),
                "Alpha (Intercept)": round(alpha_annual, 6),
                "R_Squared": round(r_squared, 4)
            })

        return pd.DataFrame(rows).set_index("Ticker")

    def prepare_market_data(
        self,
        equity_tickers: List[str],
        bond_ticker: str = "DGS5",
        bond_name: str = "US 5-Year Treasury Note (Hold-to-Maturity)",
        lockup_years: int = 5,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        frequency: str = "daily",
        risk_free_rate: Optional[float] = None,
        use_cache: bool = True
    ) -> MarketDataBundle:
        freq_map = {
            "daily": ("1d", 252),
            "monthly": ("1mo", 12)
        }
        if frequency not in freq_map:
            raise ValueError("Invalid frequency. Choose 'daily' or 'monthly'.")

        default_start, default_end = self.get_default_date_range(years=5)
        effective_start = start_date if start_date is not None else default_start
        effective_end = end_date if end_date is not None else default_end

        interval, periods_per_year = freq_map[frequency]

        eq_cols = list(dict.fromkeys([t.strip().upper() for t in equity_tickers]))
        yf_tickers = eq_cols + [self.MARKET_BENCHMARK_TICKER]

        prices = self.fetch_prices(
            yf_tickers,
            effective_start,
            effective_end,
            interval=interval,
            use_cache=use_cache
        )

        returns = prices.pct_change().dropna()

        eq_prices = prices[eq_cols]
        eq_returns = returns[eq_cols]
        mkt_ret = returns[self.MARKET_BENCHMARK_TICKER]

        mean_returns = eq_returns.mean() * periods_per_year
        volatilities = eq_returns.std() * np.sqrt(periods_per_year)
        cov_matrix = eq_returns.cov() * periods_per_year
        corr_matrix = eq_returns.corr()

        bond_yields = self.fetch_fred_treasury_yield(
            bond_ticker=bond_ticker,
            target_index=returns.index,
            use_cache=use_cache,
            fallback_rf=risk_free_rate
        )
        # Simple periodic accrual without coupon reinvestment
        bond_ret = bond_yields.shift(1).fillna(bond_yields.iloc[0]) / periods_per_year

        # Nominal YTM vs. Effective Annualized Yield without coupon reinvestment
        current_nominal_ytm = float(risk_free_rate) if risk_free_rate is not None else round(float(bond_yields.iloc[-1]), 6)
        effective_rf = self.compute_effective_no_reinvest_rate(current_nominal_ytm, lockup_years)

        bond_stats = {
            "ticker": bond_ticker,
            "name": bond_name,
            "nominal_ytm": round(current_nominal_ytm, 6),
            "annual_return": effective_rf,
            "annual_volatility": 0.0
        }

        mkt_ann_ret = float(mkt_ret.mean() * periods_per_year)
        mkt_ann_vol = float(mkt_ret.std() * np.sqrt(periods_per_year))

        market_stats = {
            "ticker": self.MARKET_BENCHMARK_TICKER,
            "name": self.MARKET_BENCHMARK_NAME,
            "annual_return": round(mkt_ann_ret, 6),
            "annual_volatility": round(mkt_ann_vol, 6)
        }

        capm_metrics = self.compute_capm_regression(
            eq_returns=eq_returns,
            market_returns=mkt_ret,
            bond_returns=bond_ret,
            periods_per_year=periods_per_year
        )

        return MarketDataBundle(
            tickers=eq_cols,
            prices=eq_prices,
            returns=eq_returns,
            mean_returns=mean_returns,
            volatilities=volatilities,
            cov_matrix=cov_matrix,
            corr_matrix=corr_matrix,
            risk_free_rate=effective_rf,
            nominal_ytm=round(current_nominal_ytm, 6),
            lockup_years=lockup_years,
            bond_ticker=bond_ticker,
            bond_name=bond_name,
            bond_yields=bond_yields,
            bond_returns=bond_ret,
            bond_stats=bond_stats,
            market_ticker=self.MARKET_BENCHMARK_TICKER,
            market_returns=mkt_ret,
            market_stats=market_stats,
            capm_metrics=capm_metrics,
            periods_per_year=periods_per_year
        )
