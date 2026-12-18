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
    nominal_ytm: float                 # Raw locked-in nominal YTM from FRED CSV / Live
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
    fred_fallback_notice: Optional[str] = None


class MarketDataLoader:
    """
    Stage 2: Curated Multi-Sector Asset Universe, Data Ingestion (Yahoo Finance for Equities/SPY
    + Local/Repo Federal Reserve FRED Dataset with fast incremental live tail update),
    Local Caching, and Single-Index CAPM Regression.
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
        ("NVDA", "NVIDIA Corp."),
        ("AVGO", "Broadcom Inc."),
        ("MU", "Micron Technology, Inc."),
        ("AMD", "Advanced Micro Devices, Inc."),
        ("CSCO", "Cisco Systems, Inc."),
        ("PLTR", "Palantir Technologies Inc."),
        ("PANW", "Palo Alto Networks, Inc."),
        ("ORCL", "Oracle Corp."),
        ("INTC", "Intel Corp."),
        ("IBM", "International Business Machines Corp."),
        ("TXN", "Texas Instruments Inc."),
        ("AMAT", "Applied Materials, Inc."),
        ("ANET", "Arista Networks, Inc."),
        ("CRWD", "CrowdStrike Holdings, Inc."),
        ("LRCX", "Lam Research Corp."),
        ("ADBE", "Adobe Inc."),
        ("ACN", "Accenture plc"),
        ("ADI", "Analog Devices, Inc."),
        ("APH", "Amphenol Corp."),
        ("AKAM", "Akamai Technologies, Inc."),
        ("KLAC", "KLA Corp."),
        ("SNPS", "Synopsys, Inc."),
        ("CDNS", "Cadence Design Systems, Inc."),
        ("CRM", "Salesforce, Inc."),
        ("NOW", "ServiceNow, Inc."),
        ("FTNT", "Fortinet, Inc."),
        ("MCHP", "Microchip Technology Inc."),
        ("NXPI", "NXP Semiconductors N.V."),
    ],
    "Communication Services": [
        ("GOOGL", "Alphabet Inc."),
        ("META", "Meta Platforms, Inc."),
        ("DIS", "Walt Disney Co."),
        ("NFLX", "Netflix, Inc."),
        ("CMCSA", "Comcast Corp."),
        ("VZ", "Verizon Communications Inc."),
        ("T", "AT&T Inc."),
        ("TMUS", "T-Mobile US, Inc."),
        ("CHTR", "Charter Communications, Inc."),
        ("TTWO", "Take-Two Interactive Software, Inc."),
        ("OMC", "Omnicom Group Inc."),
        ("FOXA", "Fox Corp. Class A"),
        ("FOX", "Fox Corp. Class B"),
        ("NWSA", "News Corp. Class A"),
        ("NWS", "News Corp. Class B"),
        ("LYV", "Live Nation Entertainment, Inc."),
        ("MTCH", "Match Group, Inc."),
    ],
    "Healthcare": [
        ("JNJ", "Johnson & Johnson"),
        ("UNH", "UnitedHealth Group Inc."),
        ("PFE", "Pfizer Inc."),
        ("LLY", "Eli Lilly and Co."),
        ("ABBV", "AbbVie Inc."),
        ("MRK", "Merck & Co., Inc."),
        ("AMGN", "Amgen Inc."),
        ("TMO", "Thermo Fisher Scientific Inc."),
        ("ABT", "Abbott Laboratories"),
        ("A", "Agilent Technologies, Inc."),
        ("ALGN", "Align Technology, Inc."),
        ("GILD", "Gilead Sciences, Inc."),
        ("ISRG", "Intuitive Surgical, Inc."),
        ("VRTX", "Vertex Pharmaceuticals Inc."),
        ("REGN", "Regeneron Pharmaceuticals, Inc."),
        ("MDT", "Medtronic plc"),
        ("SYK", "Stryker Corp."),
        ("BSX", "Boston Scientific Corp."),
        ("BDX", "Becton, Dickinson and Co."),
        ("CI", "The Cigna Group"),
        ("ELV", "Elevance Health, Inc."),
        ("CVS", "CVS Health Corp."),
        ("HCA", "HCA Healthcare, Inc."),
        ("DHR", "Danaher Corp."),
        ("BMY", "Bristol-Myers Squibb Co."),
    ],
    "Financials": [
        ("JPM", "JPMorgan Chase & Co."),
        ("V", "Visa Inc."),
        ("BRK-B", "Berkshire Hathaway Inc."),
        ("MA", "Mastercard Inc."),
        ("BAC", "Bank of America Corp."),
        ("MS", "Morgan Stanley"),
        ("GS", "Goldman Sachs Group, Inc."),
        ("AFL", "Aflac Inc."),
        ("ALL", "The Allstate Corp."),
        ("AXP", "American Express Co."),
        ("AIG", "American International Group, Inc."),
        ("AMP", "Ameriprise Financial, Inc."),
        ("AON", "Aon plc"),
        ("APO", "Apollo Global Management, Inc."),
        ("ACGL", "Arch Capital Group Ltd."),
        ("AJG", "Arthur J. Gallagher & Co."),
        ("WFC", "Wells Fargo & Co."),
        ("C", "Citigroup Inc."),
        ("BLK", "BlackRock, Inc."),
        ("SCHW", "Charles Schwab Corp."),
        ("CB", "Chubb Ltd."),
        ("PGR", "Progressive Corp."),
        ("TRV", "Travelers Companies, Inc."),
        ("CME", "CME Group Inc."),
        ("ICE", "Intercontinental Exchange, Inc."),
        ("SPGI", "S&P Global Inc."),
        ("MCO", "Moody's Corp."),
        ("COF", "Capital One Financial Corp."),
    ],
    "Consumer Staples": [
        ("PG", "Procter & Gamble Co."),
        ("KO", "Coca-Cola Co."),
        ("WMT", "Walmart Inc."),
        ("COST", "Costco Wholesale Corp."),
        ("PM", "Philip Morris International Inc."),
        ("MO", "Altria Group, Inc."),
        ("PEP", "PepsiCo, Inc."),
        ("CL", "Colgate-Palmolive Co."),
        ("KMB", "Kimberly-Clark Corp."),
        ("MDLZ", "Mondelez International, Inc."),
        ("GIS", "General Mills, Inc."),
        ("KHC", "Kraft Heinz Co."),
        ("SYY", "Sysco Corp."),
        ("KR", "Kroger Co."),
        ("TGT", "Target Corp."),
        ("STZ", "Constellation Brands, Inc."),
        ("HSY", "Hershey Co."),
        ("CAG", "Conagra Brands, Inc."),
        ("CPB", "Campbell Soup Co."),
    ],
    "Consumer Discretionary": [
        ("AMZN", "Amazon.com, Inc."),
        ("HD", "Home Depot, Inc."),
        ("MCD", "McDonald's Corp."),
        ("TSLA", "Tesla, Inc."),
        ("ABNB", "Airbnb, Inc."),
        ("APTV", "Aptiv PLC"),
        ("AZO", "AutoZone, Inc."),
        ("BBY", "Best Buy Co., Inc."),
        ("BKNG", "Booking Holdings Inc."),
        ("CZR", "Caesars Entertainment, Inc."),
        ("KMX", "CarMax, Inc."),
        ("CCL", "Carnival Corp."),
        ("CMG", "Chipotle Mexican Grill, Inc."),
        ("DRI", "Darden Restaurants, Inc."),
        ("DECK", "Deckers Outdoor Corp."),
        ("DPZ", "Domino's Pizza, Inc."),
        ("DASH", "DoorDash, Inc."),
        ("DHI", "D.R. Horton, Inc."),
        ("EBAY", "eBay Inc."),
        ("EXPE", "Expedia Group, Inc."),
        ("F", "Ford Motor Co."),
        ("GRMN", "Garmin Ltd."),
        ("GM", "General Motors Co."),
        ("GPC", "Genuine Parts Co."),
        ("HAS", "Hasbro, Inc."),
        ("HLT", "Hilton Worldwide Holdings Inc."),
        ("LOW", "Lowe's Companies, Inc."),
        ("LULU", "Lululemon Athletica Inc."),
        ("MAR", "Marriott International, Inc."),
        ("NKE", "NIKE, Inc."),
        ("ORLY", "O'Reilly Automotive, Inc."),
        ("ROST", "Ross Stores, Inc."),
        ("SBUX", "Starbucks Corp."),
        ("TJX", "TJX Companies, Inc."),
        ("RCL", "Royal Caribbean Group"),
    ],
    "Energy & Materials": [
        ("XOM", "Exxon Mobil Corp."),
        ("CVX", "Chevron Corp."),
        ("LIN", "Linde plc"),
        ("APD", "Air Products and Chemicals, Inc."),
        ("ALB", "Albemarle Corp."),
        ("AMCR", "Amcor plc"),
        ("APA", "APA Corp."),
        ("COP", "ConocoPhillips"),
        ("SLB", "SLB"),
        ("EOG", "EOG Resources, Inc."),
        ("MPC", "Marathon Petroleum Corp."),
        ("PSX", "Phillips 66"),
        ("VLO", "Valero Energy Corp."),
        ("OXY", "Occidental Petroleum Corp."),
        ("HAL", "Halliburton Co."),
        ("BKR", "Baker Hughes Co."),
        ("FCX", "Freeport-McMoRan Inc."),
        ("NEM", "Newmont Corp."),
        ("NUE", "Nucor Corp."),
        ("SHW", "Sherwin-Williams Co."),
        ("ECL", "Ecolab Inc."),
        ("DD", "DuPont de Nemours, Inc."),
        ("DOW", "Dow Inc."),
        ("PPG", "PPG Industries, Inc."),
        ("IFF", "International Flavors & Fragrances Inc."),
    ],
    "Industrials & Utilities": [
        ("CAT", "Caterpillar Inc."),
        ("HON", "Honeywell International Inc."),
        ("NEE", "NextEra Energy, Inc."),
        ("MMM", "3M Co."),
        ("AOS", "A. O. Smith Corp."),
        ("ALLE", "Allegion plc"),
        ("LNT", "Alliant Energy Corp."),
        ("AEE", "Ameren Corp."),
        ("AEP", "American Electric Power Co., Inc."),
        ("AWK", "American Water Works Co., Inc."),
        ("AME", "AMETEK, Inc."),
        ("GE", "GE Aerospace"),
        ("RTX", "RTX Corp."),
        ("ADP", "Automatic Data Processing, Inc."),
        ("AXON", "Axon Enterprise, Inc."),
        ("BA", "Boeing Co."),
        ("DE", "Deere & Co."),
        ("UNP", "Union Pacific Corp."),
        ("UPS", "United Parcel Service, Inc."),
        ("FDX", "FedEx Corp."),
        ("ETN", "Eaton Corp. plc"),
        ("EMR", "Emerson Electric Co."),
        ("ITW", "Illinois Tool Works Inc."),
        ("PH", "Parker-Hannifin Corp."),
        ("DUK", "Duke Energy Corp."),
        ("SO", "Southern Co."),
        ("D", "Dominion Energy, Inc."),
        ("SRE", "Sempra"),
        ("EXC", "Exelon Corp."),
        ("PEG", "Public Service Enterprise Group Inc."),
    ],
}

    def __init__(
        self,
        cache_dir: str = ".market_cache",
        cache_ttl_hours: int = 24,
        fred_csv_filename: str = "fred_treasury_yields.csv",
    ):
        self.cache_dir = cache_dir
        self.cache_ttl = timedelta(hours=cache_ttl_hours)
        self.fred_csv_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), fred_csv_filename
        )
        os.makedirs(self.cache_dir, exist_ok=True)

    @staticmethod
    def compute_effective_no_reinvest_rate(nominal_ytm: float, years: int) -> float:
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

    def _fetch_fred_tail(self, clean_bond: str, tail_start: str, tail_end: str, timeout_sec: int = 5) -> Optional[pd.Series]:
        """
        Γρήγορο live check στο FRED μόνο για τις τελευταίες ημέρες μετά την ημερομηνία του στατικού CSV.
        Αν αποτύχει ή κάνει timeout, επιστρέφει None χωρίς σφάλμα.
        """
        url = (
            f"https://fred.stlouisfed.org/graph/fredgraph.csv"
            f"?id={clean_bond}&cosd={tail_start}&coed={tail_end}"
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
                }
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as response:
                csv_text = response.read().decode("utf-8")

            parsed_df = pd.read_csv(io.StringIO(csv_text), index_col=0, parse_dates=True)
            parsed_df.columns = [clean_bond]
            s = pd.to_numeric(parsed_df[clean_bond], errors="coerce").dropna().sort_index()
            if s.empty:
                return None
            if s.median() > 1.0:
                s = s / 100.0
            return s
        except Exception:
            return None

    def fetch_fred_treasury_yield(
        self,
        bond_ticker: str,
        target_index: pd.DatetimeIndex,
        use_cache: bool = True,
        fallback_rf: Optional[float] = None
    ) -> Tuple[pd.Series, Optional[str]]:
        """
        1. Διαβάζει πρώτα το στατικό 'fred_treasury_yields.csv' (2000–σήμερα).
        2. Αν λείπουν νεότερες ημέρες μέχρι το target_index.max(), κάνει ένα γρήγορο
           προαιρετικό check στο FRED (timeout 5s) για να συμπληρώσει την ουρά (tail).
           Αν το FRED δεν απαντήσει, κρατάει απλώς την τελευταία τιμή του CSV μέσω ffill().
        """
        clean_bond = bond_ticker.strip().upper()
        notice_msg: Optional[str] = None
        yield_series: Optional[pd.Series] = None

        # Βήμα 1: Ανάγνωση από το fred_treasury_yields.csv
        if os.path.exists(self.fred_csv_path):
            try:
                fred_df = pd.read_csv(self.fred_csv_path, index_col=0, parse_dates=True)
                fred_df.columns = [c.strip().upper() for c in fred_df.columns]
                if clean_bond in fred_df.columns:
                    s = pd.to_numeric(fred_df[clean_bond], errors="coerce").dropna().sort_index()
                    if not s.empty:
                        if s.median() > 1.0:
                            s = s / 100.0
                        yield_series = s
            except Exception:
                yield_series = None

        # Βήμα 2: Προαιρετικό live check μόνο για τις νεότερες ημέρες μετά το τέλος του CSV
        if yield_series is not None and target_index.max() > yield_series.index.max():
            tail_start = (yield_series.index.max() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
            tail_end = (target_index.max() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
            tail_cache_path = self._get_cache_path("fred_tail", f"{clean_bond}_{tail_start}_{tail_end}")

            tail_series: Optional[pd.Series] = None
            if use_cache and self._is_cache_valid(tail_cache_path):
                try:
                    cached_tail = pd.read_csv(tail_cache_path, index_col=0, parse_dates=True)
                    if clean_bond in cached_tail.columns:
                        tail_series = pd.to_numeric(cached_tail[clean_bond], errors="coerce").dropna()
                except Exception:
                    self._safe_remove_file(tail_cache_path)

            if tail_series is None:
                tail_series = self._fetch_fred_tail(clean_bond, tail_start, tail_end, timeout_sec=5)
                if tail_series is not None and not tail_series.empty:
                    tail_series.to_frame(name=clean_bond).to_csv(tail_cache_path)

            if tail_series is not None and not tail_series.empty:
                yield_series = pd.concat([yield_series, tail_series])
                yield_series = yield_series[~yield_series.index.duplicated(keep="last")].sort_index()

        # Έσχατο fallback μόνο αν λείπει τελείως το fred_treasury_yields.csv
        if yield_series is None:
            eff_rf = (
                float(fallback_rf)
                if fallback_rf is not None
                else self.DEFAULT_TREASURY_YIELDS.get(clean_bond, 0.0425)
            )
            aligned_yields = pd.Series(eff_rf, index=target_index, dtype=float)
            notice_msg = (
                f"⚠️ Δεν βρέθηκε το αρχείο '{os.path.basename(self.fred_csv_path)}' για το {clean_bond}. "
                f"Χρησιμοποιείται η προεπιλεγμένη (default) απόδοση {eff_rf:.2%}."
            )
            return aligned_yields, notice_msg

        buffer_start = target_index.min() - pd.Timedelta(days=14)
        padded_index = pd.date_range(start=buffer_start, end=target_index.max(), freq="D")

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
                else float(yield_series.iloc[0])
            )
            aligned_yields = aligned_yields.fillna(eff_rf)

        return aligned_yields, notice_msg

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

        bond_yields, fred_notice = self.fetch_fred_treasury_yield(
            bond_ticker=bond_ticker,
            target_index=returns.index,
            use_cache=use_cache,
            fallback_rf=risk_free_rate
        )
        bond_ret = bond_yields.shift(1).fillna(bond_yields.iloc[0]) / periods_per_year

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
            mean_returns=eq_returns.mean() * periods_per_year,
            volatilities=eq_returns.std() * np.sqrt(periods_per_year),
            cov_matrix=eq_returns.cov() * periods_per_year,
            corr_matrix=eq_returns.corr(),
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
            periods_per_year=periods_per_year,
            fred_fallback_notice=fred_notice
        )
