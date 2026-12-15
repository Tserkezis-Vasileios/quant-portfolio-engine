from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


HORIZON_TO_BOND_MAP: Dict[int, Tuple[int, str, str]] = {
    1: (1, "DGS1", "US 1-Year Treasury Bill (Hold-to-Maturity)"),
    3: (2, "DGS2", "US 2-Year Treasury Note (Hold-to-Maturity)"),
    5: (5, "DGS5", "US 5-Year Treasury Note (Hold-to-Maturity)"),
    7: (7, "DGS7", "US 7-Year Treasury Note (Hold-to-Maturity)"),
    9: (10, "DGS10", "US 10-Year Treasury Note (Hold-to-Maturity)"),
}

Question = Tuple[str, float, List[str]]


@dataclass
class InvestorProfileResult:
    investor_name: str
    lockup_years: int
    bond_ticker: str
    bond_name: str
    capacity_weighted_score: float
    willingness_weighted_score: float
    capacity_risk_tolerance: float
    willingness_risk_tolerance: float
    final_risk_tolerance: float
    limiting_factor: str
    profile_category: str
    w_ra: float  # Target allocation to Risky Assets (Equities)
    w_rf: float  # Target allocation to Risk-Free Asset (US Treasury HTM)
    behavioral_alert: str


class InvestorProfiler:
    """
    Stage 1: MiFID II & ESMA-aligned Suitability Assessment separated into 3 UI Pillars:
    - Pillar 1 (Financial Situation & Ability to Bear Losses): Q1–Q4 -> CAPACITY_QUESTIONS[0..3] (sum = 1.00)
    - Pillar 2 (Investment Objectives, Horizon & Risk Tolerance): Q5–Q9 -> WILLINGNESS_QUESTIONS[0..4] (sum = 1.00)
    - Pillar 3 (Knowledge & Experience - ESMA Non-Offsetting Cap): Q10–Q12 -> CAPACITY_QUESTIONS[4..6] (sum = 1.00)
    """

    CAPACITY_QUESTIONS: List[Question] = [
        # --- PILLAR 1: FINANCIAL SITUATION & ABILITY TO BEAR LOSSES (idx 0..3, sum = 1.00) ---
        (
            "1. How stable and sufficient is your regular annual income relative to fixed obligations (housing, debt, dependents)?",
            0.30,
            [
                "1 - Unstable or low income (<$50,000); fixed obligations consume nearly all cash flow",
                "3 - Modest regular income ($50,000–$75,000); tight monthly surplus after obligations",
                "5 - Stable income ($75,000–$150,000); consistent moderate savings surplus",
                "7 - Strong income ($150,000–$300,000); high savings capacity and low debt burden",
                "9 - Very high income (>$300,000); fixed obligations represent a minimal fraction",
            ],
        ),
        (
            "2. What is your total net worth across liquid emergency cash, marketable securities, and real estate?",
            0.25,
            [
                "1 - Under $50,000 total (under $10,000 in liquid emergency cash)",
                "3 - $50,000–$125,000 total ($10,000–$25,000 liquid cash reserve)",
                "5 - $125,000–$250,000 total ($25,000–$50,000 liquid cash plus modest investments)",
                "7 - $250,000–$750,000 total ($50,000+ liquid cash, diversified assets/home equity)",
                "9 - Over $750,000 total ($150,000+ liquid cash and substantial investment assets)",
            ],
        ),
        (
            "3. How much do you rely on this portfolio to fund ongoing living expenses or scheduled cash outflows?",
            0.25,
            [
                "1 - Heavily — I depend on regular withdrawals for essential living expenses",
                "3 - Significantly — It covers a meaningful portion of recurring expenses",
                "5 - Partially — Occasional withdrawals may be needed to supplement income",
                "7 - Minimally — Only for discretionary/non-essential expenses if needed",
                "9 - Not at all — Living expenses and emergencies are fully covered externally",
            ],
        ),
        (
            "4. What is the maximum temporary drawdown on a $50,000 portfolio your finances can absorb without forcing liquidation?",
            0.20,
            [
                "1 - $0 to $1,000 (0% to -2%) — Any meaningful drop impairs near-term obligations",
                "3 - Up to $2,500 (-5%) — Minor buffer before financial strain",
                "5 - Up to $5,000 (-10%) — Moderate cushion against typical equity corrections",
                "7 - Up to $7,500 (-15%) — Solid financial buffer during market downturns",
                "9 - $10,000 or more (-20%+) — Full capacity to withstand equity bear markets",
            ],
        ),
        # --- PILLAR 3: KNOWLEDGE & EXPERIENCE (idx 4..6, sum = 1.00) ---
        (
            "10. What is your prior transaction history and familiarity with equities, ETFs, and government bonds?",
            0.35,
            [
                "1 - Beginner — No prior market trades; non-finance background",
                "3 - Basic — Occasional ETF/bond purchases (1–5 trades/year under $25,000)",
                "5 - Moderate — Regular diversified equity/bond investing over the past 2–3 years",
                "7 - Experienced — Active portfolio management (6–20 trades/year) across stocks and bonds",
                "9 - Advanced — Extensive multi-asset experience (20+ trades/year) or finance degree/professional background",
            ],
        ),
        (
            "11. How well do you understand that while a US Treasury held to maturity returns par value, selling early exposes you to interest-rate price risk?",
            0.35,
            [
                "1 - Not at all — I assume a Treasury bond's market value never fluctuates",
                "3 - Limited — I know prices move slightly, but not how interest rates affect them",
                "5 - Basic — I know rising yields lower bond prices before maturity, though unsure of magnitude",
                "7 - Good — I understand duration and that principal safety requires holding to maturity",
                "9 - Complete — I fully understand yield-price inverse dynamics and Hold-to-Maturity mechanics",
            ],
        ),
        (
            "12. How well do you understand single-stock concentration risk vs. diversification against a market benchmark (SPY)?",
            0.30,
            [
                "1 - Not at all — Unfamiliar with diversification, beta, or single-stock volatility",
                "3 - Basic — Know diversification helps, but unfamiliar with position-size caps",
                "5 - Moderate — Understand that concentrating in few stocks increases idiosyncratic risk",
                "7 - Good — Understand Markowitz diversification, covariance, and beta relative to SPY",
                "9 - Complete — Thoroughly understand Mean-Variance optimization and concentration bounds (w_max)",
            ],
        ),
    ]

    # --- PILLAR 2: INVESTMENT OBJECTIVES, HORIZON & RISK TOLERANCE (idx 0..4, sum = 1.00) ---
    WILLINGNESS_QUESTIONS: List[Question] = [
        (
            "5. How long can this capital remain fully committed without early withdrawal (matching your Hold-to-Maturity US Treasury horizon, no coupon reinvestment)?",
            0.25,
            [
                "1 - 1 year (Up to 12 months)     -> US 1-Year Treasury Bill [FRED: DGS1]",
                "3 - 2 years (2–3 years)          -> US 2-Year Treasury Note [FRED: DGS2]",
                "5 - 5 years (4–5 years)          -> US 5-Year Treasury Note [FRED: DGS5]",
                "7 - 7 years (6–8 years)          -> US 7-Year Treasury Note [FRED: DGS7]",
                "9 - 10 years (9–10+ years)       -> US 10-Year Treasury Note [FRED: DGS10]",
            ],
        ),
        (
            "6. What is your primary objective for combining US Treasuries with a customized 5–10 stock portfolio?",
            0.15,
            [
                "1 - Strict capital preservation — Protect principal above all else",
                "3 - Defensive stability — Preserve capital with a small equity sleeve for modest growth",
                "5 - Balanced wealth building — Blend Treasury certainty with diversified equity appreciation",
                "7 - Long-term capital growth — Use equities as the primary engine with a modest Treasury buffer",
                "9 - Maximum capital appreciation — Maximize equity exposure along the Capital Allocation Line",
            ],
        ),
        (
            "7. Suppose your portfolio's equity sleeve drops -15% during a broader S&P 500 (SPY) sell-off while your Treasury allocation holds steady. How would you react?",
            0.25,
            [
                "1 - Liquidate the entire portfolio immediately to prevent any further loss",
                "3 - Sell most of the equity sleeve and shift almost entirely into cash/Treasuries",
                "5 - Trim part of the equity exposure to reduce short-term portfolio volatility",
                "7 - Stay invested and allow the target allocation to ride out the downturn",
                "9 - Stay fully invested without hesitation, viewing the dip as normal market noise",
            ],
        ),
        (
            "8. When optimizing your risky equity portfolio (5–10 stocks), which risk-return trade-off aligns best with your comfort level?",
            0.20,
            [
                "1 - Minimum Variance priority — Prioritize the lowest possible volatility, even with modest returns",
                "3 - Defensive tilt — Strongly favor stability over upside return potential",
                "5 - Balanced Mean-Variance — Seek a middle ground between volatility control and growth",
                "7 - Sharpe Ratio efficiency — Accept noticeable swings to maximize risk-adjusted return",
                "9 - Aggressive Sharpe / Growth — Accept wide portfolio swings to pursue maximum expected return",
            ],
        ),
        (
            "9. Which type of investment risk concerns you more over your investment horizon?",
            0.15,
            [
                "1 - Any short-term drop below my initial invested capital is unacceptable",
                "3 - Temporary annual losses worry me much more than inflation erosion",
                "5 - Prolonged multi-year drawdowns and inflation concern me roughly equally",
                "7 - Failing to outpace US inflation over time concerns me more than short-term dips",
                "9 - Losing real purchasing power by being overly conservative is my primary concern",
            ],
        ),
    ]

    def get_ui_sections(self) -> List[Dict[str, Any]]:
        """
        Returns the 12 questions separated into the 3 MiFID II / ESMA Pillars
        so the UI can render 3 distinct tabs/steps/cards and map answers back
        to capacity_answers (len 7) and willingness_answers (len 5).
        """
        return [
            {
                "id": "pillar_1_financial_situation",
                "title": "Pillar 1: Financial Situation & Ability to Bear Losses",
                "subtitle": "Income stability, net worth, liquidity needs, and objective loss buffer (Questions 1–4)",
                "target_list": "capacity_answers",
                "start_index": 0,
                "questions": self.CAPACITY_QUESTIONS[:4],
            },
            {
                "id": "pillar_2_objectives_risk_tolerance",
                "title": "Pillar 2: Investment Objectives, Horizon & Risk Tolerance",
                "subtitle": "Commitment horizon (Treasury maturity match), goals, and drawdown comfort (Questions 5–9)",
                "target_list": "willingness_answers",
                "start_index": 0,
                "questions": self.WILLINGNESS_QUESTIONS,
            },
            {
                "id": "pillar_3_knowledge_experience",
                "title": "Pillar 3: Knowledge & Experience",
                "subtitle": "Familiarity with equities, US Treasuries (HTM), and concentration risk (Questions 10–12)",
                "target_list": "capacity_answers",
                "start_index": 4,
                "questions": self.CAPACITY_QUESTIONS[4:],
            },
        ]

    @staticmethod
    def _ask_score(prompt_text: str, options: List[str]) -> float:
        print(f"\n{prompt_text}")
        for option in options:
            print(f"   {option}")

        while True:
            raw = input("   Enter score (1 to 9): ").strip()
            try:
                value = float(raw)
                if 1.0 <= value <= 9.0:
                    return value
                print("   [!] Please enter a number between 1 and 9.")
            except ValueError:
                print("   [!] Invalid input. Enter a numeric score (1–9).")

    @staticmethod
    def _map_horizon_to_bond(horizon_score: float) -> Tuple[int, str, str]:
        """Maps Investment Horizon score (1..9) to nearest US Treasury maturity."""
        nearest_anchor = min(HORIZON_TO_BOND_MAP.keys(), key=lambda k: abs(k - horizon_score))
        return HORIZON_TO_BOND_MAP[nearest_anchor]

    @staticmethod
    def _knowledge_cap(knowledge_score: float) -> float:
        """
        ESMA Non-Offsetting Rule: Low knowledge & experience cannot be offset by high wealth
        or high risk appetite; caps maximum risky-asset allocation (w_ra).
        """
        if knowledge_score < 3.0:
            return 0.35
        if knowledge_score < 5.5:
            return 0.65
        return 0.95

    @staticmethod
    def _detect_contradictions(
        capacity_answers: List[float],
        willingness_answers: List[float],
    ) -> List[str]:
        """ESMA Inconsistency Checks across logically linked answers."""
        flags: List[str] = []
        # Check 1: Long horizon (Q5 >= 7) vs. heavy reliance on capital for living expenses (Q3 <= 3)
        if willingness_answers[0] >= 7.0 and capacity_answers[2] <= 3.0:
            flags.append(
                "Horizon vs. Liquidity conflict: Long lock-up horizon declared alongside heavy reliance on capital for living expenses."
            )
        # Check 2: Very low objective drawdown capacity (Q4 <= 3) vs. staying calm in a -15% drop (Q7 >= 7)
        if capacity_answers[3] <= 3.0 and willingness_answers[2] >= 7.0:
            flags.append(
                "Loss Capacity vs. Reaction conflict: Low financial loss buffer declared, yet high tolerance claimed for a -15% drawdown."
            )
        # Check 3: Maximum capital appreciation goal (Q6 >= 7) vs. Minimum Variance preference (Q8 <= 3)
        if willingness_answers[1] >= 7.0 and willingness_answers[3] <= 3.0:
            flags.append(
                "Objective vs. Volatility conflict: Aggressive capital growth goal conflicts with preference for minimum volatility."
            )
        return flags

    @staticmethod
    def _classify_profile(final_tol: float, bond_name: str) -> Tuple[str, str]:
        if final_tol < 0.20:
            return (
                "Highly Conservative (Highly Risk-Averse)",
                f"Prioritize capital preservation; heavy allocation to {bond_name} and strict single-stock caps.",
            )
        if final_tol < 0.40:
            return (
                "Conservative (Risk-Averse)",
                "Focus on downside protection with low single-stock concentration limits and a modest equity sleeve.",
            )
        if final_tol < 0.65:
            return (
                "Moderate (Balanced)",
                "Balanced CAL posture combining Hold-to-Maturity Treasury stability with diversified Markowitz equity weights.",
            )
        if final_tol < 0.85:
            return (
                "Growth-Oriented",
                "Long-term capital appreciation focus; majority equity allocation with wider single-stock bounds.",
            )
        return (
            "Aggressive (Risk-Seeking)",
            "Maximum growth orientation along the CAL; high equity exposure with higher single-stock concentration allowance.",
        )

    @staticmethod
    def _score_to_tolerance(weighted_score: float) -> float:
        return 0.05 + ((weighted_score - 1.0) / 8.0) * 0.90

    def evaluate_answers(
        self,
        investor_name: str,
        capacity_answers: List[float],
        willingness_answers: List[float],
    ) -> InvestorProfileResult:
        """Non-interactive MiFID II / ESMA evaluation for Web/UI frontends."""
        if len(capacity_answers) != len(self.CAPACITY_QUESTIONS):
            raise ValueError(f"Expected {len(self.CAPACITY_QUESTIONS)} capacity answers.")
        if len(willingness_answers) != len(self.WILLINGNESS_QUESTIONS):
            raise ValueError(f"Expected {len(self.WILLINGNESS_QUESTIONS)} willingness answers.")

        # Pillar 1: Financial Situation & Ability to Bear Losses (indices 0..3)
        fin_score = sum(
            ans * weight
            for ans, (_, weight, _) in zip(capacity_answers[:4], self.CAPACITY_QUESTIONS[:4])
        )
        # Pillar 3: Knowledge & Experience (indices 4..6)
        know_score = sum(
            ans * weight
            for ans, (_, weight, _) in zip(capacity_answers[4:], self.CAPACITY_QUESTIONS[4:])
        )
        # Pillar 2: Investment Objectives, Horizon & Risk Tolerance (indices 0..4)
        will_score = sum(
            ans * weight
            for ans, (_, weight, _) in zip(willingness_answers, self.WILLINGNESS_QUESTIONS)
        )

        # Investment Horizon is Question 5 (willingness_answers[0])
        lockup_years, bond_ticker, bond_name = self._map_horizon_to_bond(willingness_answers[0])

        cap_tol = self._score_to_tolerance(fin_score)
        will_tol = self._score_to_tolerance(will_score)
        know_cap = self._knowledge_cap(know_score)

        base_tol = min(cap_tol, will_tol)
        final_tol = min(base_tol, know_cap)

        if know_cap < base_tol:
            limiting = f"Knowledge & Experience Cap (ESMA non-offsetting limit at {know_cap:.0%} equities; K&E score: {know_score:.2f}/9)"
        elif cap_tol < will_tol - 0.05:
            limiting = "Financial Situation (Objective ability to bear losses limits higher risk)"
        elif will_tol < cap_tol - 0.05:
            limiting = "Objectives & Risk Tolerance (Behavioral comfort / horizon limits higher risk)"
        else:
            limiting = "Aligned (Financial capacity, objectives, and risk tolerance are consistent)"

        category, base_alert = self._classify_profile(final_tol, bond_name)
        contradictions = self._detect_contradictions(capacity_answers, willingness_answers)

        if contradictions:
            alert = f"{base_alert} | [ESMA Consistency Warning]: {' '.join(contradictions)}"
        else:
            alert = base_alert

        w_ra = round(final_tol, 4)
        w_rf = round(1.0 - w_ra, 4)

        return InvestorProfileResult(
            investor_name=investor_name,
            lockup_years=lockup_years,
            bond_ticker=bond_ticker,
            bond_name=bond_name,
            capacity_weighted_score=round(fin_score, 2),
            willingness_weighted_score=round(will_score, 2),
            capacity_risk_tolerance=round(cap_tol, 4),
            willingness_risk_tolerance=round(will_tol, 4),
            final_risk_tolerance=round(final_tol, 4),
            limiting_factor=limiting,
            profile_category=category,
            w_ra=w_ra,
            w_rf=w_rf,
            behavioral_alert=alert,
        )

    def run_questionnaire(self, investor_name: str = "Investor") -> InvestorProfileResult:
        print("\n" + "=" * 72)
        print(f" STAGE 1: MiFID II / ESMA SUITABILITY PROFILING — 3 PILLARS ({investor_name})")
        print("=" * 72)
        print("Answer each question on a scale from 1 (lowest) to 9 (highest).")

        cap_answers: List[float] = [5.0] * len(self.CAPACITY_QUESTIONS)
        will_answers: List[float] = [5.0] * len(self.WILLINGNESS_QUESTIONS)

        for idx, section in enumerate(self.get_ui_sections(), start=1):
            print("\n" + "-" * 72)
            print(f" [{idx}/3] {section['title']}")
            print(f" {section['subtitle']}")
            print("-" * 72)

            for offset, (q_text, _, opts) in enumerate(section["questions"]):
                ans = self._ask_score(q_text, opts)
                if section["target_list"] == "capacity_answers":
                    cap_answers[section["start_index"] + offset] = ans
                else:
                    will_answers[section["start_index"] + offset] = ans
                    if section["id"] == "pillar_2_objectives_risk_tolerance" and offset == 0:
                        _, bond_ticker, bond_name = self._map_horizon_to_bond(ans)
                        print(f"   -> Matched Hold-to-Maturity Bond: {bond_name} [{bond_ticker}]")

        return self.evaluate_answers(
            investor_name=investor_name,
            capacity_answers=cap_answers,
            willingness_answers=will_answers,
        )
