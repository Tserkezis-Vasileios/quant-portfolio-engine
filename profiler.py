from dataclasses import dataclass
from typing import Dict, List, Tuple


HORIZON_TO_BOND_MAP: Dict[int, Tuple[int, str, str]] = {
    1: (1, "DGS1", "US 1-Year Treasury Bill (Hold-to-Maturity)"),
    3: (2, "DGS2", "US 2-Year Treasury Note (Hold-to-Maturity)"),
    5: (5, "DGS5", "US 5-Year Treasury Note (Hold-to-Maturity)"),
    7: (7, "DGS7", "US 7-Year Treasury Note (Hold-to-Maturity)"),
    9: (10, "DGS10", "US 10-Year Treasury Note (Hold-to-Maturity)"),
}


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
    Stage 1: Evaluates Capacity (7 questions) and Willingness (5 questions) on a 1.0–9.0 scale.
    Question 1 (Investment Time Horizon / Lock-up Period) jointly determines both
    the financial time-horizon score and the matching US Treasury maturity (HTM).
    """

    CAPACITY_QUESTIONS: List[Tuple[str, float, List[str]]] = [
        (
            "1. Investment Time Horizon & Lock-Up Period (How long will this portfolio remain invested without intervention?)",
            0.22,
            [
                "1 - 1 year   (US 1-Year Treasury Bill - DGS1)",
                "3 - 2 years  (US 2-Year Treasury Note - DGS2)",
                "5 - 5 years  (US 5-Year Treasury Note - DGS5)",
                "7 - 7 years  (US 7-Year Treasury Note - DGS7)",
                "9 - 10 years (US 10-Year Treasury Note - DGS10)",
            ],
        ),
        (
            "2. Emergency Liquidity Reserve (Months of living expenses in cash/savings)",
            0.16,
            [
                "1 - Less than 2 months",
                "3 - 2 to 4 months",
                "5 - 4 to 6 months",
                "7 - 6 to 12 months",
                "9 - Over 12 months",
            ],
        ),
        (
            "3. Income Stability & Predictability",
            0.16,
            [
                "1 - Unstable / irregular income",
                "3 - Variable / commission-based income",
                "5 - Moderately steady income",
                "7 - Stable salaried / professional career",
                "9 - Highly secure, diversified income streams",
            ],
        ),
        (
            "4. Monthly Savings Capacity (Surplus after fixed obligations)",
            0.14,
            [
                "1 - No monthly surplus / living paycheck to paycheck",
                "3 - Less than 5% of net income",
                "5 - 5% to 15% of net income",
                "7 - 15% to 25% of net income",
                "9 - Over 25% of net income",
            ],
        ),
        (
            "5. Net Worth Proportion (Share of total liquid net worth invested here)",
            0.12,
            [
                "1 - Over 75% of total liquid net worth",
                "3 - 50% to 75%",
                "5 - 30% to 50%",
                "7 - 15% to 30%",
                "9 - Under 15%",
            ],
        ),
        (
            "6. Debt-to-Income & Fixed Financial Liabilities",
            0.10,
            [
                "1 - Heavy high-interest debt burden (>45% of income)",
                "3 - Significant debt obligations (30% to 45%)",
                "5 - Manageable mortgage/loans (15% to 30%)",
                "7 - Low debt obligations (<15% of income)",
                "9 - Debt-free",
            ],
        ),
        (
            "7. Upcoming Major Cash Outflows (Home purchase, tuition, medical, business)",
            0.10,
            [
                "1 - Major mandatory expense within 12 months",
                "3 - Significant planned expense in 1 to 2 years",
                "5 - Moderate planned expense in 3 to 5 years",
                "7 - Minor or distant (>5 years) cash needs",
                "9 - No major anticipated cash outflows",
            ],
        ),
    ]

    WILLINGNESS_QUESTIONS: List[Tuple[str, float, List[str]]] = [
        (
            "8. Reaction to a Sudden 20% Portfolio Drop",
            0.25,
            [
                "1 - Sell everything immediately to stop further losses",
                "3 - Sell a major portion and move to cash",
                "5 - Hold anxiously and wait for recovery",
                "7 - Stay calm and stick to the long-term plan",
                "9 - View it as a buying opportunity and invest more",
            ],
        ),
        (
            "9. Preferred Return vs. Volatility Trade-Off",
            0.25,
            [
                "1 - Capital preservation above all (minimal fluctuations)",
                "3 - Mostly stability with modest growth",
                "5 - Balanced mix of stability and growth",
                "7 - Strong long-term growth despite noticeable swings",
                "9 - Maximum long-term growth regardless of severe volatility",
            ],
        ),
        (
            "10. Maximum Tolerable 1-Year Drawdown Before Losing Sleep",
            0.20,
            [
                "1 - Up to -5% maximum loss",
                "3 - Up to -10% loss",
                "5 - Up to -15% loss",
                "7 - Up to -25% loss",
                "9 - Over -30% drawdown is acceptable for long-term upside",
            ],
        ),
        (
            "11. Prior Experience with Equities & Market Cycles",
            0.15,
            [
                "1 - None (first-time investor)",
                "3 - Basic familiarity (savings/bonds/index funds)",
                "5 - Moderate experience through at least one market correction",
                "7 - Experienced equity investor comfortable with drawdowns",
                "9 - Extensive multi-cycle experience across volatile assets",
            ],
        ),
        (
            "12. Decision-Making Style Under Market Uncertainty",
            0.15,
            [
                "1 - Strongly prefer guaranteed outcomes over uncertain gains",
                "3 - Prefer low-risk options even if returns lag inflation",
                "5 - Willing to accept moderate uncertainty for reasonable returns",
                "7 - Comfortable taking calculated risks for higher expected return",
                "9 - Actively embrace risk/volatility to maximize wealth",
            ],
        ),
    ]

    def _ask_score(self, prompt_text: str, options: List[str]) -> float:
        print(f"\n{prompt_text}")
        for opt in options:
            print(f"   {opt}")
        while True:
            raw = input("   Enter score (1 to 9): ").strip()
            try:
                val = float(raw)
                if 1.0 <= val <= 9.0:
                    return val
                print("   [!] Please enter a number between 1 and 9.")
            except ValueError:
                print("   [!] Invalid input. Enter a numeric score (1–9).")

    @staticmethod
    def _map_horizon_to_bond(q1_score: float) -> Tuple[int, str, str]:
        """Maps Question 1 score (1..9, including intermediate values) to nearest Treasury maturity."""
        nearest_anchor = min(HORIZON_TO_BOND_MAP.keys(), key=lambda k: abs(k - q1_score))
        return HORIZON_TO_BOND_MAP[nearest_anchor]

    def _classify_profile(self, final_tol: float, bond_name: str) -> Tuple[str, str]:
        if final_tol < 0.20:
            return (
                "Highly Conservative (Highly Risk-Averse)",
                f"Prioritize capital preservation; heavy allocation to {bond_name}.",
            )
        elif final_tol < 0.40:
            return (
                "Conservative (Risk-Averse)",
                "Focus on downside protection with a modest equity sleeve for inflation defense.",
            )
        elif final_tol < 0.65:
            return (
                "Moderate (Balanced)",
                "Balanced risk-return posture combining Treasury stability with diversified equity growth.",
            )
        elif final_tol < 0.85:
            return (
                "Growth-Oriented",
                "Long-term capital appreciation focus; majority allocation to equities with moderate bond buffer.",
            )
        else:
            return (
                "Aggressive (Risk-Seeking)",
                "Maximum growth orientation; high equity exposure with concentrated conviction weights.",
            )

    def evaluate_answers(
        self,
        investor_name: str,
        capacity_answers: List[float],
        willingness_answers: List[float],
    ) -> InvestorProfileResult:
        """Non-interactive evaluation for Web/UI frontends."""
        if len(capacity_answers) != len(self.CAPACITY_QUESTIONS):
            raise ValueError(f"Expected {len(self.CAPACITY_QUESTIONS)} capacity answers.")
        if len(willingness_answers) != len(self.WILLINGNESS_QUESTIONS):
            raise ValueError(f"Expected {len(self.WILLINGNESS_QUESTIONS)} willingness answers.")

        cap_score = sum(
            ans * weight
            for ans, (_, weight, _) in zip(capacity_answers, self.CAPACITY_QUESTIONS)
        )
        lockup_years, bond_ticker, bond_name = self._map_horizon_to_bond(capacity_answers[0])

        will_score = sum(
            ans * weight
            for ans, (_, weight, _) in zip(willingness_answers, self.WILLINGNESS_QUESTIONS)
        )

        cap_tol = 0.05 + ((cap_score - 1.0) / 8.0) * 0.90
        will_tol = 0.05 + ((will_score - 1.0) / 8.0) * 0.90

        if cap_tol < will_tol - 0.05:
            final_tol = cap_tol
            limiting = "Risk Capacity (Financial constraints limit higher risk)"
        elif will_tol < cap_tol - 0.05:
            final_tol = will_tol
            limiting = "Risk Willingness (Behavioral comfort limits higher risk)"
        else:
            final_tol = min(cap_tol, will_tol)
            limiting = "Aligned (Capacity and Willingness are consistent)"

        category, alert = self._classify_profile(final_tol, bond_name)
        w_ra = round(final_tol, 4)
        w_rf = round(1.0 - w_ra, 4)

        return InvestorProfileResult(
            investor_name=investor_name,
            lockup_years=lockup_years,
            bond_ticker=bond_ticker,
            bond_name=bond_name,
            capacity_weighted_score=round(cap_score, 2),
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
        print(f" STAGE 1: INVESTOR RISK PROFILING — 12 QUESTIONS ({investor_name})")
        print("=" * 72)
        print("Answer each question on a scale from 1 (lowest) to 9 (highest).")

        # --- PART 1: RISK CAPACITY (7 QUESTIONS) ---
        print("\n" + "-" * 72)
        print(" [Part 1/2] Objective Financial Risk Capacity (Questions 1–7)")
        print("-" * 72)
        cap_answers: List[float] = []

        for idx, (q_text, _, opts) in enumerate(self.CAPACITY_QUESTIONS):
            ans = self._ask_score(q_text, opts)
            cap_answers.append(ans)
            if idx == 0:
                _, bond_ticker, bond_name = self._map_horizon_to_bond(ans)
                print(f"   -> Matched Hold-to-Maturity Bond: {bond_name} [{bond_ticker}]")

        # --- PART 2: RISK WILLINGNESS (5 QUESTIONS) ---
        print("\n" + "-" * 72)
        print(" [Part 2/2] Subjective Psychological Risk Willingness (Questions 8–12)")
        print("-" * 72)
        will_answers: List[float] = []
        for q_text, _, opts in self.WILLINGNESS_QUESTIONS:
            ans = self._ask_score(q_text, opts)
            will_answers.append(ans)

        return self.evaluate_answers(
            investor_name=investor_name,
            capacity_answers=cap_answers,
            willingness_answers=will_answers,
        )