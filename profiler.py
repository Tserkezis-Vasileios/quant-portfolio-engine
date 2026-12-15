from dataclasses import dataclass
from typing import Dict, List, Tuple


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
    Stage 1: Evaluates Hard Facts & Constraints (6 questions) and
    Soft Preferences & Hypothetical Scenarios (6 questions) on a 1.0–9.0 scale.
    Question 1 (Investment Time Horizon / Lock-up Period) jointly determines both
    the objective horizon score and the matching US Treasury maturity (HTM).
    """

    # Group 1: Hard Facts & Constraints (Q1, Q3, Q4, Q5, Q7, Q12 -> Sum of weights = 1.00)
    CAPACITY_QUESTIONS: List[Question] = [
        (
            "1. How long will the full amount stay committed/invested? (Q8)",
            0.24,
            [
                "1 - 1 year (Up to 6-12 months)   (US 1-Year Treasury Bill - DGS1)",
                "3 - 2 years (2-3 years)          (US 2-Year Treasury Note - DGS2)",
                "5 - 5 years                      (US 5-Year Treasury Note - DGS5)",
                "7 - 7 years                      (US 7-Year Treasury Note - DGS7)",
                "9 - 10 years (7-10 years)        (US 10-Year Treasury Note - DGS10)",
            ],
        ),
        (
            "2. How much do you rely on this invested capital to cover regular living expenses? (Q6)",
            0.18,
            [
                "1 - Heavily — I depend on it for essential ongoing expenses",
                "3 - Significantly — it covers a large share of recurring expenses",
                "5 - Partially — I use part of it to supplement regular income",
                "7 - Minimally — only for occasional non-essential expenses",
                "9 - Not at all — my regular expenses are covered by other income",
            ],
        ),
        (
            "3. Which option best describes your regular annual income relative to fixed obligations (housing, loans, dependents)? (F1)",
            0.16,
            [
                "1 - Variable or pension income under $50,000; obligations consume nearly all of it",
                "3 - Regular income under $75,000; tight annual surplus",
                "5 - Regular salary, business, or pension income ($50,000-$150,000); modest annual surplus",
                "7 - Regular salary, business, or pension income ($75,000-$300,000); comfortable annual surplus",
                "9 - Regular income over $300,000; obligations represent a small share of income",
            ],
        ),
        (
            "4. Which tier best reflects your total assets across cash, investments, and real estate (USD)? (F2)",
            0.14,
            [
                "1 - Under $50,000 total (liquid cash under $10,000, no real estate)",
                "3 - $50,000-$125,000 total ($10,000-$25,000 liquid, modest investments)",
                "5 - $50,000-$250,000 total ($10,000-$50,000 liquid, modest investments or property)",
                "7 - $250,001-$750,000 total ($50,000+ liquid, diversified investments and/or home equity)",
                "9 - Over $750,000 total ($250,000+ liquid, substantial investments and real estate)",
            ],
        ),
        (
            "5. Which tier best summarizes your investing experience (past 3 years) and background? (K1)",
            0.12,
            [
                "1 - Beginner: No prior trades (or only Treasury bills/bonds), non-finance background",
                "3 - Basic: 1-5 trades/year under $25,000 in stocks, bonds, or ETFs; non-finance background",
                "5 - Moderate: 5-10 trades/year in diversified stocks, bonds, or ETFs",
                "7 - Intermediate: 6-20 trades/year ($5,000-$100,000) across stocks, bonds, and ETFs",
                "9 - Advanced: 20+ trades/year (including derivatives or trades over $100,000) or finance degree/1+ year in financial services",
            ],
        ),
        (
            "6. What is your primary purpose for this investment? (O1)",
            0.16,
            [
                "1 - Capital preservation above all",
                "3 - Capital preservation with modest income",
                "5 - Regular income",
                "7 - Balanced income and capital growth",
                "9 - Capital growth",
            ],
        ),
    ]

    # Group 2: Soft Preferences & Hypothetical Scenarios (Q2, Q6, Q8, Q9, Q10, Q11 -> Sum of weights = 1.00)
    WILLINGNESS_QUESTIONS: List[Question] = [
        (
            "7. What is the largest loss on a $50,000 investment you can afford without affecting your lifestyle? (Q2)",
            0.16,
            [
                "1 - $0 (0%)",
                "3 - Up to $1,500 (-3%)",
                "5 - Up to $2,500 (-5%)",
                "7 - Up to $3,500 (-7%)",
                "9 - Up to $5,000 (-10%)",
            ],
        ),
        (
            "8. How well do you understand that a bond's market price before maturity can differ from its face value at maturity? (Q7)",
            0.10,
            [
                "1 - Not at all — I expect the market price to stay equal to face value at all times",
                "3 - Limited — I have heard bond prices move, but do not know why",
                "5 - Basically — I know the price can move before maturity, though I am unsure how much",
                "7 - Good — I understand yields and bond prices move inversely before maturity",
                "9 - Fully — I understand market prices fluctuate with yields before maturity, while face value applies at maturity",
            ],
        ),
        (
            "9. If your $50,000 portfolio temporarily fell by -15% (-$7,500), how would you react? (Q3)",
            0.22,
            [
                "1 - Sell immediately to prevent any further decline",
                "3 - Sell a large share to protect remaining capital",
                "5 - Reduce part of the position to lower short-term swings",
                "7 - Hold most of the position and monitor closely",
                "9 - Hold the position and stick to the original timeframe",
            ],
        ),
        (
            "10. Which range of annual outcome on $50,000 do you prefer? (Q4)",
            0.22,
            [
                "1 - Narrow and predictable, even with modest return potential",
                "3 - Mostly narrow with slight annual variation",
                "5 - Moderate swings with balanced return potential",
                "7 - Noticeable swings for above-average return potential",
                "9 - Wider swings in exchange for higher return potential",
            ],
        ),
        (
            "11. How do you view risk on a USD investment? (Q1)",
            0.18,
            [
                "1 - Any temporary drop below my starting amount feels unacceptable",
                "3 - Short-term dips are uncomfortable even when temporary",
                "5 - A prolonged loss lasting more than a year is my main concern",
                "7 - Both multi-year losses and inflation matter equally",
                "9 - Losing purchasing power to U.S. inflation over time is my main concern",
            ],
        ),
        (
            "12. How comfortable are you if market yields rise by +1% during your commitment period? (Q5)",
            0.12,
            [
                "1 - Not comfortable — I strongly dislike locking in a lower rate",
                "3 - Slightly comfortable — I prefer minimal rate movement",
                "5 - Moderately comfortable — I accept some rate movement during the period",
                "7 - Mostly comfortable — rate shifts bother me only slightly",
                "9 - Fully comfortable — I accept rate shifts once committed",
            ],
        ),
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
    def _map_horizon_to_bond(q1_score: float) -> Tuple[int, str, str]:
        """Maps Question 1 score (1..9, including intermediate values) to nearest Treasury maturity."""
        nearest_anchor = min(HORIZON_TO_BOND_MAP.keys(), key=lambda k: abs(k - q1_score))
        return HORIZON_TO_BOND_MAP[nearest_anchor]

    @staticmethod
    def _classify_profile(final_tol: float, bond_name: str) -> Tuple[str, str]:
        if final_tol < 0.20:
            return (
                "Highly Conservative (Highly Risk-Averse)",
                f"Prioritize capital preservation; heavy allocation to {bond_name}.",
            )
        if final_tol < 0.40:
            return (
                "Conservative (Risk-Averse)",
                "Focus on downside protection with a modest equity sleeve for inflation defense.",
            )
        if final_tol < 0.65:
            return (
                "Moderate (Balanced)",
                "Balanced risk-return posture combining Treasury stability with diversified equity growth.",
            )
        if final_tol < 0.85:
            return (
                "Growth-Oriented",
                "Long-term capital appreciation focus; majority allocation to equities with moderate bond buffer.",
            )
        return (
            "Aggressive (Risk-Seeking)",
            "Maximum growth orientation; high equity exposure with concentrated conviction weights.",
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
        """Non-interactive evaluation for Web/UI frontends."""
        if len(capacity_answers) != len(self.CAPACITY_QUESTIONS):
            raise ValueError(f"Expected {len(self.CAPACITY_QUESTIONS)} capacity answers.")
        if len(willingness_answers) != len(self.WILLINGNESS_QUESTIONS):
            raise ValueError(f"Expected {len(self.WILLINGNESS_QUESTIONS)} willingness answers.")

        cap_score = sum(
            ans * weight
            for ans, (_, weight, _) in zip(capacity_answers, self.CAPACITY_QUESTIONS)
        )
        will_score = sum(
            ans * weight
            for ans, (_, weight, _) in zip(willingness_answers, self.WILLINGNESS_QUESTIONS)
        )

        lockup_years, bond_ticker, bond_name = self._map_horizon_to_bond(capacity_answers[0])

        cap_tol = self._score_to_tolerance(cap_score)
        will_tol = self._score_to_tolerance(will_score)

        if cap_tol < will_tol - 0.05:
            final_tol = cap_tol
            limiting = "Hard Facts & Constraints (Objective profile limits higher risk)"
        elif will_tol < cap_tol - 0.05:
            final_tol = will_tol
            limiting = "Soft Preferences & Sensitivity (Scenario comfort limits higher risk)"
        else:
            final_tol = min(cap_tol, will_tol)
            limiting = "Aligned (Objective constraints and subjective preferences are consistent)"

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

        # --- PART 1: HARD FACTS & CONSTRAINTS (6 QUESTIONS) ---
        print("\n" + "-" * 72)
        print(" [Part 1/2] Objective Hard Facts & Constraints (Questions 1–6)")
        print("-" * 72)

        cap_answers: List[float] = []
        for idx, (q_text, _, opts) in enumerate(self.CAPACITY_QUESTIONS):
            ans = self._ask_score(q_text, opts)
            cap_answers.append(ans)
            if idx == 0:
                _, bond_ticker, bond_name = self._map_horizon_to_bond(ans)
                print(f"   -> Matched Hold-to-Maturity Bond: {bond_name} [{bond_ticker}]")

        # --- PART 2: SOFT PREFERENCES & HYPOTHETICAL SCENARIOS (6 QUESTIONS) ---
        print("\n" + "-" * 72)
        print(" [Part 2/2] Subjective Preferences & Hypothetical Scenarios (Questions 7–12)")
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
