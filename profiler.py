from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


HORIZON_TO_BOND_MAP: Dict[int, Tuple[int, str, str]] = {
    1: (1, "DGS1", "US 1-Year Treasury Bill (Hold-to-Maturity)"),
    2: (2, "DGS2", "US 2-Year Treasury Note (Hold-to-Maturity)"),
    3: (5, "DGS5", "US 5-Year Treasury Note (Hold-to-Maturity)"),
    4: (7, "DGS7", "US 7-Year Treasury Note (Hold-to-Maturity)"),
    5: (10, "DGS10", "US 10-Year Treasury Note (Hold-to-Maturity)"),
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
    Stage 1: Suitability Assessment separated into 3 UI Parts (1-to-5 scoring scale):
    - Part A (Knowledge & Experience with U.S. Stocks & Bonds): Q1–Q4 -> CAPACITY_QUESTIONS[5..8] (sum = 1.00)
    - Part B (Financial Capacity & Liquidity): Q5–Q9 -> CAPACITY_QUESTIONS[0..4] (sum = 1.00)
    - Part C (Investment Psychology, Objectives & Risk Tolerance, incl. EUR/USD Risk): Q10–Q15 -> WILLINGNESS_QUESTIONS[0..5] (sum = 1.00)
    """

    CAPACITY_QUESTIONS: List[Question] = [
        # --- PART B: FINANCIAL CAPACITY & LIQUIDITY (idx 0..4, sum = 1.00) ---
        (
            "How predictable and secure is your regular income?",
            0.25,
            [
                "1 - I have no steady income and rely on my savings for living expenses",
                "2 - My income experiences significant seasonal or business fluctuations",
                "3 - I have moderate income stability as a self-employed professional or business owner",
                "4 - I receive a steady salary or pension that comfortably covers my basic expenses",
                "5 - I have a high, stable salary combined with substantial passive income (dividends, interest, real estate)",
            ],
        ),
        (
            "What is your Annual Gross Income?",
            0.20,
            [
                "1 - Up to €35,000",
                "2 - €35,001 – €75,000",
                "3 - €75,001 – €130,000",
                "4 - €130,001 – €220,000",
                "5 - Over €220,000",
            ],
        ),
        (
            "What is your Liquid Net Worth (cash, stocks, and bonds, excluding primary residence)?",
            0.20,
            [
                "1 - Up to €25,000",
                "2 - €25,001 – €100,000",
                "3 - €100,001 – €500,000",
                "4 - €500,001 – €1,000,000",
                "5 - Over €1,000,000",
            ],
        ),
        (
            "How many months of living expenses are covered by your emergency cash reserve (outside of this portfolio)?",
            0.20,
            [
                "1 - Less than 2 months (I am investing nearly all of my liquid funds)",
                "2 - 2 to 4 months",
                "3 - 5 to 8 months",
                "4 - 9 to 12 months",
                "5 - More than 12 months (I will not be forced to sell stocks or bonds under market pressure)",
            ],
        ),
        (
            "What percentage of your monthly income goes toward debt service (mortgage, personal/auto loans) and fixed obligations?",
            0.15,
            [
                "1 - Over 65%",
                "2 - 46% – 65%",
                "3 - 31% – 45%",
                "4 - 15% – 30%",
                "5 - Under 15%",
            ],
        ),
        # --- PART A: KNOWLEDGE & EXPERIENCE WITH U.S. STOCKS & BONDS (idx 5..8, sum = 1.00) ---
        (
            "What is your educational or professional background regarding financial markets?",
            0.30,
            [
                "1 - I have no formal education or professional exposure to finance or economics",
                "2 - I occasionally follow financial news, but have no specialized background",
                "3 - I hold a degree in a non-finance field, though I actively study investing fundamentals",
                "4 - I hold a degree in Finance/Economics/Business or work in a related industry",
                "5 - I hold an advanced credential (e.g., MBA, CFA) or have extensive experience in capital markets",
            ],
        ),
        (
            "Which category of U.S.-exposed stocks and bonds do you best understand in terms of mechanics and risks?",
            0.30,
            [
                "1 - Short-term U.S. Treasury Bills (T-Bills) or European money market equivalents only, as a cash alternative",
                "2 - U.S. Treasury Notes/Bonds and Bond Mutual Funds / UCITS Bond ETFs",
                "3 - Broad market UCITS ETFs tracking U.S. indices (e.g., S&P 500, Nasdaq-100) and large, established Blue-Chip stocks",
                "4 - Individual Large- & Mid-Cap stocks (NYSE/NASDAQ) and Investment-Grade Corporate Bonds",
                "5 - High-growth / Small-Cap stocks and High-Yield (Non-Investment-Grade) Corporate Bonds",
            ],
        ),
        (
            "How often do you typically execute buy or sell orders for stocks or bonds per year?",
            0.20,
            [
                "1 - Never to date",
                "2 - 1 to 3 times per year (mostly periodic rebalancing)",
                "3 - 4 to 12 times per year (roughly once a month)",
                "4 - 13 to 30 times per year",
                "5 - More than 30 times per year",
            ],
        ),
        (
            "What has been your average trade size in stocks or bonds over the past 3 years?",
            0.20,
            [
                "1 - I have not executed any trades",
                "2 - Up to €5,000",
                "3 - €5,001 – €25,000",
                "4 - €25,001 – €100,000",
                "5 - Over €100,000",
            ],
        ),
    ]

    # --- PART C: INVESTMENT PSYCHOLOGY, OBJECTIVES & RISK TOLERANCE (idx 0..5, sum = 1.00) ---
    WILLINGNESS_QUESTIONS: List[Question] = [
        (
            "How long are you willing to leave this stock and bond portfolio untouched?",
            0.25,
            [
                "1 - 1 year (matches 1-Year U.S. Treasury Bill)",
                "2 - 2 years (matches 2-Year U.S. Treasury Note)",
                "3 - 5 years (matches 5-Year U.S. Treasury Note)",
                "4 - 7 years (matches 7-Year U.S. Treasury Note)",
                "5 - 10 years (matches 10-Year U.S. Treasury Note)",
            ],
        ),
        (
            "Which of the following bothers you the most psychologically as an investor?",
            0.15,
            [
                "1 - Seeing my account balance drop even 2% below my initial principal in Euros",
                "2 - Not receiving regular bond coupon payments or stock dividends every quarter/half-year",
                "3 - Experiencing sharp swings during the year (whether from market volatility or EUR/USD exchange rate fluctuations), even if I end up with a profit",
                "4 - Missing out on a major Wall Street rally (FOMO) because I was overly conservative",
                "5 - Watching my returns lag behind inflation and the S&P 500 over the long run",
            ],
        ),
        (
            "If you invested €100,000 today, which of the following 1-year return scenarios (valued in Euros) would you choose?",
            0.20,
            [
                "1 - Scenario A: Gain of +€3,500 (+3.5%) with zero chance of loss",
                "2 - Scenario B: Potential gain of +€6,000 (+6%) or potential loss of -€2,000 (-2%)",
                "3 - Scenario C: Potential gain of +€10,000 (+10%) or potential loss of -€7,000 (-7%)",
                "4 - Scenario D: Potential gain of +€16,000 (+16%) or potential loss of -€13,000 (-13%)",
                "5 - Scenario E: Potential gain of +€24,000 (+24%) or potential loss of -€20,000 (-20%)",
            ],
        ),
        (
            "We are in a prolonged U.S. Bear Market. Your stocks are down 20%, while your bonds remain stable. What do you do?",
            0.20,
            [
                "1 - Sell all stocks and bonds and move 100% into cash (Euros) until markets calm down",
                "2 - Sell all stocks at a loss and move the proceeds exclusively into government bonds",
                "3 - Hold what I have, but stop checking my portfolio because it stresses me out",
                "4 - Stay calm and patiently wait for the U.S. stock market to recover",
                "5 - Sell a portion of my stable bonds to buy discounted stocks (Rebalancing)",
            ],
        ),
        (
            "How frequently do you check your portfolio prices, and how does it affect you?",
            0.10,
            [
                "1 - Daily (especially around the Wall Street market open), and every drop ruins my mood and sleep",
                "2 - Several times a week, and I feel a strong urge to 'do something' when the market dips",
                "3 - Once a month, simply to keep track of progress",
                "4 - Once a quarter, viewing short-term fluctuations as normal market noise",
                "5 - Once or twice a year, focusing strictly on my long-term goal",
            ],
        ),
        (
            "When thinking about the global economy over the next 5 years, which statement best reflects how you make financial decisions?",
            0.10,
            [
                "1 - 'I prefer knowing the exact payout I will receive at maturity upfront, even if the return is low'",
                "2 - 'I want predictable returns and can tolerate only minimal deviations from my initial plan'",
                "3 - 'I believe the economy moves in cycles, so I want one part of my portfolio to protect me and another to reward me'",
                "4 - 'I accept that there will be 1 or 2 bad years, as long as the overall 5-year outcome pays off'",
                "5 - 'I have complete confidence in the long-term growth of U.S. businesses and am unbothered by interim turbulence'",
            ],
        ),
    ]

    def get_ui_sections(self) -> List[Dict[str, Any]]:
        """
        Returns the 15 questions separated into Part A, Part B, and Part C
        so the UI can render 3 distinct steps/tabs and map answers back
        to capacity_answers (len 9) and willingness_answers (len 6).
        """
        return [
            {
                "id": "part_a_knowledge_experience",
                "title": "Part A: Knowledge & Experience with U.S. Stocks & Bonds",
                "subtitle": "Educational background, instrument familiarity, and trading history (Questions 1–4)",
                "target_list": "capacity_answers",
                "start_index": 5,
                "questions": self.CAPACITY_QUESTIONS[5:],
            },
            {
                "id": "part_b_financial_capacity",
                "title": "Part B: Financial Capacity & Liquidity (Ability to Absorb Losses)",
                "subtitle": "Income stability, liquid net worth, emergency reserve, and debt burden (Questions 5–9)",
                "target_list": "capacity_answers",
                "start_index": 0,
                "questions": self.CAPACITY_QUESTIONS[:5],
            },
            {
                "id": "part_c_psychology_risk_tolerance",
                "title": "Part C: Investment Psychology, Objectives & Risk Tolerance (Including EUR/USD Risk)",
                "subtitle": "Time horizon (Treasury maturity match), drawdown tolerance, and behavioral reactions (Questions 10–15)",
                "target_list": "willingness_answers",
                "start_index": 0,
                "questions": self.WILLINGNESS_QUESTIONS,
            },
        ]

    @staticmethod
    def _ask_score(prompt_text: str, options: List[str]) -> float:
        print(f"\n{prompt_text}")
        for option in options:
            print(f"   {option}")

        while True:
            raw = input("   Enter score (1 to 5): ").strip()
            try:
                value = float(raw)
                if 1.0 <= value <= 5.0:
                    return value
                print("   [!] Please enter a number between 1 and 5.")
            except ValueError:
                print("   [!] Invalid input. Enter a numeric score (1–5).")

    @staticmethod
    def _map_horizon_to_bond(horizon_score: float) -> Tuple[int, str, str]:
        """Maps Investment Horizon score (1..5) to nearest US Treasury maturity."""
        nearest_anchor = min(HORIZON_TO_BOND_MAP.keys(), key=lambda k: abs(k - horizon_score))
        return HORIZON_TO_BOND_MAP[nearest_anchor]

    @staticmethod
    def _knowledge_cap(knowledge_score: float) -> float:
        """
        ESMA Non-Offsetting Rule (scaled to 1–5):
        Low knowledge & experience cannot be offset by high wealth or high risk appetite;
        caps maximum risky-asset allocation (w_ra).
        """
        if knowledge_score < 2.0:
            return 0.35
        if knowledge_score < 3.25:
            return 0.65
        return 0.95

    @staticmethod
    def _detect_contradictions(
        capacity_answers: List[float],
        willingness_answers: List[float],
    ) -> List[str]:
        """ESMA Inconsistency Checks across logically linked answers (1–5 scale)."""
        flags: List[str] = []
        # Check 1: Long horizon (Q10 >= 4) vs. very low emergency cash reserve (Q8 <= 2)
        if willingness_answers[0] >= 4.0 and capacity_answers[3] <= 2.0:
            flags.append(
                "Horizon vs. Liquidity conflict: Long lock-up horizon declared alongside minimal emergency cash reserve (<4 months)."
            )
        # Check 2: Very low risk scenario choice (Q12 <= 2) vs. rebalancing/buying more in a -20% drop (Q13 >= 4)
        if willingness_answers[2] <= 2.0 and willingness_answers[3] >= 4.0:
            flags.append(
                "Return Scenario vs. Bear Market conflict: Conservative 1-year loss tolerance conflicts with staying calm or buying more during a -20% drop."
            )
        # Check 3: High debt/fixed obligations (Q9 <= 2) vs. aggressive 1-year scenario (Q12 >= 4)
        if capacity_answers[4] <= 2.0 and willingness_answers[2] >= 4.0:
            flags.append(
                "Debt Burden vs. Risk Appetite conflict: High fixed obligations (>45% of income) conflict with selecting high-volatility return scenarios."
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
        """Maps a 1.0–5.0 weighted score to the [0.05, 0.95] risk tolerance range."""
        return 0.05 + ((weighted_score - 1.0) / 4.0) * 0.90

    def evaluate_answers(
        self,
        investor_name: str,
        capacity_answers: List[float],
        willingness_answers: List[float],
    ) -> InvestorProfileResult:
        """Non-interactive evaluation for Web/UI frontends."""
        if len(capacity_answers) != len(self.CAPACITY_QUESTIONS):
            raise ValueError(f"Expected {len(self.CAPACITY_QUESTIONS)} capacity answers (Part B + Part A).")
        if len(willingness_answers) != len(self.WILLINGNESS_QUESTIONS):
            raise ValueError(f"Expected {len(self.WILLINGNESS_QUESTIONS)} willingness answers (Part C).")

        # Part B: Financial Capacity & Liquidity (indices 0..4)
        fin_score = sum(
            ans * weight
            for ans, (_, weight, _) in zip(capacity_answers[:5], self.CAPACITY_QUESTIONS[:5])
        )
        # Part A: Knowledge & Experience (indices 5..8)
        know_score = sum(
            ans * weight
            for ans, (_, weight, _) in zip(capacity_answers[5:], self.CAPACITY_QUESTIONS[5:])
        )
        # Part C: Investment Psychology, Objectives & Risk Tolerance (indices 0..5)
        will_score = sum(
            ans * weight
            for ans, (_, weight, _) in zip(willingness_answers, self.WILLINGNESS_QUESTIONS)
        )

        # Investment Horizon is Question 10 (willingness_answers[0])
        lockup_years, bond_ticker, bond_name = self._map_horizon_to_bond(willingness_answers[0])

        cap_tol = self._score_to_tolerance(fin_score)
        will_tol = self._score_to_tolerance(will_score)
        know_cap = self._knowledge_cap(know_score)

        base_tol = min(cap_tol, will_tol)
        final_tol = min(base_tol, know_cap)

        if know_cap < base_tol:
            limiting = (
                f"Knowledge & Experience Cap (ESMA non-offsetting limit at {know_cap:.0%} equities; "
                f"K&E score: {know_score:.2f}/5)"
            )
        elif cap_tol < will_tol - 0.05:
            limiting = "Financial Capacity (Objective ability to bear losses limits higher risk)"
        elif will_tol < cap_tol - 0.05:
            limiting = "Risk Tolerance & Psychology (Behavioral comfort / horizon limits higher risk)"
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
        print(f" STAGE 1: INVESTOR SUITABILITY PROFILING — 3 PARTS ({investor_name})")
        print("=" * 72)
        print("Answer each question on a scale from 1 (lowest) to 5 (highest).")

        cap_answers: List[float] = [3.0] * len(self.CAPACITY_QUESTIONS)
        will_answers: List[float] = [3.0] * len(self.WILLINGNESS_QUESTIONS)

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
                    if section["id"] == "part_c_psychology_risk_tolerance" and offset == 0:
                        _, bond_ticker, bond_name = self._map_horizon_to_bond(ans)
                        print(f"   -> Matched Hold-to-Maturity Bond: {bond_name} [{bond_ticker}]")

        return self.evaluate_answers(
            investor_name=investor_name,
            capacity_answers=cap_answers,
            willingness_answers=will_answers,
        )
