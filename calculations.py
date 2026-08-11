"""Чиста фінансова математика — без LangChain, без LLM, без побічних ефектів.

Виділено в окремий модуль, щоб формули можна було тестувати незалежно
від агента. Усі функції детерміновані та повертають незмінні dataclass-и.

Грошові значення округлюються до копійок (2 знаки) лише у результаті;
проміжні обчислення виконуються з повною точністю float.
"""

from dataclasses import dataclass

MONTHS_IN_YEAR = 12


def _monthly_rate(annual_rate_percent: float) -> float:
    """Перевести річну ставку у відсотках у місячну частку."""
    return annual_rate_percent / 100 / MONTHS_IN_YEAR


@dataclass(frozen=True)
class LoanPayment:
    """Результат розрахунку ануїтетного кредиту."""

    monthly_payment: float
    total_paid: float
    total_interest: float
    overpayment_percent: float


@dataclass(frozen=True)
class SavingsGrowth:
    """Результат розрахунку накопичень зі складним відсотком."""

    final_balance: float
    total_contributed: float
    interest_earned: float
    months: int


@dataclass(frozen=True)
class BudgetAnalysis:
    """Результат аналізу місячного бюджету."""

    total_expenses: float
    monthly_surplus: float
    savings_rate_percent: float
    category_shares_percent: dict[str, float]
    largest_category: str
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class LoanAffordability:
    """Результат розрахунку максимально доступної суми кредиту."""

    max_monthly_payment: float
    max_loan_amount: float
    current_dti_percent: float
    available_dti_percent: float


def annuity_payment(amount: float, annual_rate_percent: float, term_months: int) -> float:
    """Ануїтетний місячний платіж за формулою: A = S * i / (1 - (1 + i)^-n)."""
    rate = _monthly_rate(annual_rate_percent)
    if rate == 0:
        return amount / term_months
    return amount * rate / (1 - (1 + rate) ** -term_months)


def calculate_loan(amount: float, annual_rate_percent: float, term_months: int) -> LoanPayment:
    """Розрахувати ануїтетний кредит: платіж, загальну виплату та переплату."""
    payment = annuity_payment(amount, annual_rate_percent, term_months)
    total_paid = payment * term_months
    total_interest = total_paid - amount
    return LoanPayment(
        monthly_payment=round(payment, 2),
        total_paid=round(total_paid, 2),
        total_interest=round(total_interest, 2),
        overpayment_percent=round(total_interest / amount * 100, 2),
    )


def calculate_savings(
    initial_amount: float,
    monthly_contribution: float,
    annual_rate_percent: float,
    years: float,
) -> SavingsGrowth:
    """Розрахувати накопичення з місячною капіталізацією та регулярним внеском."""
    rate = _monthly_rate(annual_rate_percent)
    months = round(years * MONTHS_IN_YEAR)

    if rate == 0:
        balance = initial_amount + monthly_contribution * months
    else:
        growth = (1 + rate) ** months
        balance = initial_amount * growth + monthly_contribution * (growth - 1) / rate

    contributed = initial_amount + monthly_contribution * months
    return SavingsGrowth(
        final_balance=round(balance, 2),
        total_contributed=round(contributed, 2),
        interest_earned=round(balance - contributed, 2),
        months=months,
    )


# Порогові частки бюджету, за якими формуються попередження.
_EXPENSE_WARNING_THRESHOLDS: dict[str, float] = {
    "housing": 30.0,
    "житло": 30.0,
    "оренда": 30.0,
    "food": 20.0,
    "їжа": 20.0,
    "продукти": 20.0,
    "transport": 15.0,
    "транспорт": 15.0,
    "entertainment": 10.0,
    "розваги": 10.0,
}
_MIN_HEALTHY_SAVINGS_RATE = 10.0


def analyze_monthly_budget(monthly_income: float, expenses: dict[str, float]) -> BudgetAnalysis:
    """Проаналізувати бюджет: норма накопичення, частки категорій, попередження."""
    total_expenses = sum(expenses.values())
    surplus = monthly_income - total_expenses
    savings_rate = surplus / monthly_income * 100

    shares = {
        category: round(amount / monthly_income * 100, 2)
        for category, amount in expenses.items()
    }
    largest_category = max(expenses, key=lambda category: expenses[category])

    warnings: list[str] = []
    if surplus < 0:
        warnings.append(
            f"Витрати перевищують дохід на {abs(surplus):.2f} — бюджет дефіцитний"
        )
    elif savings_rate < _MIN_HEALTHY_SAVINGS_RATE:
        warnings.append(
            f"Норма накопичення {savings_rate:.1f}% нижча за рекомендовані "
            f"{_MIN_HEALTHY_SAVINGS_RATE:.0f}%"
        )

    for category, share in shares.items():
        threshold = _EXPENSE_WARNING_THRESHOLDS.get(category.strip().lower())
        if threshold is not None and share > threshold:
            warnings.append(
                f"Категорія '{category}' займає {share:.1f}% доходу "
                f"(орієнтир — до {threshold:.0f}%)"
            )

    return BudgetAnalysis(
        total_expenses=round(total_expenses, 2),
        monthly_surplus=round(surplus, 2),
        savings_rate_percent=round(savings_rate, 2),
        category_shares_percent=shares,
        largest_category=largest_category,
        warnings=tuple(warnings),
    )


def calculate_affordability(
    monthly_income: float,
    existing_monthly_debt: float,
    annual_rate_percent: float,
    term_months: int,
    max_dti: float,
) -> LoanAffordability:
    """Розрахувати максимальну суму кредиту за DTI-лімітом.

    Спершу знаходимо, скільки ще платежу вміщується в ліміт DTI,
    далі обертаємо формулу ануїтету: S = A * (1 - (1 + i)^-n) / i.
    """
    payment_budget = monthly_income * max_dti - existing_monthly_debt
    max_payment = max(payment_budget, 0.0)

    rate = _monthly_rate(annual_rate_percent)
    if rate == 0:
        max_loan = max_payment * term_months
    else:
        max_loan = max_payment * (1 - (1 + rate) ** -term_months) / rate

    return LoanAffordability(
        max_monthly_payment=round(max_payment, 2),
        max_loan_amount=round(max_loan, 2),
        current_dti_percent=round(existing_monthly_debt / monthly_income * 100, 2),
        available_dti_percent=round(max_payment / monthly_income * 100, 2),
    )
