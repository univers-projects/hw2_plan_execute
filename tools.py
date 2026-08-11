"""Інструменти агента з Pydantic v2 схемами (Завдання 1).

Кожен інструмент складається з двох частин:
  1. BaseModel-схема параметрів — Field(description=...) читає LLM під час
     вибору інструменту, а field_validator захищає від «галюцинованих»
     значень (відʼємні суми, ставка 900%, порожній словник витрат).
  2. Функція з @tool та детальним docstring — саме docstring вирішує,
     ЧИ і КОЛИ модель викличе інструмент, тому в ньому є приклади запитів.

Сама математика живе в calculations.py — тут лише валідація та формат
відповіді. Інструменти повертають JSON-рядок: це унеможливлює ситуацію,
коли LLM «перечитує» число з вільного тексту неправильно.
"""

import json
from dataclasses import asdict
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from calculations import (
    analyze_monthly_budget,
    calculate_affordability,
    calculate_loan,
    calculate_savings,
)

# ── Спільні межі валідації ───────────────────────────────────────
MAX_MONEY_AMOUNT = 1_000_000_000.0
MAX_RATE_PERCENT = 100.0
MAX_TERM_MONTHS = 480  # 40 років
MAX_YEARS = 60.0


def _as_json(payload: dict[str, Any]) -> str:
    """Серіалізувати результат інструменту у стабільний JSON для LLM."""
    return json.dumps(payload, ensure_ascii=False)


# ═════════════════════════════════════════════════════════════════
# Tool 1: розрахунок ануїтетного кредиту
# ═════════════════════════════════════════════════════════════════
class LoanPaymentInput(BaseModel):
    """Параметри розрахунку щомісячного платежу за кредитом."""

    model_config = ConfigDict(str_strip_whitespace=True)

    amount: float = Field(
        description="Сума кредиту у грошових одиницях, наприклад 500000",
    )
    annual_rate_percent: float = Field(
        description="Річна відсоткова ставка у відсотках, наприклад 18.5",
    )
    term_months: int = Field(
        description="Строк кредиту в місяцях, наприклад 60 для 5 років",
    )

    @field_validator("amount")
    @classmethod
    def amount_is_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Сума кредиту має бути більшою за нуль")
        if value > MAX_MONEY_AMOUNT:
            raise ValueError(f"Сума кредиту не може перевищувати {MAX_MONEY_AMOUNT:.0f}")
        return value

    @field_validator("annual_rate_percent")
    @classmethod
    def rate_in_range(cls, value: float) -> float:
        if not 0 <= value <= MAX_RATE_PERCENT:
            raise ValueError(
                f"Річна ставка має бути від 0 до {MAX_RATE_PERCENT:.0f} відсотків, отримано {value}"
            )
        return value

    @field_validator("term_months")
    @classmethod
    def term_in_range(cls, value: int) -> int:
        if not 1 <= value <= MAX_TERM_MONTHS:
            raise ValueError(
                f"Строк кредиту має бути від 1 до {MAX_TERM_MONTHS} місяців, отримано {value}"
            )
        return value


@tool(args_schema=LoanPaymentInput)
def calculate_loan_payment(amount: float, annual_rate_percent: float, term_months: int) -> str:
    """Розрахувати щомісячний ануїтетний платіж за кредитом і повну переплату.

    Використовуй цей інструмент, коли користувач запитує про кредит, позику,
    іпотеку або розсрочку: скільки платити щомісяця, яка буде переплата,
    скільки всього доведеться повернути. Також використовуй його кілька разів,
    щоб порівняти варіанти кредиту з різними строками або ставками.

    Приклади запитів:
      - "Який платіж по кредиту 500000 під 18% на 5 років?" (term_months=60)
      - "Порівняй кредит 300000 під 20% на 3 роки та на 5 років" (два виклики)
      - "Скільки переплачу за іпотеку 1200000 під 15% на 20 років?" (term_months=240)

    Args:
        amount: Сума кредиту.
        annual_rate_percent: Річна ставка у відсотках.
        term_months: Строк у місяцях (роки треба перевести в місяці).

    Returns:
        JSON-рядок з полями monthly_payment, total_paid, total_interest,
        overpayment_percent.
    """
    result = calculate_loan(amount, annual_rate_percent, term_months)
    return _as_json(
        {
            "input": {
                "amount": amount,
                "annual_rate_percent": annual_rate_percent,
                "term_months": term_months,
            },
            **asdict(result),
        }
    )


# ═════════════════════════════════════════════════════════════════
# Tool 2: накопичення зі складним відсотком
# ═════════════════════════════════════════════════════════════════
class SavingsGrowthInput(BaseModel):
    """Параметри розрахунку зростання накопичень."""

    model_config = ConfigDict(str_strip_whitespace=True)

    initial_amount: float = Field(
        default=0.0,
        description="Стартова сума на рахунку; 0, якщо накопичення з нуля",
    )
    monthly_contribution: float = Field(
        description="Щомісячний внесок у грошових одиницях, наприклад 5000",
    )
    annual_rate_percent: float = Field(
        description="Річна дохідність у відсотках, наприклад 12",
    )
    years: float = Field(
        description="Горизонт накопичення в роках, наприклад 10 або 0.5",
    )

    @field_validator("initial_amount", "monthly_contribution")
    @classmethod
    def money_not_negative(cls, value: float) -> float:
        if value < 0:
            raise ValueError("Сума не може бути відʼємною")
        if value > MAX_MONEY_AMOUNT:
            raise ValueError(f"Сума не може перевищувати {MAX_MONEY_AMOUNT:.0f}")
        return value

    @field_validator("annual_rate_percent")
    @classmethod
    def rate_in_range(cls, value: float) -> float:
        if not 0 <= value <= MAX_RATE_PERCENT:
            raise ValueError(
                f"Річна дохідність має бути від 0 до {MAX_RATE_PERCENT:.0f} відсотків, "
                f"отримано {value}"
            )
        return value

    @field_validator("years")
    @classmethod
    def years_in_range(cls, value: float) -> float:
        if not 0 < value <= MAX_YEARS:
            raise ValueError(f"Горизонт має бути від 0 до {MAX_YEARS:.0f} років, отримано {value}")
        return value


@tool(args_schema=SavingsGrowthInput)
def calculate_savings_growth(
    monthly_contribution: float,
    annual_rate_percent: float,
    years: float,
    initial_amount: float = 0.0,
) -> str:
    """Розрахувати, скільки накопичиться при регулярних внесках зі складним відсотком.

    Використовуй цей інструмент, коли користувач планує накопичення: депозит,
    інвестиційний план, «подушка безпеки», накопичення на перший внесок,
    на авто чи на навчання. Капіталізація вважається щомісячною.

    Приклади запитів:
      - "Скільки накопичу за 10 років, вкладаючи 5000 щомісяця під 12%?"
      - "У мене вже є 50000, додаю 3000/міс під 9% — що буде через 5 років?"
      - "За скільки накопичу на перший внесок, відкладаючи весь профіцит бюджету?"

    Args:
        monthly_contribution: Щомісячний внесок.
        annual_rate_percent: Річна дохідність у відсотках.
        years: Горизонт накопичення в роках.
        initial_amount: Стартова сума (за замовчуванням 0).

    Returns:
        JSON-рядок з полями final_balance, total_contributed, interest_earned, months.
    """
    result = calculate_savings(initial_amount, monthly_contribution, annual_rate_percent, years)
    return _as_json(
        {
            "input": {
                "initial_amount": initial_amount,
                "monthly_contribution": monthly_contribution,
                "annual_rate_percent": annual_rate_percent,
                "years": years,
            },
            **asdict(result),
        }
    )


# ═════════════════════════════════════════════════════════════════
# Tool 3: аналіз особистого бюджету
# ═════════════════════════════════════════════════════════════════
class BudgetAnalysisInput(BaseModel):
    """Параметри аналізу місячного бюджету."""

    model_config = ConfigDict(str_strip_whitespace=True)

    monthly_income: float = Field(
        description="Місячний дохід після податків, наприклад 45000",
    )
    expenses: dict[str, float] = Field(
        description=(
            "Витрати за категоріями: назва категорії -> сума за місяць, "
            'наприклад {"житло": 15000, "їжа": 9000, "транспорт": 3000}'
        ),
    )

    @field_validator("monthly_income")
    @classmethod
    def income_is_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Місячний дохід має бути більшим за нуль")
        if value > MAX_MONEY_AMOUNT:
            raise ValueError(f"Дохід не може перевищувати {MAX_MONEY_AMOUNT:.0f}")
        return value

    @field_validator("expenses")
    @classmethod
    def expenses_are_valid(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("Потрібна хоча б одна категорія витрат")
        cleaned: dict[str, float] = {}
        for category, amount in value.items():
            name = category.strip()
            if not name:
                raise ValueError("Назва категорії витрат не може бути порожньою")
            if amount < 0:
                raise ValueError(f"Витрата в категорії '{name}' не може бути відʼємною")
            cleaned[name] = amount
        return cleaned


@tool(args_schema=BudgetAnalysisInput)
def analyze_budget(monthly_income: float, expenses: dict[str, float]) -> str:
    """Проаналізувати особистий бюджет: профіцит, норму накопичення та структуру витрат.

    Використовуй цей інструмент, коли користувач наводить свій дохід і витрати
    та хоче зрозуміти, скільки в нього залишається вільних грошей, чи здоровий
    його бюджет, яка категорія «зʼїдає» найбільше. Профіцит з цього інструменту
    зручно далі передавати в calculate_savings_growth як щомісячний внесок,
    а витрати на кредити — в calculate_loan_affordability.

    Приклади запитів:
      - "Дохід 45000, житло 15000, їжа 9000, транспорт 4000 — як мій бюджет?"
      - "Скільки я можу відкладати щомісяця при таких витратах?"
      - "На що в мене йде найбільше грошей?"

    Args:
        monthly_income: Місячний дохід після податків.
        expenses: Словник категорія -> сума витрат за місяць.

    Returns:
        JSON-рядок з полями total_expenses, monthly_surplus, savings_rate_percent,
        category_shares_percent, largest_category, warnings.
    """
    result = analyze_monthly_budget(monthly_income, expenses)
    return _as_json(
        {
            "input": {"monthly_income": monthly_income, "expenses": expenses},
            **asdict(result),
            "warnings": list(result.warnings),
        }
    )


# ═════════════════════════════════════════════════════════════════
# Tool 4: максимально доступна сума кредиту (DTI)
# ═════════════════════════════════════════════════════════════════
MIN_DTI = 0.1
MAX_DTI = 0.6


class LoanAffordabilityInput(BaseModel):
    """Параметри розрахунку максимально доступної суми кредиту."""

    model_config = ConfigDict(str_strip_whitespace=True)

    monthly_income: float = Field(
        description="Місячний дохід після податків, наприклад 45000",
    )
    annual_rate_percent: float = Field(
        description="Річна ставка кредиту у відсотках, наприклад 18",
    )
    term_months: int = Field(
        description="Бажаний строк кредиту в місяцях, наприклад 120 для 10 років",
    )
    existing_monthly_debt: float = Field(
        default=0.0,
        description="Уже наявні щомісячні виплати за кредитами; 0, якщо кредитів немає",
    )
    max_dti: float = Field(
        default=0.4,
        description=(
            "Ліміт debt-to-income як частка доходу на всі кредитні платежі: "
            "0.4 означає 40% доходу (типовий банківський орієнтир)"
        ),
    )

    @field_validator("monthly_income")
    @classmethod
    def income_is_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Місячний дохід має бути більшим за нуль")
        return value

    @field_validator("existing_monthly_debt")
    @classmethod
    def debt_not_negative(cls, value: float) -> float:
        if value < 0:
            raise ValueError("Наявні виплати за кредитами не можуть бути відʼємними")
        return value

    @field_validator("annual_rate_percent")
    @classmethod
    def rate_in_range(cls, value: float) -> float:
        if not 0 <= value <= MAX_RATE_PERCENT:
            raise ValueError(
                f"Річна ставка має бути від 0 до {MAX_RATE_PERCENT:.0f} відсотків, отримано {value}"
            )
        return value

    @field_validator("term_months")
    @classmethod
    def term_in_range(cls, value: int) -> int:
        if not 1 <= value <= MAX_TERM_MONTHS:
            raise ValueError(
                f"Строк кредиту має бути від 1 до {MAX_TERM_MONTHS} місяців, отримано {value}"
            )
        return value

    @field_validator("max_dti")
    @classmethod
    def dti_in_range(cls, value: float) -> float:
        if not MIN_DTI <= value <= MAX_DTI:
            raise ValueError(
                f"DTI-ліміт має бути від {MIN_DTI} до {MAX_DTI} (частка доходу), отримано {value}"
            )
        return value


@tool(args_schema=LoanAffordabilityInput)
def calculate_loan_affordability(
    monthly_income: float,
    annual_rate_percent: float,
    term_months: int,
    existing_monthly_debt: float = 0.0,
    max_dti: float = 0.4,
) -> str:
    """Розрахувати максимальну суму кредиту за доходом, строком, ставкою та DTI-лімітом.

    Використовуй цей інструмент, коли користувач питає, на який кредит він може
    претендувати або чи «потягне» конкретну суму: інструмент рахує, скільки
    платежу вміщується в ліміт DTI, і обертає формулу ануїтету, щоб отримати
    максимальне тіло кредиту. Якщо потрібно перевірити конкретну бажану суму —
    порівняй max_loan_amount з цією сумою, а платіж по ній візьми з
    calculate_loan_payment.

    Приклади запитів:
      - "Дохід 45000, ставка 18%, 10 років — на який кредит я можу розраховувати?"
      - "Чи можу я взяти 800000 при доході 45000 і вже наявному платежі 4000?"
      - "Скільки дадуть при доході 60000, якщо банк тримає DTI 35%?" (max_dti=0.35)

    Args:
        monthly_income: Місячний дохід після податків.
        annual_rate_percent: Річна ставка кредиту у відсотках.
        term_months: Бажаний строк у місяцях.
        existing_monthly_debt: Наявні щомісячні кредитні виплати (за замовчуванням 0).
        max_dti: Ліміт debt-to-income як частка доходу (за замовчуванням 0.4).

    Returns:
        JSON-рядок з полями max_monthly_payment, max_loan_amount,
        current_dti_percent, available_dti_percent.
    """
    result = calculate_affordability(
        monthly_income=monthly_income,
        existing_monthly_debt=existing_monthly_debt,
        annual_rate_percent=annual_rate_percent,
        term_months=term_months,
        max_dti=max_dti,
    )
    return _as_json(
        {
            "input": {
                "monthly_income": monthly_income,
                "annual_rate_percent": annual_rate_percent,
                "term_months": term_months,
                "existing_monthly_debt": existing_monthly_debt,
                "max_dti": max_dti,
            },
            **asdict(result),
        }
    )


# Повний перелік інструментів агента — використовується в agent.py.
FINANCIAL_TOOLS = [
    calculate_loan_payment,
    calculate_savings_growth,
    analyze_budget,
    calculate_loan_affordability,
]
