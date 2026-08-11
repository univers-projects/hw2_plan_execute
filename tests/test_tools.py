"""Unit-тести інструментів: успішні виклики та робота Pydantic-валідації.

Валідація перевіряється окремо від математики: тут важливо, що некоректні
параметри (які LLM може «нагалюцинувати») зупиняються на схемі та дають
зрозуміле повідомлення, а не падають десь у формулі.
"""

import json

import pytest
from pydantic import ValidationError

from tools import (
    BudgetAnalysisInput,
    LoanAffordabilityInput,
    LoanPaymentInput,
    SavingsGrowthInput,
    analyze_budget,
    calculate_loan_affordability,
    calculate_loan_payment,
    calculate_savings_growth,
)


class TestLoanPaymentTool:
    def test_returns_json_with_payment(self) -> None:
        payload = json.loads(
            calculate_loan_payment.invoke(
                {"amount": 500_000, "annual_rate_percent": 18.0, "term_months": 60}
            )
        )
        assert payload["monthly_payment"] == pytest.approx(12_696.71, abs=0.05)
        assert payload["input"]["term_months"] == 60

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("amount", -1000),
            ("amount", 0),
            ("annual_rate_percent", 500),
            ("term_months", 0),
            ("term_months", 999),
        ],
    )
    def test_rejects_invalid_values(self, field: str, value: float) -> None:
        params = {"amount": 100_000, "annual_rate_percent": 15.0, "term_months": 24, field: value}
        with pytest.raises(ValidationError):
            LoanPaymentInput(**params)  # type: ignore[arg-type]


class TestSavingsGrowthTool:
    def test_returns_json_with_balance(self) -> None:
        payload = json.loads(
            calculate_savings_growth.invoke(
                {"monthly_contribution": 5_000, "annual_rate_percent": 12.0, "years": 10}
            )
        )
        assert payload["months"] == 120
        assert payload["final_balance"] > payload["total_contributed"]

    def test_initial_amount_defaults_to_zero(self) -> None:
        schema = SavingsGrowthInput(monthly_contribution=1_000, annual_rate_percent=10, years=1)
        assert schema.initial_amount == 0.0

    @pytest.mark.parametrize(
        ("field", "value"),
        [("monthly_contribution", -500), ("annual_rate_percent", -1), ("years", 0), ("years", 200)],
    )
    def test_rejects_invalid_values(self, field: str, value: float) -> None:
        params = {
            "monthly_contribution": 1_000,
            "annual_rate_percent": 10.0,
            "years": 5,
            field: value,
        }
        with pytest.raises(ValidationError):
            SavingsGrowthInput(**params)


class TestBudgetTool:
    def test_returns_json_with_surplus_and_shares(self) -> None:
        payload = json.loads(
            analyze_budget.invoke(
                {"monthly_income": 45_000, "expenses": {"житло": 13_000, "їжа": 9_000}}
            )
        )
        assert payload["monthly_surplus"] == pytest.approx(23_000.0)
        assert "житло" in payload["category_shares_percent"]
        assert isinstance(payload["warnings"], list)

    def test_strips_category_names(self) -> None:
        schema = BudgetAnalysisInput(monthly_income=30_000, expenses={"  житло  ": 10_000})
        assert "житло" in schema.expenses

    def test_rejects_empty_expenses(self) -> None:
        with pytest.raises(ValidationError, match="хоча б одна категорія"):
            BudgetAnalysisInput(monthly_income=30_000, expenses={})

    def test_rejects_negative_expense(self) -> None:
        with pytest.raises(ValidationError):
            BudgetAnalysisInput(monthly_income=30_000, expenses={"житло": -100})

    def test_rejects_non_positive_income(self) -> None:
        with pytest.raises(ValidationError):
            BudgetAnalysisInput(monthly_income=0, expenses={"житло": 100})


class TestAffordabilityTool:
    def test_returns_json_with_max_loan(self) -> None:
        payload = json.loads(
            calculate_loan_affordability.invoke(
                {"monthly_income": 45_000, "annual_rate_percent": 18.0, "term_months": 120}
            )
        )
        assert payload["max_monthly_payment"] == pytest.approx(18_000.0)
        assert payload["max_loan_amount"] > 0

    def test_defaults_are_applied(self) -> None:
        schema = LoanAffordabilityInput(
            monthly_income=45_000, annual_rate_percent=18.0, term_months=120
        )
        assert schema.max_dti == 0.4
        assert schema.existing_monthly_debt == 0.0

    @pytest.mark.parametrize("dti", [0.05, 0.9, 1.0])
    def test_rejects_dti_outside_range(self, dti: float) -> None:
        with pytest.raises(ValidationError, match="DTI-ліміт"):
            LoanAffordabilityInput(
                monthly_income=45_000, annual_rate_percent=18.0, term_months=120, max_dti=dti
            )

    def test_rejects_negative_existing_debt(self) -> None:
        with pytest.raises(ValidationError):
            LoanAffordabilityInput(
                monthly_income=45_000,
                annual_rate_percent=18.0,
                term_months=120,
                existing_monthly_debt=-1,
            )


def test_tool_surfaces_validation_error_to_agent() -> None:
    """Виклик tool з некоректними аргументами дає ValidationError, а не crash у формулі."""
    with pytest.raises(ValidationError):
        calculate_loan_payment.invoke(
            {"amount": 500_000, "annual_rate_percent": 500.0, "term_months": 60}
        )
