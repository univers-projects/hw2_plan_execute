"""Unit-тести чистої фінансової математики."""

import pytest

from calculations import (
    analyze_monthly_budget,
    calculate_affordability,
    calculate_loan,
    calculate_savings,
)


class TestLoan:
    def test_returns_known_annuity_payment(self) -> None:
        # 500000 під 18% на 60 міс: 500000 * 0.015 / (1 - 1.015^-60) = 12696.71
        result = calculate_loan(500_000, 18.0, 60)
        assert result.monthly_payment == pytest.approx(12_696.71, abs=0.05)
        # total_paid рахується з неокругленого платежу, тому допуск — копійки на 60 місяців
        assert result.total_paid == pytest.approx(result.monthly_payment * 60, abs=1.0)
        assert result.total_interest > 0

    def test_zero_rate_splits_amount_evenly(self) -> None:
        result = calculate_loan(120_000, 0.0, 12)
        assert result.monthly_payment == pytest.approx(10_000.0)
        assert result.total_interest == pytest.approx(0.0)

    def test_longer_term_means_bigger_overpayment(self) -> None:
        short_term = calculate_loan(300_000, 20.0, 36)
        long_term = calculate_loan(300_000, 20.0, 60)
        assert long_term.monthly_payment < short_term.monthly_payment
        assert long_term.total_interest > short_term.total_interest


class TestSavings:
    def test_compound_growth_beats_plain_contributions(self) -> None:
        result = calculate_savings(0, 5_000, 12.0, 10)
        assert result.months == 120
        assert result.total_contributed == pytest.approx(600_000.0)
        assert result.final_balance > result.total_contributed
        assert result.interest_earned == pytest.approx(
            result.final_balance - result.total_contributed, abs=0.01
        )

    def test_zero_rate_equals_sum_of_contributions(self) -> None:
        result = calculate_savings(10_000, 1_000, 0.0, 2)
        assert result.final_balance == pytest.approx(34_000.0)
        assert result.interest_earned == pytest.approx(0.0)

    def test_initial_amount_compounds_too(self) -> None:
        with_initial = calculate_savings(100_000, 0, 10.0, 5)
        assert with_initial.final_balance > 100_000
        assert with_initial.total_contributed == pytest.approx(100_000.0)


class TestBudget:
    def test_computes_surplus_and_savings_rate(self) -> None:
        result = analyze_monthly_budget(45_000, {"житло": 13_000, "їжа": 9_000, "транспорт": 4_000})
        assert result.total_expenses == pytest.approx(26_000.0)
        assert result.monthly_surplus == pytest.approx(19_000.0)
        assert result.savings_rate_percent == pytest.approx(42.22, abs=0.01)
        assert result.largest_category == "житло"

    def test_warns_on_deficit(self) -> None:
        result = analyze_monthly_budget(20_000, {"житло": 15_000, "їжа": 8_000})
        assert result.monthly_surplus < 0
        assert any("дефіцитний" in warning for warning in result.warnings)

    def test_warns_when_housing_share_too_high(self) -> None:
        result = analyze_monthly_budget(30_000, {"житло": 15_000, "їжа": 3_000})
        assert any("житло" in warning for warning in result.warnings)

    def test_healthy_budget_has_no_warnings(self) -> None:
        result = analyze_monthly_budget(100_000, {"житло": 20_000, "їжа": 10_000})
        assert result.warnings == ()


class TestAffordability:
    def test_max_loan_matches_reverse_annuity(self) -> None:
        result = calculate_affordability(
            monthly_income=45_000,
            existing_monthly_debt=0,
            annual_rate_percent=18.0,
            term_months=120,
            max_dti=0.4,
        )
        assert result.max_monthly_payment == pytest.approx(18_000.0)
        assert result.available_dti_percent == pytest.approx(40.0)
        # Обернена перевірка: платіж по знайденому тілу кредиту дорівнює бюджету платежу
        back = calculate_loan(result.max_loan_amount, 18.0, 120)
        assert back.monthly_payment == pytest.approx(result.max_monthly_payment, abs=1.0)

    def test_existing_debt_reduces_capacity(self) -> None:
        without_debt = calculate_affordability(45_000, 0, 18.0, 120, 0.4)
        with_debt = calculate_affordability(45_000, 8_000, 18.0, 120, 0.4)
        assert with_debt.max_loan_amount < without_debt.max_loan_amount
        assert with_debt.current_dti_percent == pytest.approx(17.78, abs=0.01)

    def test_returns_zero_when_debt_exceeds_limit(self) -> None:
        result = calculate_affordability(30_000, 20_000, 18.0, 120, 0.4)
        assert result.max_monthly_payment == 0.0
        assert result.max_loan_amount == 0.0
