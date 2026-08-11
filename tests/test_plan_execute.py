"""Детерміновані тести структур HW2 без реального LLM."""

import pytest
from langchain_core.messages import HumanMessage
from pydantic import ValidationError

from hitl import ApprovalDecision, RiskyFinancialDecisionInput
from plan_execute import (
    Plan,
    ReplanDecision,
    _has_pending_rag_step,
    _initial_state,
    _is_risky_approval_step,
)


def test_plan_requires_at_least_one_step() -> None:
    with pytest.raises(ValidationError):
        Plan(goal="Перевірити кредит", steps=[])


def test_replan_decision_accepts_finish_answer() -> None:
    decision = ReplanDecision(
        action="finish",
        reasoning="Усі кроки виконані",
        final_answer="Кредит ризиковий через дефіцит бюджету.",
    )

    assert decision.action == "finish"
    assert decision.final_answer is not None
    assert "ризиковий" in decision.final_answer


def test_initial_state_contains_user_message() -> None:
    state = _initial_state("Порахуй кредит")

    assert isinstance(state["messages"][0], HumanMessage)
    assert state["plan"] == []
    assert state["current_step"] == 0
    assert state["replan_attempts"] == 0
    assert state["completed"] is False


def test_risky_decision_input_validates_amount() -> None:
    with pytest.raises(ValidationError):
        RiskyFinancialDecisionInput(
            decision="Взяти кредит",
            amount=0,
            risk_reason="Платіж перевищує профіцит",
        )


def test_approval_decision_parses_resume_payload() -> None:
    approval = ApprovalDecision.model_validate({"approved": False, "comment": "Занадто ризиковано"})

    assert approval.approved is False
    assert approval.comment == "Занадто ризиковано"


def test_risky_approval_detector_ignores_negative_instruction() -> None:
    step = "request_risky_financial_approval не потрібен, оскільки дія не виконується"

    assert _is_risky_approval_step(step) is False


def test_risky_approval_detector_ignores_conditional_future_action() -> None:
    step = (
        "Якщо користувач захоче оформити кредит, перед ризиковою дією "
        "запросити request_risky_financial_approval"
    )

    assert _is_risky_approval_step(step) is False


def test_risky_approval_detector_ignores_explicit_no_approval_step() -> None:
    step = "Сформулювати висновок про ризики без запиту approval"

    assert _is_risky_approval_step(step) is False


def test_pending_rag_step_detects_unexecuted_search_knowledge() -> None:
    state = _initial_state("Чи можу взяти кредит?")
    state["plan"] = ["Розрахувати платіж", "Викликати search_knowledge про DTI"]
    state["current_step"] = 1

    assert _has_pending_rag_step(state) is True


def test_pending_rag_step_is_false_after_search_knowledge_result() -> None:
    state = _initial_state("Чи можу взяти кредит?")
    state["plan"] = ["Викликати search_knowledge про DTI"]
    state["results"] = ['{"tool": "search_knowledge", "output": "DTI"}']

    assert _has_pending_rag_step(state) is False
