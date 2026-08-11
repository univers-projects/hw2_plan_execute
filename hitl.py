"""Human-in-the-Loop tool для ризикових фінансових дій."""

import json
from typing import Literal

from langchain_core.tools import tool
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field, field_validator


class RiskyFinancialDecisionInput(BaseModel):
    """Параметри ризикового рішення, яке потребує підтвердження людини."""

    model_config = ConfigDict(str_strip_whitespace=True)

    decision: str = Field(description="Яке ризикове фінансове рішення пропонується")
    amount: float = Field(description="Сума рішення у грошових одиницях")
    risk_reason: str = Field(description="Чому дія вважається ризиковою")

    @field_validator("decision", "risk_reason")
    @classmethod
    def text_is_not_empty(cls, value: str) -> str:
        if not value:
            raise ValueError("Текстове поле не може бути порожнім")
        return value

    @field_validator("amount")
    @classmethod
    def amount_is_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Сума ризикового рішення має бути більшою за нуль")
        return value


class ApprovalDecision(BaseModel):
    """Відповідь людини після interrupt()."""

    approved: bool = Field(description="True, якщо людина дозволяє виконати дію")
    comment: str = Field(default="", description="Необов'язковий коментар людини")


@tool(args_schema=RiskyFinancialDecisionInput)
def request_risky_financial_approval(decision: str, amount: float, risk_reason: str) -> str:
    """Запитати підтвердження людини перед ризиковим фінансовим рішенням.

    Використовуй цей інструмент тільки для дій з підвищеним ризиком: рекомендація
    взяти великий кредит, зафіксувати план з дефіцитним бюджетом, погодити платіж,
    який може зруйнувати подушку безпеки, або інше рішення з високими наслідками.
    Інструмент зупиняє граф через interrupt() і продовжує роботу тільки після
    approve/reject від людини.
    """
    raw_approval = interrupt(
        {
            "type": "risky_financial_approval",
            "decision": decision,
            "amount": amount,
            "risk_reason": risk_reason,
            "instructions": "Resume with {'approved': true/false, 'comment': '...'}",
        }
    )
    approval = ApprovalDecision.model_validate(raw_approval)
    status: Literal["approved", "rejected"] = "approved" if approval.approved else "rejected"
    return json.dumps(
        {
            "status": status,
            "decision": decision,
            "amount": amount,
            "risk_reason": risk_reason,
            "human_comment": approval.comment,
        },
        ensure_ascii=False,
    )
