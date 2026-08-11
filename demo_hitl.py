"""Детермінована демонстрація Human-in-the-Loop approve/reject.

Використовується той самий risky tool, що підключений до основного агента.
Мінімальний граф потрібен, щоб approve/reject сценарії відтворювались без
недетермінованості LLM.
"""

import json
import sqlite3
from typing import Any, TypedDict, cast
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from config import ARTIFACTS_DIR, CHECKPOINT_DB_PATH
from hitl import request_risky_financial_approval


class HitlDemoState(TypedDict):
    """Стан мінімального HITL-графа."""

    decision: str
    amount: float
    risk_reason: str
    approval_result: str | None
    action_executed: bool
    action_result: str | None


def build_hitl_demo_graph() -> CompiledStateGraph:  # type: ignore[type-arg]
    """Побудувати мінімальний граф з risky tool та SqliteSaver."""

    def approval_node(state: HitlDemoState) -> dict[str, str]:
        result = request_risky_financial_approval.invoke(
            {
                "decision": state["decision"],
                "amount": state["amount"],
                "risk_reason": state["risk_reason"],
            }
        )
        return {"approval_result": str(result)}

    def risky_action_node(state: HitlDemoState) -> dict[str, bool | str]:
        return {
            "action_executed": True,
            "action_result": (
                f"Ризикову дію виконано після approve: {state['decision']} "
                f"на суму {state['amount']:.2f}"
            ),
        }

    def route_after_approval(state: HitlDemoState) -> str:
        if state["approval_result"] and '"status": "approved"' in state["approval_result"]:
            return "risky_action"
        return "__end__"

    builder = StateGraph(HitlDemoState)
    builder.add_node("approval", approval_node)
    builder.add_node("risky_action", risky_action_node)
    builder.add_edge(START, "approval")
    builder.add_conditional_edges("approval", route_after_approval)
    builder.add_edge("risky_action", END)
    conn = sqlite3.connect(CHECKPOINT_DB_PATH, check_same_thread=False)
    return builder.compile(checkpointer=SqliteSaver(conn))


def _initial_state() -> HitlDemoState:
    return {
        "decision": "Рекомендувати кредит 500000 грн за дефіцитного бюджету",
        "amount": 500000.0,
        "risk_reason": (
            "Після обов'язкових витрат залишається лише 2000 грн, а очікуваний "
            "кредитний платіж значно більший за цей профіцит."
        ),
        "approval_result": None,
        "action_executed": False,
        "action_result": None,
    }


def _run_case(label: str, approval: dict[str, Any]) -> dict[str, Any]:
    app = build_hitl_demo_graph()
    thread_id = f"{label}-{uuid4().hex[:8]}"
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    interrupted = cast(dict[str, Any], app.invoke(_initial_state(), config=config))
    interrupts = interrupted.get("__interrupt__", [])
    print(f"\nCase {label}: interrupt count = {len(interrupts)}")
    for interrupt in interrupts:
        print(interrupt.value)

    resumed = cast(HitlDemoState, app.invoke(Command(resume=approval), config=config))
    print(f"approval_result: {resumed['approval_result']}")
    print(f"action_executed: {resumed['action_executed']}")
    return {
        "case": label,
        "thread_id": thread_id,
        "interrupt_count": len(interrupts),
        "interrupts": [interrupt.value for interrupt in interrupts],
        "resume_payload": approval,
        "approval_result": resumed["approval_result"],
        "action_executed": resumed["action_executed"],
        "action_result": resumed["action_result"],
    }


def main() -> None:
    """Показати approve та reject сценарії."""
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    results = [
        _run_case("approve", {"approved": True, "comment": "Погоджую після перевірки"}),
        _run_case("reject", {"approved": False, "comment": "Відхиляю через дефіцит бюджету"}),
    ]
    output_path = ARTIFACTS_DIR / "hitl_results.json"
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
