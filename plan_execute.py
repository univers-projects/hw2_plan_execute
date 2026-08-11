"""Plan-and-Execute агент для HW2.

Граф має три основні вузли: planner -> executor -> replanner. Стан зберігається
у файловий SQLite checkpointer, тому запуск можна продовжити за тим самим thread_id.
"""

import json
import operator
import re
import sqlite3
from collections.abc import Sequence
from typing import Annotated, Any, Literal, TypedDict, cast

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field, field_validator

from config import CHECKPOINT_DB_PATH, get_settings
from hitl import request_risky_financial_approval
from knowledge import search_knowledge
from llm import create_llm
from tools import FINANCIAL_TOOLS


class Plan(BaseModel):
    """Структурований план виконання задачі."""

    goal: str = Field(description="Головна ціль користувача")
    steps: list[str] = Field(description="Послідовні кроки для досягнення цілі")

    @field_validator("steps")
    @classmethod
    def steps_are_not_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("План має містити хоча б один крок")
        return value


class ReplanDecision(BaseModel):
    """Рішення після виконання одного кроку плану."""

    action: Literal["continue", "replan", "finish"] = Field(
        description="continue=далі за планом, replan=оновити решту кроків, finish=завершити"
    )
    updated_steps: list[str] | None = Field(
        default=None,
        description="Оновлені кроки, якщо action=replan",
    )
    reasoning: str = Field(description="Чому обрано саме цю дію")
    final_answer: str | None = Field(
        default=None,
        description="Фінальна відповідь користувачу, якщо action=finish",
    )


class PlanExecuteState(TypedDict):
    """Стан, що проходить через planner, executor та replanner."""

    messages: Annotated[list[BaseMessage], add_messages]
    goal: str
    plan: list[str]
    current_step: int
    results: Annotated[list[str], operator.add]
    replan_attempts: int
    completed: bool
    final_answer: str | None


ALL_TOOLS: list[BaseTool] = [
    *FINANCIAL_TOOLS,
    search_knowledge,
    request_risky_financial_approval,
]
TOOLS_BY_NAME = {tool.name: tool for tool in ALL_TOOLS}

PLANNER_SYSTEM_PROMPT = """Ти planner фінансового Plan-and-Execute агента.
Склади короткий повний план українською. Кожен крок має бути виконуваним за одну ітерацію.
План має явно передбачати:
- розрахункові tools для точних чисел;
- search_knowledge, якщо потрібні фінансові правила або пояснення;
- request_risky_financial_approval, якщо фінальна дія ризикова і потребує людини.
Не додавай умовних HITL-кроків на майбутнє ("якщо користувач захоче...").
Для запитів на оцінку, пояснення або рекомендацію без фактичного оформлення
кредиту заверши висновком без approval.
Для запитів "чи можу взяти кредит", "чи посильний кредит", "оцінити кредит",
"боргове навантаження", "DTI" або "ризик кредиту" обов'язково додай окремий
крок із search_knowledge про DTI, подушку безпеки або критерії посильності.
Якщо користувач уже надав дохід, витрати, суму, ставку або строк, використовуй ці дані
в плані й не додавай кроків із повторним запитом тих самих даних. Якщо даних бракує,
плануй короткий висновок з обмеженнями, а не нескінченне уточнення.
Не додавай зайвих кроків."""

EXECUTOR_SYSTEM_PROMPT = """Ти executor фінансового Plan-and-Execute агента.
Виконуй тільки поточний крок. Для точних чисел викликай tools, не рахуй самостійно.
Якщо крок просить фінансове правило або критерій, викликай search_knowledge.
Якщо крок вимагає ризикового рішення, викликай request_risky_financial_approval.
Використовуй числа, які вже є в запиті користувача або попередніх результатах.
Не проси користувача повторно надати дохід, витрати, ставку, строк чи суму, якщо вони
вже є в контексті.
Якщо tool не потрібен, дай короткий текстовий результат кроку."""

REPLANNER_SYSTEM_PROMPT = """Ти replanner фінансового Plan-and-Execute агента.
Оціни виконані результати та виріши:
- continue, якщо треба виконати наступний наявний крок;
- replan, якщо решта плану вже не підходить;
- finish, якщо ціль досягнута.
Не переплановуй на повторний запит даних, які вже були в початковому запиті.
Не завершуй план, якщо попереду лишився крок search_knowledge/RAG і в results ще
немає фактичного виклику search_knowledge.
Якщо даних справді бракує, заверши відповідь із чітким переліком обмежень.
Якщо action=finish, дай final_answer українською і спирайся тільки на результати кроків."""


def build_graph(tools: Sequence[BaseTool] | None = None) -> CompiledStateGraph:  # type: ignore[type-arg]
    """Скомпілювати Plan-and-Execute граф з файловим SqliteSaver."""
    settings = get_settings()
    active_tools = list(tools or ALL_TOOLS)
    tools_by_name = {tool.name: tool for tool in active_tools}
    executor_tools = [
        tool for tool in active_tools if tool.name != request_risky_financial_approval.name
    ]

    planner_base_llm = create_llm(
        model=settings.planner_model,
        temperature=settings.planner_temperature,
    )
    executor_base_llm = create_llm(
        model=settings.executor_model,
        temperature=settings.executor_temperature,
    )
    replanner_base_llm = create_llm(
        model=settings.replanner_model,
        temperature=settings.replanner_temperature,
    )
    planner_llm = planner_base_llm.with_structured_output(Plan, method="function_calling")
    executor_llm = executor_base_llm.bind_tools(executor_tools)
    replanner_llm = replanner_base_llm.with_structured_output(
        ReplanDecision,
        method="function_calling",
    )

    def planner_node(state: PlanExecuteState) -> dict[str, Any]:
        user_query = _first_human_text(state["messages"])
        response = cast(
            Plan,
            planner_llm.invoke(
                [
                    SystemMessage(content=PLANNER_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"Запит користувача: {user_query}\n"
                            f"Максимум кроків: {settings.max_plan_steps}"
                        )
                    ),
                ]
            ),
        )
        plan = response.steps[: settings.max_plan_steps]
        return {
            "goal": response.goal,
            "plan": plan,
            "current_step": 0,
            "replan_attempts": 0,
            "completed": False,
            "final_answer": None,
            "messages": [AIMessage(content=f"План: {json.dumps(plan, ensure_ascii=False)}")],
        }

    def executor_node(state: PlanExecuteState) -> dict[str, Any]:
        step_index = state["current_step"]
        if step_index >= len(state["plan"]):
            return {"completed": True}

        current_step = state["plan"][step_index]
        if _is_risky_approval_step(current_step):
            approval_output = request_risky_financial_approval.invoke(
                {
                    "decision": current_step,
                    "amount": _extract_amount(_first_human_text(state["messages"])),
                    "risk_reason": _risk_reason_from_results(state["results"]),
                }
            )
            result = f"Крок {step_index + 1}: {current_step}\n{approval_output}"
            return {
                "results": [result],
                "current_step": step_index + 1,
                "messages": [
                    AIMessage(
                        content=(
                            "Отримано рішення людини щодо ризикового фінансового кроку."
                        )
                    )
                ],
            }

        response = executor_llm.invoke(
            [
                SystemMessage(content=EXECUTOR_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Ціль: {state['goal']}\n"
                        f"Поточний крок #{step_index + 1}: {current_step}\n"
                        f"Попередні результати:\n{_format_results(state['results'])}"
                    )
                ),
            ]
        )

        tool_messages: list[ToolMessage] = []
        step_outputs: list[str] = []
        for call in getattr(response, "tool_calls", []):
            tool_name = call["name"]
            tool = tools_by_name[tool_name]
            output = tool.invoke(call["args"])
            output_text = str(output)
            step_outputs.append(
                json.dumps(
                    {"tool": tool_name, "args": call["args"], "output": output_text},
                    ensure_ascii=False,
                )
            )
            tool_messages.append(
                ToolMessage(content=output_text, name=tool_name, tool_call_id=call["id"])
            )

        if not step_outputs:
            content = (
                response.content
                if isinstance(response.content, str)
                else str(response.content)
            )
            step_outputs.append(content)

        result = f"Крок {step_index + 1}: {current_step}\n" + "\n".join(step_outputs)
        return {
            "messages": [response, *tool_messages],
            "results": [result],
            "current_step": step_index + 1,
        }

    def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
        if state["current_step"] >= len(state["plan"]):
            action_hint = "Усі кроки плану виконані. Завершуй, якщо ціль досягнута."
        else:
            action_hint = f"Наступний крок: {state['plan'][state['current_step']]}"

        decision = cast(
            ReplanDecision,
            replanner_llm.invoke(
                [
                    SystemMessage(content=REPLANNER_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"Ціль: {state['goal']}\n"
                            f"План: {json.dumps(state['plan'], ensure_ascii=False)}\n"
                            f"Виконано кроків: {state['current_step']} з {len(state['plan'])}\n"
                            f"{action_hint}\n"
                            f"Результати:\n{_format_results(state['results'])}"
                        )
                    ),
                ]
            ),
        )

        if state["current_step"] >= len(state["plan"]):
            final_answer = decision.final_answer or _final_answer_from_results(state["results"])
            return {
                "completed": True,
                "final_answer": final_answer,
                "messages": [AIMessage(content=final_answer)],
            }
        if decision.action == "finish" and _has_pending_rag_step(state):
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "Фінальну відповідь відкладено: у плані ще є RAG-крок "
                            "search_knowledge."
                        )
                    )
                ]
            }
        if decision.action == "finish" and _has_pending_risky_approval(state):
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "Фінальну відповідь відкладено: у плані ще є HITL-підтвердження."
                        )
                    )
                ]
            }
        if decision.action == "finish":
            return {
                "completed": True,
                "final_answer": decision.final_answer or decision.reasoning,
                "messages": [AIMessage(content=decision.final_answer or decision.reasoning)],
            }
        if decision.action == "replan" and decision.updated_steps:
            if state["replan_attempts"] >= settings.max_replans:
                final_answer = _final_answer_from_results(state["results"])
                return {
                    "completed": True,
                    "final_answer": final_answer,
                    "messages": [
                        AIMessage(
                            content=(
                                "Досягнуто ліміт перепланувань. "
                                f"Фіналізуємо відповідь: {final_answer}"
                            )
                        )
                    ],
                }
            return {
                "plan": state["plan"][: state["current_step"]] + decision.updated_steps,
                "replan_attempts": state["replan_attempts"] + 1,
                "messages": [AIMessage(content=f"Оновлено план: {decision.reasoning}")],
            }
        return {"messages": [AIMessage(content=f"Продовжуємо план: {decision.reasoning}")]}

    def route_after_replanner(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        if state["completed"] or state["current_step"] >= len(state["plan"]):
            return "__end__"
        return "executor"

    builder = StateGraph(PlanExecuteState)
    builder.add_node("planner", planner_node)
    builder.add_node("executor", executor_node)
    builder.add_node("replanner", replanner_node)
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "executor")
    builder.add_edge("executor", "replanner")
    builder.add_conditional_edges("replanner", route_after_replanner)

    conn = sqlite3.connect(CHECKPOINT_DB_PATH, check_same_thread=False)
    return builder.compile(checkpointer=SqliteSaver(conn))


def run_agent(query: str, *, thread_id: str = "demo-thread") -> PlanExecuteState:
    """Запустити агента для одного запиту."""
    app = build_graph()
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": get_settings().recursion_limit,
    }
    return cast(PlanExecuteState, app.invoke(_initial_state(query), config=config))


def resume_agent(thread_id: str, approval: dict[str, Any]) -> PlanExecuteState:
    """Продовжити перерваний HITL-запуск після approve/reject."""
    app = build_graph()
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": get_settings().recursion_limit,
    }
    return cast(PlanExecuteState, app.invoke(Command(resume=approval), config=config))


def _initial_state(query: str) -> PlanExecuteState:
    return {
        "messages": [HumanMessage(content=query)],
        "goal": "",
        "plan": [],
        "current_step": 0,
        "results": [],
        "replan_attempts": 0,
        "completed": False,
        "final_answer": None,
    }


def _first_human_text(messages: list[BaseMessage]) -> str:
    for message in messages:
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def _format_results(results: list[str]) -> str:
    if not results:
        return "Ще немає результатів."
    return "\n\n".join(results)


def _final_answer_from_results(results: list[str]) -> str:
    if not results:
        return "Не вдалося отримати результати виконання кроків."
    return "Фінальна відповідь на основі виконаних кроків:\n\n" + _format_results(results)


def _is_risky_approval_step(step: str) -> bool:
    normalized = step.lower()
    negative_markers = (
        "не потріб",
        "не треба",
        "не вимага",
        "не викон",
        "якщо користувач захоче",
        "якщо користувач попросить",
        "за потреби",
        "без окремого підтвердження",
        "без запиту approval",
        "без approval",
        "approval не потріб",
    )
    if any(marker in normalized for marker in negative_markers):
        return False
    approval_words = ("підтвер", "approval", "approve", "людин", "hitl")
    risk_words = ("ризик", "risk")
    return any(word in normalized for word in approval_words) and any(
        word in normalized for word in risk_words
    )


def _has_pending_risky_approval(state: PlanExecuteState) -> bool:
    remaining_steps = state["plan"][state["current_step"] :]
    return any(_is_risky_approval_step(step) for step in remaining_steps)


def _has_pending_rag_step(state: PlanExecuteState) -> bool:
    if _tool_was_used(state["results"], "search_knowledge"):
        return False
    remaining_steps = state["plan"][state["current_step"] :]
    return any(_is_rag_step(step) for step in remaining_steps)


def _is_rag_step(step: str) -> bool:
    normalized = step.lower()
    markers = (
        "search_knowledge",
        "rag",
        "баз",
        "знан",
        "dti",
        "debt-to-income",
        "боргов",
        "подушк",
        "посильн",
    )
    return any(marker in normalized for marker in markers)


def _tool_was_used(results: list[str], tool_name: str) -> bool:
    return any(f'"tool": "{tool_name}"' in result for result in results)


def _extract_amount(text: str) -> float:
    candidates = re.findall(r"\d[\d\s_]*(?:[,.]\d+)?", text)
    amounts = [
        float(candidate.replace(" ", "").replace("_", "").replace(",", "."))
        for candidate in candidates
    ]
    return max(amounts, default=1.0)


def _risk_reason_from_results(results: list[str]) -> str:
    if not results:
        return "Крок плану позначено як ризиковий і потребує підтвердження людини."
    return "Ризиковий крок потребує підтвердження на основі попередніх результатів: " + results[
        -1
    ][:800]


if __name__ == "__main__":
    sample_query = (
        "Дохід 45000, витрати: житло 15000, їжа 9000, транспорт 3000. "
        "Чи можу я взяти кредит 500000 під 18% на 5 років? Поясни ризики."
    )
    result = run_agent(sample_query, thread_id="manual-demo")
    print(result.get("final_answer") or _format_results(result["results"]))
