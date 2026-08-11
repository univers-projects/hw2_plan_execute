"""End-to-end демонстрація основного Plan-and-Execute агента.

Скрипт запускає кілька реальних фінансових кейсів і зберігає стислий звіт
у `artifacts/demo_results.json`.
"""

import json
import time
from argparse import ArgumentParser
from typing import Any
from uuid import uuid4

from config import ARTIFACTS_DIR
from plan_execute import run_agent

DEMO_CASES: list[dict[str, str]] = [
    {
        "id": "loan_calculation",
        "query": (
            "Порахуй щомісячний платіж по кредиту 100000 під 12% на 12 місяців "
            "і поясни, чи висока переплата."
        ),
    },
    {
        "id": "budget_affordability",
        "query": (
            "Дохід 45000, витрати: житло 15000, їжа 9000, транспорт 3000, "
            "інші 4000. Чи можу я взяти кредит 500000 під 18% на 5 років?"
        ),
    },
    {
        "id": "knowledge_only",
        "query": (
            "Поясни, що таке DTI, який орієнтир вважається консервативним "
            "і чому це важливо перед кредитом."
        ),
    },
]


def main() -> None:
    """Запустити demo cases і зберегти JSON-звіт."""
    parser = ArgumentParser(description="Запустити end-to-end demo агента")
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Скільки demo cases запускати; default=1, 0 означає всі",
    )
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    run_id = uuid4().hex[:8]
    results: list[dict[str, Any]] = []
    selected_cases = DEMO_CASES if args.limit == 0 else DEMO_CASES[: args.limit]
    output_path = ARTIFACTS_DIR / "demo_results.json"

    for case in selected_cases:
        started_at = time.monotonic()
        thread_id = f"demo-agent-{case['id']}-{run_id}"
        print(f"Running {case['id']}...", flush=True)
        try:
            state = run_agent(case["query"], thread_id=thread_id)
        except Exception as error:
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            record = {
                "id": case["id"],
                "thread_id": thread_id,
                "query": case["query"],
                "completed": False,
                "status": "error",
                "tools_used": [],
                "used_rag": False,
                "used_hitl": False,
                "error": f"{type(error).__name__}: {error}",
                "elapsed_ms": elapsed_ms,
            }
        else:
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            record = {
                "id": case["id"],
                "thread_id": thread_id,
                "query": case["query"],
                "completed": state["completed"],
                "status": "success" if state["completed"] else "partial",
                "goal": state["goal"],
                "plan": state["plan"],
                "current_step": state["current_step"],
                "results_count": len(state["results"]),
                "results": state["results"],
                "tools_used": _extract_tools_used(state["results"]),
                "used_rag": _uses_tool(state["results"], "search_knowledge"),
                "used_hitl": _uses_tool(state["results"], "request_risky_financial_approval"),
                "final_answer": state["final_answer"],
                "elapsed_ms": elapsed_ms,
            }
        results.append(record)
        output_path.write_text(
            json.dumps({"run_id": run_id, "cases": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            f"{case['id']}: status={record['status']} elapsed_ms={elapsed_ms}",
            flush=True,
        )

    print(f"Saved: {output_path}")


def _extract_tools_used(results: list[str]) -> list[str]:
    tools: list[str] = []
    for result in results:
        for tool_name in _extract_tool_names(result):
            if tool_name not in tools:
                tools.append(tool_name)
    return tools


def _uses_tool(results: list[str], tool_name: str) -> bool:
    return any(tool_name in _extract_tool_names(result) for result in results)


def _extract_tool_names(result: str) -> list[str]:
    names: list[str] = []
    marker = '"tool": "'
    start = 0
    while True:
        index = result.find(marker, start)
        if index == -1:
            return names
        name_start = index + len(marker)
        name_end = result.find('"', name_start)
        if name_end == -1:
            return names
        names.append(result[name_start:name_end])
        start = name_end + 1


if __name__ == "__main__":
    main()
