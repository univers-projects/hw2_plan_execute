"""Демонстрація незалежності checkpoint-ів для різних thread_id."""

import json
from uuid import uuid4

from langchain_core.runnables import RunnableConfig

from config import ARTIFACTS_DIR, get_settings
from plan_execute import _initial_state, build_graph


def _config(thread_id: str) -> RunnableConfig:
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": get_settings().recursion_limit,
    }


def main() -> None:
    """Запустити дві сесії та показати, що їхні checkpoint-и не змішуються."""
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    suffix = uuid4().hex[:8]
    sessions = [
        {
            "thread_id": f"thread-isolation-loan-{suffix}",
            "query": "Порахуй кредит 100000 під 12% на 12 місяців.",
        },
        {
            "thread_id": f"thread-isolation-budget-{suffix}",
            "query": "Дохід 45000, витрати житло 15000 і їжа 9000. Проаналізуй бюджет.",
        },
    ]

    app = build_graph()
    output_sessions = []
    for session in sessions:
        config = _config(session["thread_id"])
        interrupted = app.invoke(
            _initial_state(session["query"]),
            config=config,
            interrupt_after=["executor"],
        )
        checkpoint = app.get_state(config)
        output_sessions.append(
            {
                "thread_id": session["thread_id"],
                "query": session["query"],
                "checkpoint_step": checkpoint.values["current_step"],
                "checkpoint_results_count": len(checkpoint.values["results"]),
                "checkpoint_goal": checkpoint.values["goal"],
                "interrupted_goal": interrupted["goal"],
            }
        )

    thread_ids = [session["thread_id"] for session in output_sessions]
    goals = [session["checkpoint_goal"] for session in output_sessions]
    output = {
        "thread_ids": thread_ids,
        "unique_thread_ids": len(set(thread_ids)) == len(thread_ids),
        "different_goals": len(set(goals)) == len(goals),
        "sessions": output_sessions,
    }
    output_path = ARTIFACTS_DIR / "thread_isolation_results.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"unique_thread_ids: {output['unique_thread_ids']}")
    print(f"different_goals: {output['different_goals']}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
