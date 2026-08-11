"""Демонстрація file-backed SqliteSaver і resume за thread_id.

Скрипт навмисно зупиняє граф після першого executor-кроку, створює новий
екземпляр графа і продовжує виконання з того самого checkpoint.
"""

import json
from uuid import uuid4

from langchain_core.runnables import RunnableConfig

from config import ARTIFACTS_DIR, CHECKPOINT_DB_PATH, get_settings
from plan_execute import _initial_state, build_graph


def main() -> None:
    """Запустити демонстрацію persistence."""
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    thread_id = f"persistence-demo-{uuid4().hex[:8]}"
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": get_settings().recursion_limit,
    }
    query = (
        "Порахуй кредит 300000 під 18% на 36 місяців, знайди правило про переплату "
        "і дай короткий висновок."
    )

    first_app = build_graph()
    interrupted = first_app.invoke(
        _initial_state(query),
        config=config,
        interrupt_after=["executor"],
    )
    print("Після першого запуску:")
    print(f"- SQLite файл: {CHECKPOINT_DB_PATH}")
    print(f"- thread_id: {thread_id}")
    print(f"- виконано кроків: {interrupted['current_step']}")
    print(f"- результатів: {len(interrupted['results'])}")

    second_app = build_graph()
    resumed = second_app.invoke(None, config=config)
    print("\nПісля resume новим екземпляром графа:")
    print(f"- completed: {resumed['completed']}")
    print(f"- виконано кроків: {resumed['current_step']} з {len(resumed['plan'])}")
    print(f"- final_answer: {resumed['final_answer']}")
    output = {
        "thread_id": thread_id,
        "checkpoint_db": str(CHECKPOINT_DB_PATH),
        "after_first_run": {
            "current_step": interrupted["current_step"],
            "results_count": len(interrupted["results"]),
            "completed": interrupted["completed"],
        },
        "after_resume": {
            "completed": resumed["completed"],
            "current_step": resumed["current_step"],
            "plan_length": len(resumed["plan"]),
            "final_answer": resumed["final_answer"],
        },
    }
    output_path = ARTIFACTS_DIR / "persistence_results.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"- saved: {output_path}")


if __name__ == "__main__":
    main()
