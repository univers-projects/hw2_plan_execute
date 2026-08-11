# Plan-and-Execute агент для фінансового планування

## 1. Опис проєкту

Побудовано LangGraph-агента з архітектурою Plan-and-Execute для задач особистого
фінансового планування. На відміну від ReAct-агента з HW1, цей агент спочатку
формує повний план, потім виконує його по одному кроку і після кожного кроку
перевіряє, чи план ще актуальний.

Проєкт реалізує три додаткові production-механізми з умови HW2:

- **Persistence:** стан графа зберігається у файловий SQLite checkpoint
  `agent_state.db` через `SqliteSaver`.
- **Agentic RAG:** агент має локальну ChromaDB базу знань і сам вирішує, коли
  викликати `search_knowledge`.
- **Human-in-the-Loop:** ризикові фінансові дії зупиняють граф через
  `interrupt()` і продовжуються через `Command(resume=...)`.

LLM-провайдер — OpenRouter через OpenAI-сумісний `ChatOpenAI`. Planner, executor
і replanner можуть використовувати окремі моделі та temperature з `.env`.

## 2. Доменна задача

- **Домен:** особисті фінанси.
- **Типові запити:** розрахунок кредитного платежу, оцінка переплати, аналіз
  бюджету, оцінка доступності кредиту за доходом і DTI, пояснення фінансових
  правил через RAG.
- **Успадковано з HW1:** чисті фінансові формули з `calculations.py` і 4
  Pydantic-validated tools з `tools.py`.

Інструменти:

- `calculate_loan_payment` — ануїтетний платіж, повна сума виплат і переплата.
- `calculate_savings_growth` — накопичення зі складним відсотком.
- `analyze_budget` — профіцит бюджету, частки витрат і попередження.
- `calculate_loan_affordability` — максимальна сума кредиту за DTI.
- `search_knowledge` — пошук у локальній ChromaDB базі знань.
- `request_risky_financial_approval` — HITL approval tool для ризикових дій.

## 3. Архітектура

Основний граф у `plan_execute.py`:

```text
START -> planner -> executor -> replanner -> executor або END
```

- `planner` приймає запит користувача і через
  `with_structured_output(Plan)` генерує `goal` та список `steps`.
- `executor` бере `current_step`, викликає потрібні tools і додає результат у
  `results`.
- `replanner` через `with_structured_output(ReplanDecision)` вирішує:
  `continue`, `replan` або `finish`.

Structured output моделі:

- `Plan(goal: str, steps: list[str])`
- `ReplanDecision(action, updated_steps, reasoning, final_answer)`

Стан графа:

- `messages` — історія LangChain-повідомлень;
- `goal` — ціль плану;
- `plan` — список кроків;
- `current_step` — індекс наступного кроку;
- `results` — результати виконаних кроків;
- `replan_attempts` — лічильник перепланувань;
- `completed` і `final_answer` — фінальний статус.

Захисти:

| Механізм | Значення | Реалізація |
|---|---:|---|
| `MAX_PLAN_STEPS` | 6 | обрізає занадто довгі плани |
| `RECURSION_LIMIT` | 30 | LangGraph recursion limit |
| `MAX_REPLANS` | 2 | не дає replanner нескінченно змінювати план |
| fallback final answer | так | якщо план вичерпано або ліміт replan досягнуто |

## 4. Persistence

У `build_graph()` підключено файловий checkpoint:

```python
SqliteSaver(sqlite3.connect(CHECKPOINT_DB_PATH, check_same_thread=False))
```

`demo_persistence.py` навмисно зупиняє граф після першого `executor` через
`interrupt_after=["executor"]`, створює новий екземпляр графа і продовжує
виконання за тим самим `thread_id`.

Результат збережено в `artifacts/persistence_results.json`:

- після першого запуску: `current_step = 1`, `results_count = 1`;
- після resume: `completed = true`.

Окремо `demo_thread_isolation.py` запускає дві сесії з різними `thread_id` і
підтверджує, що checkpoint-и не змішуються. Результат:
`artifacts/thread_isolation_results.json`.

## 5. Agentic RAG

`knowledge.py` створює persistent ChromaDB у `chroma_db/` і наповнює її 8
документами про:

- DTI;
- фінансову подушку;
- правило 50/30/20;
- ануїтетний кредит;
- ризик високої ставки;
- перший внесок;
- складний відсоток;
- ризикові фінансові рішення.

Для стабільного локального запуску використовується власна hashing embedding
function без ONNX/CoreML-залежності. Це лишає ChromaDB persistent, але прибирає
платформні проблеми з default embedding model.

У `artifacts/demo_results.json` RAG підтверджено двома кейсами:

- `budget_affordability`: tools включають `search_knowledge`;
- `knowledge_only`: tools включають тільки `search_knowledge`.

## 6. Human-in-the-Loop

`hitl.py` містить risky tool `request_risky_financial_approval`. Він викликає:

```python
interrupt({
    "type": "risky_financial_approval",
    "decision": ...,
    "amount": ...,
    "risk_reason": ...,
})
```

`demo_hitl.py` демонструє два сценарії:

- approve: `status = "approved"`, `action_executed = true`;
- reject: `status = "rejected"`, `action_executed = false`.

Результат збережено в `artifacts/hitl_results.json`. Reject-сценарій не виконує
risky action, що прямо покриває вимогу завдання.

## 7. Інструкція запуску

Проєкт використовує Python 3.12 і `uv`.

```bash
uv sync
cp .env.example .env
```

У `.env` потрібно задати ключ OpenRouter:

```env
OPENROUTER_API_KEY=...
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
MODEL=openai/gpt-5.6-luna

PLANNER_MODEL=openai/gpt-5.6-luna
EXECUTOR_MODEL=openai/gpt-5.6-luna
REPLANNER_MODEL=openai/gpt-5.6-luna

PLANNER_TEMPERATURE=0.1
EXECUTOR_TEMPERATURE=0.0
REPLANNER_TEMPERATURE=0.0

MAX_PLAN_STEPS=6
RECURSION_LIMIT=30
MAX_REPLANS=2
```

Основні команди:

```bash
uv run python demo_agent.py                 # 1 швидкий end-to-end кейс
uv run python demo_agent.py --limit 0       # усі agentic demo cases
uv run python demo_persistence.py           # resume з SqliteSaver
uv run python demo_thread_isolation.py      # незалежність thread_id
uv run python demo_hitl.py                  # approve/reject HITL
uv run pytest -q
uv run ruff check .
uv run mypy .
```

## 8. Результати Демонстрацій

Останній `artifacts/demo_results.json` містить 3 успішні end-to-end кейси:

| Case | Status | Tools | RAG | HITL |
|---|---|---|---|---|
| `loan_calculation` | `success` | `calculate_loan_payment` | ні | ні |
| `budget_affordability` | `success` | `calculate_loan_payment`, `analyze_budget`, `calculate_loan_affordability`, `search_knowledge` | так | ні |
| `knowledge_only` | `success` | `search_knowledge` | так | ні |

Persistence artifacts:

- `artifacts/persistence_results.json` — resume після зупинки посеред плану;
- `artifacts/thread_isolation_results.json` — різні `thread_id` мають різні
  goals і незалежні checkpoint-и.

HITL artifact:

- `artifacts/hitl_results.json` — approve виконує risky action, reject не
  виконує risky action.

## 9. Аналіз Результатів

**Чи правильно агент обирав tools?**

Так. У `loan_calculation` агент використав тільки `calculate_loan_payment`, бо
запит вимагав точного числового розрахунку. У `budget_affordability` агент
порахував кредитний платіж через `calculate_loan_payment`, бюджет через
`analyze_budget`, орієнтовне DTI-навантаження через `calculate_loan_affordability`,
а для інтерпретації DTI/ризику звернувся до `search_knowledge`.
У `knowledge_only` агент не викликав фінансові калькулятори і використав тільки
RAG, бо запит був пояснювальним.

**Як працює replanning?**

Replanner отримує результати кожного кроку й може продовжити план, змінити
решту кроків або завершити. На практиці додано `MAX_REPLANS`, тому модель не
може нескінченно переплановувати складний запит. Якщо всі кроки вже виконані,
граф примусово фіналізує відповідь.

**Що показала persistence?**

`demo_persistence.py` доводить, що стан не живе лише в пам'яті Python-процесу:
перший graph instance зупиняється після `executor`, другий graph instance
продовжує з `agent_state.db` за тим самим `thread_id`.

**Що показала HITL-демонстрація?**

Перед ризиковою фінансовою дією граф повертає interrupt payload із деталями.
Approve продовжує виконання risky action. Reject завершує сценарій без risky
action. Це видно з `action_executed` у `artifacts/hitl_results.json`.

## 10. Висновки Та Обмеження

Що працює добре:

- архітектура `planner -> executor -> replanner` реалізована окремими вузлами;
- structured outputs дають програмно оброблювані `Plan` і `ReplanDecision`;
- фінансові tools детерміновані й покриті unit-тестами;
- RAG працює локально через persistent ChromaDB;
- SQLite checkpoint дозволяє resume і незалежні `thread_id`;
- HITL approve/reject відтворюється детерміновано.

Обмеження:

- реальні LLM-запуски можуть відрізнятись за планом і latency;
- фінансові розрахунки оцінні: не враховують комісії, страхування, податки,
  інфляцію та індивідуальні умови банку;
- ChromaDB використовує просту hashing embedding function для стабільності
  локального запуску, а не semantic embedding model;
- основний HITL end-to-end у full agent залежить від того, чи planner включить
  risky approval step; тому approve/reject продемонстровано окремим
  детермінованим LangGraph demo на тому самому risky tool.

## 11. Відповідність Критеріям завдання

| Критерій | Де підтверджено |
|---|---|
| Planner генерує `Plan(goal, steps)` | `plan_execute.py`, `Plan`, `with_structured_output` |
| Executor виконує кроки через tools | `executor_node`, `artifacts/demo_results.json` |
| Replanner приймає `ReplanDecision` | `plan_execute.py`, `ReplanDecision` |
| 3-4 tools з Pydantic-схемами | `tools.py`, `tests/test_tools.py` |
| File-backed `SqliteSaver` | `plan_execute.py`, `agent_state.db` |
| Resume після перезапуску | `demo_persistence.py`, `artifacts/persistence_results.json` |
| Незалежність `thread_id` | `demo_thread_isolation.py`, `artifacts/thread_isolation_results.json` |
| ChromaDB з ≥8 документів | `knowledge.py`, `tests/test_knowledge.py`, `chroma_db/` |
| `search_knowledge` повертає релевантні результати | `tests/test_knowledge.py`, `artifacts/demo_results.json` |
| Agentic RAG decision | `used_rag: true` у `artifacts/demo_results.json` |
| HITL interrupt/resume | `hitl.py`, `demo_hitl.py` |
| Approve виконує risky action | `artifacts/hitl_results.json`, `action_executed: true` |
| Reject не виконує risky action | `artifacts/hitl_results.json`, `action_executed: false` |

## 12. Структура Файлів

| Файл | Призначення |
|---|---|
| `plan_execute.py` | основний Plan-and-Execute граф |
| `tools.py` | фінансові tools з Pydantic-схемами |
| `calculations.py` | чиста фінансова математика |
| `knowledge.py` | ChromaDB, documents, `search_knowledge` |
| `hitl.py` | risky approval tool з `interrupt()` |
| `llm.py` | створення `ChatOpenAI` клієнта |
| `config.py` | налаштування через `.env` |
| `demo_agent.py` | end-to-end agentic cases |
| `demo_persistence.py` | resume з `SqliteSaver` |
| `demo_thread_isolation.py` | незалежність `thread_id` |
| `demo_hitl.py` | approve/reject HITL сценарії |
| `tests/` | детерміновані unit-тести |
| `artifacts/` | JSON-результати демонстрацій |
| `agent_state.db` | SQLite checkpoint file |
| `chroma_db/` | persistent ChromaDB vector store |

## 13. Submission Checklist

Для здачі в репозиторії/архіві мають бути:

- повний Python-код проєкту;
- `README.md` з архітектурою, запуском, RAG, HITL і аналізом;
- `agent_state.db`;
- `chroma_db/`;
- `artifacts/demo_results.json`;
- `artifacts/persistence_results.json`;
- `artifacts/thread_isolation_results.json`;
- `artifacts/hitl_results.json`;
- `.env.example` без реальних секретів.
