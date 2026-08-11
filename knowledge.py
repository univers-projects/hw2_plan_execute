"""Локальна база знань для Agentic RAG на ChromaDB.

База містить короткі фінансові довідки, які агент може шукати через
`search_knowledge`, коли задачі потрібні правила, критерії або пояснення.
"""

import hashlib
import logging
import math
import re
from collections.abc import Sequence
from typing import Any, cast

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from config import CHROMA_DB_PATH

logging.getLogger("chromadb.telemetry.product.posthog").disabled = True

COLLECTION_NAME = "financial_planning_knowledge_v2"
EMBEDDING_DIMENSIONS = 256

KNOWLEDGE_DOCUMENTS: list[str] = [
    (
        "DTI, або debt-to-income, показує частку місячного доходу, яка йде на кредитні "
        "платежі. Консервативний орієнтир для всіх боргів — до 35-40% доходу."
    ),
    (
        "Фінансова подушка безпеки зазвичай має покривати 3-6 місяців базових витрат. "
        "Для нестабільного доходу краще планувати ближче до 6-9 місяців."
    ),
    (
        "Правило 50/30/20 ділить дохід на потреби, бажання та накопичення. Його варто "
        "використовувати як орієнтир, а не як жорстку норму."
    ),
    (
        "Ануїтетний кредит має однаковий щомісячний платіж, але на початку більша частка "
        "платежу йде на відсотки, а наприкінці — на тіло кредиту."
    ),
    (
        "Висока річна ставка різко збільшує переплату на довгих строках. Порівнювати "
        "кредити треба за щомісячним платежем, загальною виплатою та переплатою."
    ),
    (
        "Перший внесок зменшує суму кредиту, платіж і переплату. Для іпотеки більший "
        "перший внесок також може покращити умови схвалення."
    ),
    (
        "Регулярні внески зі складним відсотком працюють краще на довгому горизонті. "
        "Час у ринку часто важливіший за спробу знайти ідеальний момент входу."
    ),
    (
        "Перед ризиковим фінансовим рішенням треба перевірити ліквідність після платежу: "
        "чи залишається профіцит бюджету та чи не руйнується подушка безпеки."
    ),
]


class HashEmbeddingFunction:
    """Проста локальна embedding-функція без ONNX та зовнішніх API."""

    def __call__(self, input: Sequence[str]) -> list[list[float]]:
        return [_embed_text(text) for text in input]


def _embed_text(text: str) -> list[float]:
    """Перетворити текст у нормалізований hashing vector."""
    vector = [0.0] * EMBEDDING_DIMENSIONS
    tokens = re.findall(r"[\w']+", text.lower(), flags=re.UNICODE)
    features = list(tokens)

    for token in tokens:
        if len(token) >= 4:
            features.extend(token[index : index + 4] for index in range(len(token) - 3))

    for feature in features:
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % EMBEDDING_DIMENSIONS
        vector[index] += 1.0

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


class KnowledgeSearchInput(BaseModel):
    """Параметри пошуку у фінансовій базі знань."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(description="Питання або тема для пошуку у базі знань")
    n_results: int = Field(default=3, ge=1, le=5, description="Кількість результатів")

    @field_validator("query")
    @classmethod
    def query_is_not_empty(cls, value: str) -> str:
        if not value:
            raise ValueError("Запит до бази знань не може бути порожнім")
        return value


def _get_collection() -> Any:
    """Створити або відкрити persistent ChromaDB collection."""
    import chromadb
    from chromadb.config import Settings

    CHROMA_DB_PATH.mkdir(exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_PATH),
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=cast(Any, HashEmbeddingFunction()),
    )

    if collection.count() == 0:
        collection.add(
            documents=KNOWLEDGE_DOCUMENTS,
            ids=[f"finance_doc_{index}" for index in range(1, len(KNOWLEDGE_DOCUMENTS) + 1)],
        )

    return collection


@tool(args_schema=KnowledgeSearchInput)
def search_knowledge(query: str, n_results: int = 3) -> str:
    """Знайти фінансові правила або пояснення у локальній базі знань.

    Використовуй цей інструмент, коли потрібно пояснити правило, критерій,
    ризик або фінансовий принцип: DTI, подушка безпеки, переплата, бюджетні
    орієнтири, ризик високої ставки, перший внесок чи складний відсоток.
    Для точних числових розрахунків використовуй калькуляційні tools.
    """
    collection = _get_collection()
    results = collection.query(query_texts=[query], n_results=n_results)
    documents = results.get("documents", [[]])[0]
    return "\n".join(f"{index}. {document}" for index, document in enumerate(documents, start=1))
