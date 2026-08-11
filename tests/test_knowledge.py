"""Тести локальної бази знань для Agentic RAG."""

from knowledge import KNOWLEDGE_DOCUMENTS, search_knowledge


def test_knowledge_base_has_required_document_count() -> None:
    assert len(KNOWLEDGE_DOCUMENTS) >= 8


def test_search_knowledge_returns_dti_result() -> None:
    result = search_knowledge.invoke({"query": "DTI кредитне навантаження", "n_results": 3})

    assert "DTI" in result
    assert "доход" in result
