from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.agent.graph import build_agent_graph, route_after_classify, route_after_grade, route_after_verify
from app.agent.nodes import classify_query, generate_answer, grade_documents
from app.agent.state import AgentState
from app.ingestion.pipeline import IngestionPipeline

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def _mock_llm(responses: list[str]):
    mock = MagicMock()
    mock.invoke.side_effect = [AIMessage(content=r) for r in responses]
    return mock


def test_route_after_classify():
    assert route_after_classify({"route": "needs_clarification"}) == "rewrite_query"
    assert route_after_classify({"route": "greeting_or_meta"}) == "direct_answer"
    assert route_after_classify({"route": "out_of_scope"}) == "out_of_scope_answer"
    assert route_after_classify({"route": "factual_lookup"}) == "retrieve"


def test_route_after_grade_with_documents():
    state: AgentState = {
        "graded_documents": [Document(page_content="test")],
        "retrieval_retries": 0,
    }
    assert route_after_grade(state) == "generate_answer"


def test_route_after_grade_retries():
    state: AgentState = {
        "graded_documents": [],
        "retrieval_retries": 0,
    }
    assert route_after_grade(state) == "retry_retrieve"


def test_route_after_verify():
    assert route_after_verify({"citations_valid": True}) == "__end__"
    assert route_after_verify({"citations_valid": False, "verification_retries": 0}) == "generate_answer"


def test_route_after_verify_max_retries():
    assert route_after_verify({"citations_valid": False, "verification_retries": 2}) == "__end__"
    assert route_after_verify({"citations_valid": False, "verification_retries": 1}) == "generate_answer"


@patch("app.agent.nodes._get_llm")
def test_classify_query(mock_get_llm):
    mock_get_llm.return_value = _mock_llm(["factual_lookup"])

    result = classify_query({"question": "What is the PTO policy?"})
    assert result["route"] == "factual_lookup"


@patch("app.agent.nodes._get_llm")
def test_classify_query_overrides_wrong_out_of_scope(mock_get_llm):
    mock_get_llm.return_value = _mock_llm(["out_of_scope"])

    result = classify_query({"question": "Who are the top 5 best employees?"})
    assert result["route"] == "factual_lookup"


@patch("app.agent.nodes._get_llm")
def test_grade_documents_filters_low_relevance(mock_get_llm):
    docs = [
        Document(page_content="PTO rollover policy allows 5 days", metadata={"source_id": "a"}),
        Document(page_content="Unrelated cafeteria menu", metadata={"source_id": "b"}),
    ]
    mock_get_llm.return_value = _mock_llm(["0.9", "0.1"])

    result = grade_documents({
        "question": "Can I roll over PTO?",
        "documents": docs,
    })

    assert len(result["graded_documents"]) == 1
    assert result["graded_documents"][0].metadata["grade_score"] == 0.9


@patch("app.agent.nodes._get_llm")
def test_generate_answer(mock_get_llm):
    docs = [
        Document(
            page_content="Employees may roll over up to 5 unused PTO days.",
            metadata={"source_id": "doc1", "filename": "hr_policy.txt", "page": 1},
        )
    ]
    mock_get_llm.return_value = _mock_llm([
        "Employees may roll over up to 5 unused PTO days per year."
    ])

    result = generate_answer({
        "question": "Can I roll over PTO?",
        "graded_documents": docs,
    })

    assert "5" in result["answer"]
    assert len(result["sources"]) == 1
    assert result["sources"][0]["document"] == "hr_policy.txt"


def test_agent_graph_compiles():
    graph = build_agent_graph()
    assert graph is not None


@patch("app.agent.nodes._get_llm")
def test_end_to_end_agent_with_ingested_docs(mock_get_llm, isolated_data_dirs):
    pipeline = IngestionPipeline()
    pipeline.ingest_file(SAMPLE_DIR / "hr_policy.txt", department="HR", doc_type="policy")

    mock_get_llm.return_value = _mock_llm([
        "factual_lookup",       # classify
        "0.85",                 # grade doc 1
        "0.3",                  # grade doc 2 (if any)
        "0.2",                  # grade doc 3 (if any)
        "Employees may roll over up to 5 unused PTO days into the next calendar year.",
        "yes",                  # verify citations
    ])

    from app.agent.graph import run_agent

    result = run_agent("Can I roll over unused PTO?", department="HR")

    assert result["answer"]
    assert result["route"] == "factual_lookup"
    assert isinstance(result["sources"], list)
