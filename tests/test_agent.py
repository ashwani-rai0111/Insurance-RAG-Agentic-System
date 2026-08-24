from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.agent.graph import (
    build_agent_graph,
    extract_retrieved_contexts,
    route_after_classify,
    route_after_grade,
    route_after_verify,
)
from app.agent.nodes import (
    citations_look_grounded,
    classify_query,
    execute_tools,
    generate_answer,
    grade_documents,
    verify_citations,
)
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
    assert route_after_classify({"route": "factual_lookup"}) == "execute_tools"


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


def test_extract_retrieved_contexts_prefers_graded():
    graded = [Document(page_content="graded chunk")]
    raw = [Document(page_content="raw chunk")]
    assert extract_retrieved_contexts({"graded_documents": graded, "documents": raw}) == ["graded chunk"]
    assert extract_retrieved_contexts({"documents": raw}) == ["raw chunk"]


def test_format_step_timings():
    from app.agent.graph import format_step_timings

    assert format_step_timings({"classify": 800, "grade": 2100}) == "classify 0.8s · grade 2.1s"
    assert format_step_timings({}) == ""


def test_citations_look_grounded_heuristic():
    docs = [
        Document(
            page_content="Employees may roll over up to 5 unused PTO days into the next calendar year.",
            metadata={"source_id": "hr_policy_1"},
        )
    ]
    grounded = citations_look_grounded(
        "Employees may roll over up to 5 unused PTO days into the next calendar year.",
        docs,
    )
    assert grounded is True

    refused = citations_look_grounded(
        "I don't have enough information in the knowledge base to answer that.",
        docs,
    )
    assert refused is True

    invented = citations_look_grounded(
        "The CEO is Zelda Quantum and the secret bonus is 99999 dollars.",
        docs,
    )
    assert invented is False


@patch("app.agent.nodes._get_llm")
def test_verify_citations_uses_heuristic_pass(mock_get_llm):
    docs = [
        Document(
            page_content="Employees may roll over up to 5 unused PTO days into the next calendar year.",
            metadata={"source_id": "hr_policy_1"},
        )
    ]
    result = verify_citations(
        {
            "answer": "Employees may roll over up to 5 unused PTO days into the next calendar year.",
            "graded_documents": docs,
            "verification_retries": 0,
        }
    )
    assert result["citations_valid"] is True
    mock_get_llm.assert_not_called()


@patch("app.agent.nodes.settings")
def test_verify_citations_can_be_disabled(mock_settings):
    mock_settings.enable_citation_verify = False
    result = verify_citations(
        {
            "answer": "Anything goes",
            "graded_documents": [],
            "verification_retries": 0,
        }
    )
    assert result["citations_valid"] is True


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
def test_grade_documents_filters_low_relevance(mock_get_llm, monkeypatch):
    monkeypatch.setattr("app.agent.nodes.settings.grade_parallelism", 1)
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
@patch("app.agent.nodes.run_tool")
def test_execute_tools_with_tool_calls(mock_run_tool, mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm
    mock_llm.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "lookup_structured_record",
                "args": {"query": "EMP001"},
                "id": "call_1",
            }
        ],
    )
    mock_get_llm.return_value = mock_llm
    mock_run_tool.return_value = "# Employee: Alice Johnson\nEmployee ID: EMP001"

    result = execute_tools(
        {"question": "Who is EMP001?", "department": None, "route": "needs_clarification"}
    )

    assert "lookup_structured_record" in result["tools_used"]
    assert len(result["documents"]) >= 1


@patch("app.agent.nodes._direct_retrieve")
@patch("app.agent.nodes._get_llm")
def test_execute_tools_fast_path_for_factual(mock_get_llm, mock_direct):
    mock_direct.return_value = (
        [Document(page_content="PTO policy", metadata={"source_id": "x"})],
        ["search_knowledge_base"],
    )

    result = execute_tools(
        {"question": "PTO policy?", "department": "HR", "route": "factual_lookup"}
    )

    assert result["tools_used"] == ["search_knowledge_base"]
    mock_direct.assert_called_once()
    mock_get_llm.assert_not_called()


@patch("app.agent.nodes._get_llm")
@patch("app.agent.nodes._fallback_vector_search")
def test_execute_tools_fallback_when_no_tool_calls(mock_fallback, mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm
    mock_llm.invoke.return_value = AIMessage(content="No tools needed")
    mock_get_llm.return_value = mock_llm
    mock_fallback.return_value = (
        [Document(page_content="fallback doc", metadata={"source_id": "x"})],
        ["search_knowledge_base"],
    )

    result = execute_tools(
        {"question": "PTO policy?", "department": "HR", "route": "needs_clarification"}
    )

    assert result["tools_used"] == ["search_knowledge_base"]
    assert len(result["documents"]) == 1


@patch("app.agent.nodes._get_llm")
def test_end_to_end_agent_with_ingested_docs(mock_get_llm, isolated_data_dirs):
    pipeline = IngestionPipeline()
    pipeline.ingest_file(SAMPLE_DIR / "hr_policy.txt", department="HR", doc_type="policy")

    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm

    def _invoke(prompt, *args, **kwargs):
        text = prompt if isinstance(prompt, str) else str(prompt)
        lower = text.lower()
        if "query classifier" in lower or "classify the user question" in lower:
            return AIMessage(content="factual_lookup")
        if "relevance grader" in lower:
            return AIMessage(content="0.9")
        if "citation verifier" in lower:
            return AIMessage(content="yes")
        return AIMessage(
            content="Employees may roll over up to 5 unused PTO days into the next calendar year."
        )

    mock_llm.invoke.side_effect = _invoke
    mock_get_llm.return_value = mock_llm

    from app.agent.graph import run_agent

    result = run_agent("Can I roll over unused PTO?", department="HR")

    assert result["answer"]
    assert result["route"] == "factual_lookup"
    assert isinstance(result["sources"], list)
    assert "search_knowledge_base" in result.get("tools_used", [])
    assert isinstance(result.get("retrieved_contexts"), list)
    assert "citations_valid" in result
    assert result.get("latency_ms", 0) >= 0
    assert isinstance(result.get("step_timings"), dict)
    assert "classify" in result["step_timings"]
