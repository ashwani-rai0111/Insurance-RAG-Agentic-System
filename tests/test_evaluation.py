from unittest.mock import patch

from langchain_core.documents import Document

from evaluation.ragas_eval import answer_looks_like_refusal, evaluate_all_ragas
from evaluation.retrieval_metrics import (
    chunk_is_relevant,
    compute_entity_recall_at_k,
    compute_mrr,
    compute_ndcg,
    compute_precision_at_k,
    compute_recall_at_k,
    evaluate_retrieval,
    keyword_coverage_in_results,
)
from evaluation.schemas import GoldenTestCase


def _test_case(**kwargs) -> GoldenTestCase:
    defaults = {
        "question": "Who won?",
        "keywords": ["Frank Miller"],
        "reference_answer": "Frank Miller won.",
        "category": "award_lookup",
        "relevant_entity_ids": ["EMP016"],
        "expected_route": "factual_lookup",
        "should_refuse": False,
    }
    defaults.update(kwargs)
    return GoldenTestCase(**defaults)


def test_mrr_first_rank():
    assert compute_mrr([True, False, False]) == 1.0
    assert compute_mrr([False, True, False]) == 0.5
    assert compute_mrr([False, False, False]) == 0.0


def test_ndcg_perfect():
    assert compute_ndcg([True, False]) == 1.0


def test_precision_recall_at_k():
    rel = [True, False, True, False, False]
    assert compute_precision_at_k(rel, 5) == 0.4
    assert compute_recall_at_k(rel, 5) == 1.0
    assert compute_recall_at_k([False, False], 2) == 0.0


def test_keyword_coverage():
    docs = [Document(page_content="Frank Miller won the Top Sales Performer award in 2024")]
    coverage = keyword_coverage_in_results(docs, ["Frank Miller", "Top Sales Performer", "2024"])
    assert coverage == 100.0


def test_entity_id_is_primary_relevance():
    test = _test_case(relevant_entity_ids=["EMP016"], keywords=["Frank Miller"])
    hit = Document(page_content="Unrelated text EMP016", metadata={"entity_id": "EMP016"})
    miss = Document(page_content="Frank Miller mentioned but wrong person", metadata={"entity_id": "EMP001"})
    assert chunk_is_relevant(hit, test) is True
    assert chunk_is_relevant(miss, test) is False


def test_keywords_only_when_no_entity_ids():
    test = _test_case(relevant_entity_ids=[], keywords=["Frank Miller"])
    doc = Document(page_content="Frank Miller won the award", metadata={"entity_id": "X"})
    assert chunk_is_relevant(doc, test) is True


def test_entity_recall_at_k():
    test = _test_case(relevant_entity_ids=["EMP016", "AWD004"])
    docs = [
        Document(page_content="winner EMP016", metadata={"entity_id": "EMP016"}),
        Document(page_content="unrelated", metadata={"entity_id": "EMP001"}),
    ]
    assert compute_entity_recall_at_k(docs, test, k=2) == 0.5


def test_evaluate_retrieval_with_relevant_doc():
    test = _test_case()
    docs = [
        Document(page_content="Unrelated content", metadata={"entity_id": "X"}),
        Document(
            page_content="Frank Miller won the award",
            metadata={"entity_id": "EMP016"},
        ),
    ]
    result = evaluate_retrieval(docs, test, k=2)
    assert result.mrr == 0.5
    assert result.recall_at_k == 1.0


def test_load_golden_dataset():
    from evaluation.retrieval_metrics import load_golden_dataset

    tests = load_golden_dataset()
    assert len(tests) >= 40
    assert all(t.question and t.reference_answer for t in tests)
    assert any(t.should_refuse for t in tests)
    assert any(t.category == "multi_hop" for t in tests)
    assert any(t.expected_route == "out_of_scope" for t in tests)


def test_answer_looks_like_refusal():
    assert answer_looks_like_refusal(
        "I don't have enough information in the knowledge base to answer that."
    )
    assert not answer_looks_like_refusal("Frank Miller won the Top Sales Performer award in 2024.")


def test_evaluate_all_ragas_with_mocks():
    test = _test_case(
        question="Who won?",
        expected_route="factual_lookup",
        should_refuse=False,
    )
    traces = [
        (
            test,
            {
                "question": test.question,
                "answer": "Frank Miller won the award.",
                "retrieved_contexts": ["Frank Miller (EMP016) won AWD004."],
                "reference": test.reference_answer,
                "route": "factual_lookup",
                "citations_valid": True,
                "latency_ms": 12.5,
            },
        )
    ]
    ragas_rows = [
        {
            "faithfulness": 0.9,
            "answer_relevancy": 0.8,
            "context_precision": 0.7,
            "context_recall": 0.6,
            "factual_correctness": 0.85,
        }
    ]

    results = list(evaluate_all_ragas(traces=traces, ragas_rows=ragas_rows))
    assert len(results) == 1
    _, result, progress = results[0]
    assert progress == 1.0
    assert result.faithfulness == 0.9
    assert result.route_match is True
    assert result.refusal_correct is True
    assert result.citations_valid is True
    assert result.latency_ms == 12.5


@patch("evaluation.ragas_eval._run_ragas")
def test_evaluate_all_ragas_calls_runner(mock_run_ragas):
    refuse_test = _test_case(should_refuse=True, expected_route="out_of_scope")
    traces = [
        (
            refuse_test,
            {
                "question": refuse_test.question,
                "answer": "I don't have enough information in the knowledge base to answer that.",
                "retrieved_contexts": [],
                "reference": refuse_test.reference_answer,
                "route": "out_of_scope",
                "citations_valid": False,
                "latency_ms": 3.0,
            },
        )
    ]
    mock_run_ragas.return_value = [{"faithfulness": 1.0}]

    results = list(evaluate_all_ragas(traces=traces))
    assert mock_run_ragas.called
    _, result, _ = results[0]
    assert result.refused is True
    assert result.refusal_correct is True
    assert result.route_match is True
    assert result.faithfulness == 1.0
