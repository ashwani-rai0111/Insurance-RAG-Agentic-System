from langchain_core.documents import Document

from evaluation.retrieval_metrics import (
    compute_mrr,
    compute_ndcg,
    compute_precision_at_k,
    compute_recall_at_k,
    evaluate_retrieval,
    keyword_coverage_in_results,
)
from evaluation.schemas import GoldenTestCase


def _test_case(**kwargs) -> GoldenTestCase:
    return GoldenTestCase(**kwargs)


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


def test_evaluate_retrieval_with_relevant_doc():
    test = _test_case(
        question="Who won?",
        keywords=["Frank Miller"],
        reference_answer="Frank Miller won.",
        category="award_lookup",
        relevant_entity_ids=["EMP016"],
    )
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
    assert len(tests) >= 15
    assert all(t.question and t.reference_answer for t in tests)
