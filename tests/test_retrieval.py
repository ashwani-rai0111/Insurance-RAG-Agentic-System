from pathlib import Path

from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.reranker import rerank_documents
from app.retrieval.vectorstore import add_documents, list_documents_metadata, similarity_search

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def _ingest_sample(filename: str, department: str = "HR"):
    pipeline = IngestionPipeline()
    return pipeline.ingest_file(SAMPLE_DIR / filename, department=department, doc_type="policy")


def test_similarity_search_returns_results(isolated_data_dirs):
    _ingest_sample("hr_policy.txt")

    results = similarity_search("paid time off rollover", k=5)
    assert len(results) >= 1
    assert any("PTO" in doc.page_content or "roll over" in doc.page_content.lower() for doc in results)


def test_department_filter(isolated_data_dirs):
    _ingest_sample("hr_policy.txt", department="HR")
    _ingest_sample("it_security_policy.txt", department="IT")

    hr_results = similarity_search("VPN access", k=5, department="HR")
    it_results = similarity_search("VPN access", k=5, department="IT")

    assert all(doc.metadata.get("department") == "HR" for doc in hr_results)
    assert all(doc.metadata.get("department") == "IT" for doc in it_results)


def test_reranker_orders_by_relevance(isolated_data_dirs):
    _ingest_sample("expense_policy.txt", department="Finance")

    docs = similarity_search("expense report over 500 dollars approval", k=5)
    reranked = rerank_documents("expense report over 500 dollars approval", docs, top_k=3)

    assert len(reranked) <= 3
    assert all("rerank_score" in doc.metadata for doc in reranked)
    scores = [doc.metadata["rerank_score"] for doc in reranked]
    assert scores == sorted(scores, reverse=True)


def test_list_documents_metadata(isolated_data_dirs):
    result = _ingest_sample("onboarding_sop.txt", department="HR")

    docs = list_documents_metadata()
    assert len(docs) == 1
    assert docs[0]["document_id"] == result["document_id"]
    assert docs[0]["filename"] == "onboarding_sop.txt"
    assert docs[0]["chunks_created"] >= 1


def test_add_empty_documents():
    assert add_documents([]) == 0
