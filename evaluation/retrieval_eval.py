import logging
from collections.abc import Iterator

from app.config import settings
from app.retrieval.reranker import rerank_documents
from app.retrieval.vectorstore import similarity_search
from evaluation.retrieval_metrics import evaluate_retrieval, load_golden_dataset
from evaluation.schemas import GoldenTestCase, RetrievalEvalResult

logger = logging.getLogger(__name__)


def retrieve_for_eval(question: str, k: int | None = None) -> list:
    k = k or settings.top_k_rerank
    docs = similarity_search(question, k=settings.top_k_retrieve)
    return rerank_documents(question, docs, top_k=k)


def evaluate_all_retrieval(
    k: int | None = None,
    dataset_path=None,
) -> Iterator[tuple[GoldenTestCase, RetrievalEvalResult, float]]:
    """Yield (test_case, result, progress_fraction) for each golden test."""
    k = k or settings.top_k_rerank
    tests = load_golden_dataset(dataset_path)
    total = len(tests)

    for i, test in enumerate(tests):
        docs = retrieve_for_eval(test.question, k=k)
        result = evaluate_retrieval(docs, test, k=k)
        progress = (i + 1) / total
        logger.info(
            "Retrieval eval %d/%d [%s] MRR=%.3f nDCG=%.3f P@%d=%.3f",
            i + 1,
            total,
            test.category,
            result.mrr,
            result.ndcg,
            k,
            result.precision_at_k,
        )
        yield test, result, progress
