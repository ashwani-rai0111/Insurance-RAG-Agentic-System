import json
import math
from pathlib import Path

from langchain_core.documents import Document

from evaluation.schemas import GoldenTestCase, RetrievalEvalResult

GOLDEN_DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"


def load_golden_dataset(path: Path | None = None) -> list[GoldenTestCase]:
    dataset_path = path or GOLDEN_DATASET_PATH
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    return [GoldenTestCase.model_validate(item) for item in raw]


def _doc_text_blob(doc: Document) -> tuple[str, str, str]:
    metadata = doc.metadata or {}
    entity_id = str(metadata.get("entity_id", "")).lower()
    document_id = str(metadata.get("document_id", "")).lower()
    content = (doc.page_content or "").lower()
    return entity_id, document_id, content


def gold_entity_ids_in_doc(doc: Document, gold_ids: list[str]) -> set[str]:
    """Return gold entity IDs that this chunk covers."""
    entity_id, document_id, content = _doc_text_blob(doc)
    found: set[str] = set()
    for eid in gold_ids:
        eid_lower = eid.lower()
        if not eid_lower:
            continue
        if entity_id == eid_lower or eid_lower in document_id or eid_lower in content:
            found.add(eid_lower)
    return found


def chunk_is_relevant(doc: Document, test: GoldenTestCase) -> bool:
    if test.relevant_entity_ids:
        return bool(gold_entity_ids_in_doc(doc, test.relevant_entity_ids))

    if not test.keywords:
        return False

    content = (doc.page_content or "").lower()
    return all(keyword.lower() in content for keyword in test.keywords)


def keyword_coverage_in_results(docs: list[Document], keywords: list[str]) -> float:
    if not keywords:
        return 0.0
    combined = " ".join(doc.page_content.lower() for doc in docs)
    found = sum(1 for kw in keywords if kw.lower() in combined)
    return (found / len(keywords)) * 100.0


def compute_mrr(relevances: list[bool]) -> float:
    for i, rel in enumerate(relevances):
        if rel:
            return 1.0 / (i + 1)
    return 0.0


def compute_dcg(relevances: list[bool]) -> float:
    return sum((1.0 / math.log2(i + 2)) if rel else 0.0 for i, rel in enumerate(relevances))


def compute_ndcg(relevances: list[bool]) -> float:
    dcg = compute_dcg(relevances)
    ideal = sorted(relevances, reverse=True)
    idcg = compute_dcg(ideal)
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def compute_precision_at_k(relevances: list[bool], k: int) -> float:
    top = relevances[:k]
    if not top:
        return 0.0
    return sum(1 for r in top if r) / k


def compute_recall_at_k(relevances: list[bool], k: int) -> float:
    """Binary hit-rate: 1 if any relevant doc appears in top-K, else 0."""
    top = relevances[:k]
    return 1.0 if any(top) else 0.0


def compute_entity_recall_at_k(docs: list[Document], test: GoldenTestCase, k: int) -> float:
    """Fraction of gold entity IDs found in the top-k chunks."""
    top_docs = docs[:k]
    gold_ids = [eid for eid in test.relevant_entity_ids if eid]
    if not gold_ids:
        relevances = [chunk_is_relevant(doc, test) for doc in top_docs]
        return compute_recall_at_k(relevances, k)

    found: set[str] = set()
    for doc in top_docs:
        found |= gold_entity_ids_in_doc(doc, gold_ids)
    return len(found) / len({eid.lower() for eid in gold_ids})


def evaluate_retrieval(docs: list[Document], test: GoldenTestCase, k: int) -> RetrievalEvalResult:
    top_docs = docs[:k]
    relevances = [chunk_is_relevant(doc, test) for doc in top_docs]

    return RetrievalEvalResult(
        mrr=compute_mrr(relevances),
        ndcg=compute_ndcg(relevances),
        precision_at_k=compute_precision_at_k(relevances, k),
        recall_at_k=compute_entity_recall_at_k(docs, test, k),
        keyword_coverage=keyword_coverage_in_results(top_docs, test.keywords),
        k=k,
    )
