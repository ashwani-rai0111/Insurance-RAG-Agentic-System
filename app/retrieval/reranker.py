import logging
from functools import lru_cache

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from app.config import settings
from app.retrieval.timing import time_stage

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(settings.reranker_model)


def rerank_documents(query: str, documents: list[Document], top_k: int | None = None) -> list[Document]:
    if not documents:
        return []

    top_k = top_k or settings.top_k_rerank
    with time_stage("retrieve.reranker_load"):
        reranker = get_reranker()
    pairs = [[query, doc.page_content] for doc in documents]
    with time_stage("retrieve.rerank"):
        scores = reranker.predict(pairs)
    logger.info("retrieval rerank candidates=%d top_k=%d", len(documents), top_k)

    scored = list(zip(documents, scores, strict=True))
    scored.sort(key=lambda x: x[1], reverse=True)

    reranked: list[Document] = []
    for doc, score in scored[:top_k]:
        doc.metadata["rerank_score"] = float(score)
        reranked.append(doc)

    return reranked


def warmup_reranker() -> None:
    reranker = get_reranker()
    reranker.predict([["warmup", "warmup"]])
