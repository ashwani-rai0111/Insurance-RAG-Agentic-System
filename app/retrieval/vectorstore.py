import shutil
from functools import lru_cache
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config import settings
from app.retrieval.embeddings import get_embeddings


COLLECTION_NAME = "corpkb_documents"


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    settings.chroma_path.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_path),
    )


def clear_vectorstore() -> None:
    """Remove all vectors and reset the cached Chroma client."""
    from app.retrieval import embeddings as emb_mod
    from app.retrieval import reranker as rerank_mod

    get_vectorstore.cache_clear()
    emb_mod.get_embeddings.cache_clear()
    rerank_mod.get_reranker.cache_clear()

    if settings.chroma_path.exists():
        shutil.rmtree(settings.chroma_path)
    settings.chroma_path.mkdir(parents=True, exist_ok=True)


def add_documents(chunks: list[Document]) -> int:
    if not chunks:
        return 0
    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)
    return len(chunks)


def similarity_search(
    query: str,
    *,
    k: int | None = None,
    department: str | None = None,
) -> list[Document]:
    k = k or settings.top_k_retrieve
    vectorstore = get_vectorstore()

    if department:
        return vectorstore.similarity_search(
            query,
            k=k,
            filter={"department": department},
        )
    return vectorstore.similarity_search(query, k=k)


def list_documents_metadata() -> list[dict[str, Any]]:
    vectorstore = get_vectorstore()
    collection = vectorstore._collection
    result = collection.get(include=["metadatas"])

    seen: dict[str, dict[str, Any]] = {}
    for metadata in result.get("metadatas") or []:
        if not metadata:
            continue
        doc_id = metadata.get("document_id")
        if not doc_id or doc_id in seen:
            continue
        seen[doc_id] = {
            "document_id": doc_id,
            "filename": metadata.get("filename", "unknown"),
            "department": metadata.get("department") or None,
            "doc_type": metadata.get("doc_type") or None,
            "entity_type": metadata.get("entity_type") or None,
            "uploaded_at": metadata.get("uploaded_at"),
            "chunks_created": 0,
        }

    for metadata in result.get("metadatas") or []:
        if metadata and metadata.get("document_id") in seen:
            seen[metadata["document_id"]]["chunks_created"] += 1

    return list(seen.values())


def get_vector_stats() -> dict:
    vectorstore = get_vectorstore()
    collection = vectorstore._collection
    result = collection.get(include=["metadatas"])
    metadatas = result.get("metadatas") or []

    by_entity_type: dict[str, int] = {}
    for metadata in metadatas:
        if not metadata:
            continue
        entity_type = metadata.get("entity_type") or metadata.get("doc_type") or "unknown"
        by_entity_type[entity_type] = by_entity_type.get(entity_type, 0) + 1

    return {
        "total_chunks": len(metadatas),
        "by_entity_type": by_entity_type,
    }
