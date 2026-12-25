"""LlamaIndex-backed vector index for hybrid RAG retrieval (Chroma or Pinecone)."""

from __future__ import annotations

import logging
import shutil
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)

from app.config import settings
from app.retrieval.timing import time_stage

logger = logging.getLogger(__name__)

LLAMA_COLLECTION_NAME = "corpkb_llama_documents"


@lru_cache(maxsize=1)
def get_embed_model():
    if settings.uses_openai_embeddings:
        from llama_index.embeddings.openai import OpenAIEmbedding

        return OpenAIEmbedding(
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            api_key=settings.openai_api_key or None,
        )

    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(
        model_name=settings.embedding_model,
        device="cpu",
    )


@lru_cache(maxsize=1)
def get_chroma_client():
    import chromadb

    settings.llama_chroma_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(settings.llama_chroma_path))


@lru_cache(maxsize=1)
def get_chroma_vector_store():
    from llama_index.vector_stores.chroma import ChromaVectorStore

    client = get_chroma_client()
    collection = client.get_or_create_collection(name=LLAMA_COLLECTION_NAME)
    return ChromaVectorStore(chroma_collection=collection)


@lru_cache(maxsize=1)
def get_pinecone_vector_store():
    from llama_index.vector_stores.pinecone import PineconeVectorStore

    from app.retrieval.pinecone_client import get_pinecone_index

    kwargs: dict[str, Any] = {"pinecone_index": get_pinecone_index()}
    if settings.pinecone_namespace:
        kwargs["namespace"] = settings.pinecone_namespace
    return PineconeVectorStore(**kwargs)


@lru_cache(maxsize=1)
def get_vector_store():
    if settings.uses_pinecone:
        return get_pinecone_vector_store()
    return get_chroma_vector_store()


@lru_cache(maxsize=1)
def get_llama_index() -> VectorStoreIndex:
    vector_store = get_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex.from_vector_store(
        vector_store,
        storage_context=storage_context,
        embed_model=get_embed_model(),
    )


def clear_llama_store() -> None:
    """Remove LlamaIndex vector data and reset cached clients."""
    get_llama_index.cache_clear()
    get_vector_store.cache_clear()
    get_chroma_vector_store.cache_clear()
    get_pinecone_vector_store.cache_clear()
    get_chroma_client.cache_clear()
    get_embed_model.cache_clear()

    if settings.uses_pinecone:
        from app.retrieval.pinecone_client import clear_pinecone_index, reset_pinecone_cache

        clear_pinecone_index()
        reset_pinecone_cache()
        return

    if settings.llama_chroma_path.exists():
        shutil.rmtree(settings.llama_chroma_path)
    settings.llama_chroma_path.mkdir(parents=True, exist_ok=True)


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Vector store metadata values must be str, int, float, or bool."""
    clean: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            clean[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean


def _documents_to_nodes(chunks: list[Document]) -> list[TextNode]:
    nodes: list[TextNode] = []
    for i, chunk in enumerate(chunks):
        metadata = _sanitize_metadata(dict(chunk.metadata or {}))
        node_id = metadata.get("source_id") or f"llama_node_{i}"
        nodes.append(
            TextNode(
                text=chunk.page_content,
                id_=str(node_id),
                metadata=metadata,
            )
        )
    return nodes


def add_llama_documents(chunks: list[Document]) -> int:
    """Index LangChain Document chunks into the LlamaIndex vector store."""
    if not chunks:
        return 0

    nodes = _documents_to_nodes(chunks)
    index = get_llama_index()
    index.insert_nodes(nodes)
    logger.info("LlamaIndex ingested %d nodes into %s", len(nodes), settings.vector_backend)
    return len(nodes)


def llama_similarity_search(
    query: str,
    *,
    k: int | None = None,
    department: str | None = None,
) -> list[Document]:
    """Retrieve top-k nodes via LlamaIndex and return LangChain Documents."""
    from llama_index.core.schema import QueryBundle

    k = k or settings.top_k_retrieve
    with time_stage("retrieve.index"):
        index = get_llama_index()
    with time_stage("retrieve.embed_client"):
        embed_model = get_embed_model()
    with time_stage("retrieve.embed"):
        embedding = embed_model.get_query_embedding(query)

    filters = None
    if department:
        filters = MetadataFilters(
            filters=[
                MetadataFilter(
                    key="department",
                    value=department,
                    operator=FilterOperator.EQ,
                )
            ]
        )

    with time_stage("retrieve.vector_query"):
        retriever = index.as_retriever(similarity_top_k=k, filters=filters)
        results = retriever.retrieve(QueryBundle(query_str=query, embedding=embedding))

    logger.info(
        "retrieval vector search k=%d hits=%d",
        k,
        len(results),
    )

    documents: list[Document] = []
    for hit in results:
        node = hit.node
        metadata = dict(node.metadata or {})
        metadata.setdefault("source_id", node.node_id)
        metadata["llama_score"] = float(hit.score or 0.0)
        documents.append(
            Document(
                page_content=node.get_content(),
                metadata=metadata,
            )
        )
    return documents
