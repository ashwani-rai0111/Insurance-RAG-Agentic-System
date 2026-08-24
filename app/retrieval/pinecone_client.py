"""Pinecone index bootstrap and helpers."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_pinecone_client():
    from pinecone import Pinecone

    if not settings.pinecone_api_key:
        raise RuntimeError(
            "PINECONE_API_KEY is not set. Add it to .env or set VECTOR_BACKEND=chroma."
        )
    return Pinecone(api_key=settings.pinecone_api_key)


@lru_cache(maxsize=1)
def get_pinecone_index():
    pc = get_pinecone_client()
    return pc.Index(settings.pinecone_index_name)


def ensure_pinecone_index() -> None:
    """Create the Pinecone serverless index if it does not exist."""
    if not settings.uses_pinecone:
        return

    from pinecone import ServerlessSpec

    pc = get_pinecone_client()
    existing = {idx.name for idx in pc.list_indexes()}
    index_name = settings.pinecone_index_name

    if index_name in existing:
        logger.info("Pinecone index '%s' already exists", index_name)
        stats = get_pinecone_index().describe_index_stats()
        total = stats.get("total_vector_count", 0)
        if total == 0:
            logger.warning(
                "Pinecone index '%s' is empty — re-ingest documents after switching backends.",
                index_name,
            )
        return

    logger.info(
        "Creating Pinecone index '%s' (dim=%d, metric=cosine)",
        index_name,
        settings.embedding_dimensions,
    )
    pc.create_index(
        name=index_name,
        dimension=settings.embedding_dimensions,
        metric="cosine",
        spec=ServerlessSpec(
            cloud=settings.pinecone_cloud,
            region=settings.pinecone_region,
        ),
    )
    get_pinecone_index.cache_clear()
    logger.info("Pinecone index '%s' created", index_name)


def clear_pinecone_index() -> None:
    """Delete all vectors from the configured Pinecone index namespace."""
    if not settings.uses_pinecone:
        return

    from pinecone.errors.exceptions import NotFoundError

    index = get_pinecone_index()
    stats = index.describe_index_stats()
    total = stats.get("total_vector_count", 0) if isinstance(stats, dict) else getattr(stats, "total_vector_count", 0)

    if total == 0:
        logger.info(
            "Pinecone index '%s' is already empty — skipping clear",
            settings.pinecone_index_name,
        )
        return

    kwargs: dict[str, Any] = {"delete_all": True}
    if settings.pinecone_namespace:
        kwargs["namespace"] = settings.pinecone_namespace

    try:
        index.delete(**kwargs)
    except NotFoundError:
        logger.info(
            "Pinecone namespace not found in '%s' — treating as already empty",
            settings.pinecone_index_name,
        )
        return

    logger.info("Cleared Pinecone index '%s'", settings.pinecone_index_name)


def get_pinecone_stats() -> dict:
    """Return vector counts from Pinecone index stats."""
    index = get_pinecone_index()
    stats = index.describe_index_stats()
    total = stats.get("total_vector_count", 0)
    return {
        "total_chunks": total,
        "by_entity_type": {},
    }


def reset_pinecone_cache() -> None:
    get_pinecone_index.cache_clear()
    get_pinecone_client.cache_clear()
