from functools import lru_cache

from langchain_core.embeddings import Embeddings

from app.config import settings


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    if settings.uses_openai_embeddings:
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            api_key=settings.openai_api_key or None,
        )

    from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def warmup_embeddings() -> None:
    if settings.uses_openai_embeddings and not settings.openai_api_key:
        return
    embeddings = get_embeddings()
    embeddings.embed_query("warmup")
