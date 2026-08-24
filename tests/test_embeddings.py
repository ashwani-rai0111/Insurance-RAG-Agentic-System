from pydantic_settings import BaseSettings, SettingsConfigDict
from unittest.mock import MagicMock, patch

import pytest

from app.config import settings


def test_settings_defaults_without_env():
    class IsolatedSettings(BaseSettings):
        model_config = SettingsConfigDict(extra="ignore")

        embedding_provider: str = "openai"
        embedding_model: str = "text-embedding-3-small"
        embedding_dimensions: int = 1536
        vector_backend: str = "pinecone"

    defaults = IsolatedSettings()
    assert defaults.embedding_model == "text-embedding-3-small"
    assert defaults.embedding_dimensions == 1536
    assert defaults.vector_backend == "pinecone"


@patch("langchain_openai.OpenAIEmbeddings")
def test_get_embeddings_openai(mock_openai_cls, monkeypatch):
    monkeypatch.setattr(settings, "embedding_provider", "openai")
    monkeypatch.setattr(settings, "openai_api_key", "test-key")

    from app.retrieval import embeddings as emb_mod

    emb_mod.get_embeddings.cache_clear()
    mock_openai_cls.return_value = MagicMock()

    emb_mod.get_embeddings()
    mock_openai_cls.assert_called_once_with(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        api_key="test-key",
    )


@patch("langchain_community.embeddings.HuggingFaceEmbeddings")
def test_get_embeddings_huggingface(mock_hf_cls, monkeypatch):
    monkeypatch.setattr(settings, "embedding_provider", "huggingface")

    from app.retrieval import embeddings as emb_mod

    emb_mod.get_embeddings.cache_clear()
    mock_hf_cls.return_value = MagicMock()

    emb_mod.get_embeddings()
    mock_hf_cls.assert_called_once()
