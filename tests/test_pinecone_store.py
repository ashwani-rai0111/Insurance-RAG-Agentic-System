from unittest.mock import MagicMock, patch

from app.config import settings


@patch("app.retrieval.pinecone_client.get_pinecone_index")
def test_get_pinecone_stats(mock_get_index, monkeypatch):
    monkeypatch.setattr(settings, "vector_backend", "pinecone")
    monkeypatch.setattr(settings, "pinecone_api_key", "test-key")

    mock_index = MagicMock()
    mock_index.describe_index_stats.return_value = {"total_vector_count": 42}
    mock_get_index.return_value = mock_index

    from app.retrieval.pinecone_client import get_pinecone_stats

    stats = get_pinecone_stats()
    assert stats["total_chunks"] == 42
    assert stats["by_entity_type"] == {}


@patch("app.retrieval.pinecone_client.get_pinecone_index")
def test_clear_pinecone_index(mock_get_index, monkeypatch):
    monkeypatch.setattr(settings, "vector_backend", "pinecone")
    monkeypatch.setattr(settings, "pinecone_namespace", "test-ns")

    mock_index = MagicMock()
    mock_index.describe_index_stats.return_value = {"total_vector_count": 10}
    mock_get_index.return_value = mock_index

    from app.retrieval.pinecone_client import clear_pinecone_index

    clear_pinecone_index()
    mock_index.delete.assert_called_once_with(delete_all=True, namespace="test-ns")


@patch("app.retrieval.pinecone_client.get_pinecone_index")
def test_clear_pinecone_index_skips_when_empty(mock_get_index, monkeypatch):
    monkeypatch.setattr(settings, "vector_backend", "pinecone")

    mock_index = MagicMock()
    mock_index.describe_index_stats.return_value = {"total_vector_count": 0}
    mock_get_index.return_value = mock_index

    from app.retrieval.pinecone_client import clear_pinecone_index

    clear_pinecone_index()
    mock_index.delete.assert_not_called()


@patch("pinecone.Pinecone")
def test_ensure_pinecone_index_creates_when_missing(mock_pc_cls, monkeypatch):
    monkeypatch.setattr(settings, "vector_backend", "pinecone")
    monkeypatch.setattr(settings, "pinecone_api_key", "test-key")
    monkeypatch.setattr(settings, "pinecone_index_name", "corpkb-test")

    mock_pc = MagicMock()
    mock_pc.list_indexes.return_value = []
    mock_pc_cls.return_value = mock_pc

    from app.retrieval import pinecone_client as pc_mod

    pc_mod.get_pinecone_client.cache_clear()
    pc_mod.get_pinecone_index.cache_clear()
    pc_mod.ensure_pinecone_index()

    mock_pc.create_index.assert_called_once()
