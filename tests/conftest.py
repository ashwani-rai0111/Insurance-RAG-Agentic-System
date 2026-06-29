import pytest


@pytest.fixture(autouse=True)
def isolated_data_dirs(tmp_path, monkeypatch):
    chroma_dir = tmp_path / "chroma"
    upload_dir = tmp_path / "uploads"
    chroma_dir.mkdir()
    upload_dir.mkdir()

    from app.config import settings

    monkeypatch.setattr(settings, "chroma_persist_dir", str(chroma_dir))
    monkeypatch.setattr(settings, "upload_dir", str(upload_dir))

    import app.retrieval.embeddings as emb_mod
    import app.retrieval.reranker as rerank_mod
    import app.retrieval.vectorstore as vs_mod

    emb_mod.get_embeddings.cache_clear()
    rerank_mod.get_reranker.cache_clear()
    vs_mod.get_vectorstore.cache_clear()

    yield {"chroma_dir": chroma_dir, "upload_dir": upload_dir}
