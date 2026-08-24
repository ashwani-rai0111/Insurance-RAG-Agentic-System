import pytest


@pytest.fixture(autouse=True)
def isolated_data_dirs(tmp_path, monkeypatch):
    chroma_dir = tmp_path / "chroma"
    llama_dir = tmp_path / "llama_chroma"
    upload_dir = tmp_path / "uploads"
    audio_dir = tmp_path / "audio"
    chroma_dir.mkdir()
    llama_dir.mkdir()
    upload_dir.mkdir()
    audio_dir.mkdir()

    from app.config import settings

    monkeypatch.setattr(settings, "vector_backend", "chroma")
    monkeypatch.setattr(settings, "embedding_provider", "huggingface")
    monkeypatch.setattr(settings, "embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setattr(settings, "chroma_persist_dir", str(chroma_dir))
    monkeypatch.setattr(settings, "llama_chroma_dir", str(llama_dir))
    monkeypatch.setattr(settings, "upload_dir", str(upload_dir))
    monkeypatch.setattr(settings, "audio_output_dir", str(audio_dir))
    monkeypatch.setattr(settings, "use_llamaindex_retrieval", True)

    import app.retrieval.embeddings as emb_mod
    import app.retrieval.llamaindex_store as llama_mod
    import app.retrieval.reranker as rerank_mod
    import app.retrieval.vectorstore as vs_mod

    emb_mod.get_embeddings.cache_clear()
    rerank_mod.get_reranker.cache_clear()
    vs_mod.get_vectorstore.cache_clear()
    llama_mod.get_llama_index.cache_clear()
    llama_mod.get_vector_store.cache_clear()
    llama_mod.get_chroma_vector_store.cache_clear()
    llama_mod.get_pinecone_vector_store.cache_clear()
    llama_mod.get_chroma_client.cache_clear()
    llama_mod.get_embed_model.cache_clear()

    yield {
        "chroma_dir": chroma_dir,
        "llama_dir": llama_dir,
        "upload_dir": upload_dir,
        "audio_dir": audio_dir,
    }
