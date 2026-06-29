from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "gpt-4o-mini"
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k_retrieve: int = 10
    top_k_rerank: int = 5
    relevance_threshold: float = 0.5
    max_retrieval_retries: int = 2
    max_verification_retries: int = 2
    auto_ingest_synthetic_on_startup: bool = True
    synthetic_dataset_path: str = "./data/synthetic/dataset.json"
    chroma_persist_dir: str = "./data/chroma"
    upload_dir: str = "./data/uploads"

    @property
    def chroma_path(self) -> Path:
        return Path(self.chroma_persist_dir)

    @property
    def upload_path(self) -> Path:
        return Path(self.upload_dir)


settings = Settings()
