from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    huggingface_api_key: str = ""
    hf_zero_shot_model: str = "facebook/bart-large-mnli"

    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "gpt-4o-mini"
    eval_judge_model: str = "gpt-4o-mini"
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k_retrieve: int = 10
    top_k_rerank: int = 5
    relevance_threshold: float = 0.5
    max_retrieval_retries: int = 2
    max_verification_retries: int = 2
    enable_citation_verify: bool = True
    grade_parallelism: int = 4
    skip_tool_selection_for_factual: bool = True
    auto_ingest_synthetic_on_startup: bool = True
    synthetic_dataset_path: str = "./data/synthetic/dataset.json"

    vector_backend: str = "pinecone"
    chroma_persist_dir: str = "./data/chroma"
    llama_chroma_dir: str = "./data/llama_chroma"
    use_llamaindex_retrieval: bool = True

    pinecone_api_key: str = ""
    pinecone_index_name: str = "corpkb"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_namespace: str = ""

    whisper_model: str = "whisper-1"
    tts_model: str = "tts-1"
    tts_voice: str = "alloy"
    tts_speed: float = 1.0
    audio_output_dir: str = "./data/audio"
    max_tts_chars: int = 4096

    upload_dir: str = "./data/uploads"

    @property
    def chroma_path(self) -> Path:
        return Path(self.chroma_persist_dir)

    @property
    def llama_chroma_path(self) -> Path:
        return Path(self.llama_chroma_dir)

    @property
    def upload_path(self) -> Path:
        return Path(self.upload_dir)

    @property
    def audio_output_path(self) -> Path:
        return Path(self.audio_output_dir)

    @property
    def uses_pinecone(self) -> bool:
        return self.vector_backend.lower() == "pinecone"

    @property
    def uses_openai_embeddings(self) -> bool:
        return self.embedding_provider.lower() == "openai"


settings = Settings()
