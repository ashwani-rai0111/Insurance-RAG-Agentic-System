import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from app.api.routes import chat, data, documents
from app.config import settings
from app.retrieval.embeddings import warmup_embeddings
from app.retrieval.pinecone_client import ensure_pinecone_index
from app.retrieval.reranker import warmup_reranker
from app.retrieval.vectorstore import get_vector_stats

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _maybe_ingest_synthetic_on_startup() -> None:
    if not settings.auto_ingest_synthetic_on_startup:
        return

    dataset_path = Path(settings.synthetic_dataset_path)
    if not dataset_path.exists():
        logger.warning("Synthetic dataset not found at %s — skipping auto-ingest", dataset_path)
        return

    stats = get_vector_stats()
    if stats["total_chunks"] > 0:
        logger.info("Vector store has %d chunks — skipping auto-ingest", stats["total_chunks"])
        return

    from app.synthetic.ingest import ingest_synthetic_dataset

    logger.info("Vector store empty — ingesting synthetic insurance dataset...")
    result = ingest_synthetic_dataset(dataset_path, clear_existing=False)
    logger.info("Auto-ingested synthetic data: %d chunks", result["chunks_created"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.chroma_path.mkdir(parents=True, exist_ok=True)
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    settings.audio_output_path.mkdir(parents=True, exist_ok=True)
    if settings.uses_pinecone:
        ensure_pinecone_index()
    logger.info("Warming up embedding and reranker models...")
    warmup_embeddings()
    warmup_reranker()
    _maybe_ingest_synthetic_on_startup()
    logger.info("CorpKB Agent ready.")
    yield


app = FastAPI(
    title="CorpKB Agent",
    description=(
        "Insurance company knowledge base API with agentic RAG. "
        "Query employees, departments, insurance products, benefit plans, and awards "
        "from synthetic structured data stored in Pinecone or Chroma."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.include_router(documents.router, prefix="/api/v1")
app.include_router(chat.router, prefix="/api/v1")
app.include_router(data.router, prefix="/api/v1")


@app.get("/health")
async def health():
    stats = get_vector_stats()
    return {
        "status": "ok",
        "service": "corpkb-agent",
        "version": "2.0.0",
        "vector_backend": settings.vector_backend,
        "embedding_model": settings.embedding_model,
        "vector_chunks": stats["total_chunks"],
        "data_source": "synthetic_insurance",
    }
