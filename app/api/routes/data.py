from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.config import settings
from app.schemas.data import (
    DataStatsResponse,
    IngestSyntheticRequest,
    IngestSyntheticResponse,
    SyntheticDatasetSummary,
    VectorStoreStats,
)
from app.synthetic.ingest import DEFAULT_DATASET_PATH, ingest_synthetic_dataset
from app.synthetic.to_documents import load_dataset

router = APIRouter(prefix="/data", tags=["data"])


def _dataset_summary(path: Path) -> SyntheticDatasetSummary | None:
    if not path.exists():
        return None
    dataset = load_dataset(path)
    return SyntheticDatasetSummary(
        departments=len(dataset.departments),
        insurance_plans=len(dataset.insurance_plans),
        insurance_products=len(dataset.insurance_products),
        employees=len(dataset.employees),
        awards=len(dataset.awards),
        best_employees=len(dataset.best_employees),
        dataset_path=str(path.resolve()),
    )


@router.get("/stats", response_model=DataStatsResponse)
async def get_data_stats():
    from app.retrieval.vectorstore import get_vector_stats

    vector_stats = get_vector_stats()
    dataset_path = Path(settings.synthetic_dataset_path)
    return DataStatsResponse(
        vector_store=VectorStoreStats(**vector_stats),
        dataset=_dataset_summary(dataset_path),
    )


@router.get("/synthetic/summary", response_model=SyntheticDatasetSummary)
async def get_synthetic_summary():
    path = Path(settings.synthetic_dataset_path)
    summary = _dataset_summary(path)
    if summary is None:
        raise HTTPException(
            status_code=404,
            detail=f"Synthetic dataset not found at {path}. Run: python scripts/generate_synthetic_data.py",
        )
    return summary


@router.post("/synthetic/ingest", response_model=IngestSyntheticResponse)
async def ingest_synthetic_data(request: IngestSyntheticRequest | None = None):
    """Chunk synthetic JSON data and load it into the Chroma vector database."""
    request = request or IngestSyntheticRequest()
    path = Path(settings.synthetic_dataset_path)

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Synthetic dataset not found at {path}. Run: python scripts/generate_synthetic_data.py",
        )

    try:
        stats = ingest_synthetic_dataset(path, clear_existing=request.clear_existing)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    return IngestSyntheticResponse(status="ingested", **stats)
