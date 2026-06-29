import logging
from pathlib import Path

from app.retrieval.vectorstore import add_documents, clear_vectorstore
from app.synthetic.schemas import SyntheticDataset
from app.synthetic.to_documents import chunk_synthetic_documents, dataset_to_documents, load_dataset

logger = logging.getLogger(__name__)

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "synthetic" / "dataset.json"


def ingest_synthetic_dataset(
    dataset_path: Path | None = None,
    *,
    clear_existing: bool = True,
) -> dict:
    path = dataset_path or DEFAULT_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Synthetic dataset not found: {path}")

    if clear_existing:
        logger.info("Clearing existing vector database...")
        clear_vectorstore()

    dataset = load_dataset(path)
    documents = dataset_to_documents(dataset)
    chunks = chunk_synthetic_documents(documents)
    chunks_added = add_documents(chunks)

    stats = {
        "source_documents": len(documents),
        "chunks_created": chunks_added,
        "departments": len(dataset.departments),
        "insurance_plans": len(dataset.insurance_plans),
        "insurance_products": len(dataset.insurance_products),
        "employees": len(dataset.employees),
        "awards": len(dataset.awards),
        "best_employees": len(dataset.best_employees),
    }
    logger.info(
        "Ingested synthetic data: %d source docs -> %d chunks",
        stats["source_documents"],
        stats["chunks_created"],
    )
    return stats
