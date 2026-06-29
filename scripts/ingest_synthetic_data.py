#!/usr/bin/env python3
"""Chunk synthetic data and ingest into the Chroma vector database."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval.embeddings import warmup_embeddings
from app.retrieval.reranker import warmup_reranker
from app.synthetic.ingest import DEFAULT_DATASET_PATH, ingest_synthetic_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest synthetic data into Chroma vector DB")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to dataset.json",
    )
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="Do not clear existing vector data before ingest",
    )
    args = parser.parse_args()

    logger.info("Warming up embedding models...")
    warmup_embeddings()
    warmup_reranker()

    try:
        stats = ingest_synthetic_dataset(
            args.dataset,
            clear_existing=not args.no_clear,
        )
    except Exception as exc:
        logger.error("Ingestion failed: %s", exc)
        sys.exit(1)

    print("\nIngestion complete:")
    for key, value in stats.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
