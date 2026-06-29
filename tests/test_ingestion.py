from pathlib import Path

import pytest

from app.ingestion.chunker import chunk_documents, new_document_id
from app.ingestion.loaders import SUPPORTED_EXTENSIONS, load_document
from app.ingestion.pipeline import IngestionPipeline

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def test_supported_extensions():
    assert ".txt" in SUPPORTED_EXTENSIONS
    assert ".pdf" in SUPPORTED_EXTENSIONS
    assert ".docx" in SUPPORTED_EXTENSIONS


def test_load_txt_document():
    docs = load_document(SAMPLE_DIR / "hr_policy.txt")
    assert len(docs) >= 1
    assert "PTO" in docs[0].page_content


def test_chunk_documents_adds_metadata():
    docs = load_document(SAMPLE_DIR / "hr_policy.txt")
    doc_id = new_document_id()

    chunks = chunk_documents(
        docs,
        document_id=doc_id,
        filename="hr_policy.txt",
        department="HR",
        doc_type="policy",
    )

    assert len(chunks) >= 1
    assert chunks[0].metadata["document_id"] == doc_id
    assert chunks[0].metadata["department"] == "HR"
    assert chunks[0].metadata["doc_type"] == "policy"
    assert "source_id" in chunks[0].metadata
    assert "chunk_index" in chunks[0].metadata


def test_ingestion_pipeline(isolated_data_dirs):
    pipeline = IngestionPipeline()
    result = pipeline.ingest_file(
        SAMPLE_DIR / "hr_policy.txt",
        department="HR",
        doc_type="policy",
    )

    assert result["status"] == "ingested"
    assert result["chunks_created"] >= 1
    assert result["document_id"]
    assert result["filename"] == "hr_policy.txt"


def test_unsupported_file_type(isolated_data_dirs):
    bad_file = isolated_data_dirs["upload_dir"] / "test.xyz"
    bad_file.write_text("data")

    with pytest.raises(ValueError, match="Unsupported"):
        load_document(bad_file)
