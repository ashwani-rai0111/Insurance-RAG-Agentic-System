from datetime import datetime
from pathlib import Path

from app.ingestion.chunker import chunk_documents, new_document_id
from app.ingestion.loaders import load_document
from app.retrieval.vectorstore import add_documents


class IngestionPipeline:
    def ingest_file(
        self,
        file_path: Path,
        *,
        department: str | None = None,
        doc_type: str | None = None,
    ) -> dict:
        document_id = new_document_id()
        filename = file_path.name

        raw_docs = load_document(file_path)
        chunks = chunk_documents(
            raw_docs,
            document_id=document_id,
            filename=filename,
            department=department,
            doc_type=doc_type,
        )
        chunks_created = add_documents(chunks)

        return {
            "document_id": document_id,
            "filename": filename,
            "chunks_created": chunks_created,
            "status": "ingested",
        }


ingestion_pipeline = IngestionPipeline()
