from datetime import datetime, timezone
from uuid import uuid4

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings


def chunk_documents(
    documents: list[Document],
    *,
    document_id: str,
    filename: str,
    department: str | None = None,
    doc_type: str | None = None,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
    )

    base_metadata = {
        "document_id": document_id,
        "filename": filename,
        "department": department or "",
        "doc_type": doc_type or "",
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }

    for doc in documents:
        doc.metadata.update(base_metadata)

    chunks = splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["source_id"] = f"{document_id}_chunk_{i}"

    return chunks


def new_document_id() -> str:
    return str(uuid4())
