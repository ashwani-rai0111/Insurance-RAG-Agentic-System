from datetime import datetime

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import settings
from app.ingestion.loaders import SUPPORTED_EXTENSIONS
from app.ingestion.pipeline import ingestion_pipeline
from app.retrieval.vectorstore import list_documents_metadata
from app.schemas.document import DocumentInfo, DocumentListResponse, DocumentUploadResponse

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    department: str | None = Form(None),
    doc_type: str | None = Form(None),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    suffix = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    settings.upload_path.mkdir(parents=True, exist_ok=True)
    dest = settings.upload_path / file.filename

    # Avoid overwriting: append counter if exists
    if dest.exists():
        stem = dest.stem
        counter = 1
        while dest.exists():
            dest = settings.upload_path / f"{stem}_{counter}{suffix}"
            counter += 1

    content = await file.read()
    dest.write_bytes(content)

    try:
        result = ingestion_pipeline.ingest_file(
            dest,
            department=department,
            doc_type=doc_type,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    return DocumentUploadResponse(**result)


@router.get("", response_model=DocumentListResponse)
async def list_documents():
    raw_docs = list_documents_metadata()
    documents = []
    for doc in raw_docs:
        uploaded_at = doc.get("uploaded_at")
        if isinstance(uploaded_at, str):
            uploaded_at = datetime.fromisoformat(uploaded_at)
        elif uploaded_at is None:
            uploaded_at = datetime.now()

        documents.append(
            DocumentInfo(
                document_id=doc["document_id"],
                filename=doc["filename"],
                department=doc.get("department"),
                doc_type=doc.get("doc_type"),
                entity_type=doc.get("entity_type"),
                uploaded_at=uploaded_at,
                chunks_created=doc.get("chunks_created", 0),
            )
        )

    return DocumentListResponse(documents=documents, total=len(documents))
