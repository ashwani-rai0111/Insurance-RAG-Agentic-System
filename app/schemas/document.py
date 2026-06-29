from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks_created: int
    status: str = "ingested"


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    department: Optional[str] = None
    doc_type: Optional[str] = None
    entity_type: Optional[str] = None
    uploaded_at: datetime
    chunks_created: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    total: int
