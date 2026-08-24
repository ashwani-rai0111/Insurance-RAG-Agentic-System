from typing import Optional

from pydantic import BaseModel, Field


class ChatQueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    department: Optional[str] = None
    thread_id: Optional[str] = None


class SourceCitation(BaseModel):
    document: str
    page: Optional[int] = None
    snippet: str
    score: float


class ChatQueryResponse(BaseModel):
    answer: str
    sources: list[SourceCitation] = []
    route: str = "factual_lookup"
    tools_used: list[str] = []
    retrieval_retries: int = 0
    verification_retries: int = 0
