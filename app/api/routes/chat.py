from fastapi import APIRouter, HTTPException

from app.agent.graph import run_agent
from app.config import settings
from app.schemas.chat import ChatQueryRequest, ChatQueryResponse, SourceCitation

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/query", response_model=ChatQueryResponse)
async def query_chat(request: ChatQueryRequest):
    if not settings.openai_api_key:
        raise HTTPException(
            status_code=503,
            detail="OpenAI API key not configured. Set OPENAI_API_KEY in .env",
        )

    try:
        result = run_agent(request.question, department=request.department)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent query failed: {exc}") from exc

    sources = [SourceCitation(**s) for s in result.get("sources", [])]

    return ChatQueryResponse(
        answer=result["answer"],
        sources=sources,
        route=result.get("route", "factual_lookup"),
        tools_used=result.get("tools_used", []),
        retrieval_retries=result.get("retrieval_retries", 0),
        verification_retries=result.get("verification_retries", 0),
    )
