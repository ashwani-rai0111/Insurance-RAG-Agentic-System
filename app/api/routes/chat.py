import json
import logging
from collections.abc import Iterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from starlette.concurrency import iterate_in_threadpool

from app.agent.graph import run_agent, stream_agent
from app.config import settings
from app.schemas.chat import ChatQueryRequest, ChatQueryResponse, SourceCitation

logger = logging.getLogger(__name__)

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


def format_sse(event: dict) -> str:
    event_type = event.get("type", "message")
    data = {key: value for key, value in event.items() if key != "type"}
    return f"event: {event_type}\ndata: {json.dumps(data, default=str)}\n\n"


def iter_sse_frames(question: str, department: str | None) -> Iterator[str]:
    try:
        for event in stream_agent(question, department=department):
            yield format_sse(event)
    except Exception as exc:
        logger.exception("Agent stream failed")
        yield format_sse({"type": "error", "detail": str(exc)})


@router.post("/stream")
async def stream_chat(request: ChatQueryRequest):
    """Stream status updates and answer tokens as server-sent events."""
    if not settings.openai_api_key:
        raise HTTPException(
            status_code=503,
            detail="OpenAI API key not configured. Set OPENAI_API_KEY in .env",
        )

    return StreamingResponse(
        iterate_in_threadpool(iter_sse_frames(request.question, request.department)),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
