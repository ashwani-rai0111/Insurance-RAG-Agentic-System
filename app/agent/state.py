from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    question: str
    department: str | None
    route: str
    rewritten_question: str
    documents: list[Document]
    graded_documents: list[Document]
    answer: str
    sources: list[dict]
    retrieval_retries: int
    verification_retries: int
    citations_valid: bool
    tools_used: list[str]
    step_timings: dict[str, float]
    messages: Annotated[list, add_messages]
