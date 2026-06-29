import logging
import re

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from app.agent.prompts import (
    CLASSIFY_PROMPT,
    DIRECT_ANSWER_PROMPT,
    GENERATE_PROMPT,
    GRADE_PROMPT,
    OUT_OF_SCOPE_PROMPT,
    REWRITE_PROMPT,
    VERIFY_PROMPT,
)
from app.agent.state import AgentState
from app.config import settings
from app.retrieval.reranker import rerank_documents
from app.retrieval.vectorstore import similarity_search

logger = logging.getLogger(__name__)

VALID_ROUTES = {
    "factual_lookup",
    "procedural",
    "needs_clarification",
    "greeting_or_meta",
    "out_of_scope",
}

# Safety net: if the classifier wrongly blocks a KB topic, force retrieval.
_KB_TOPIC_KEYWORDS = (
    "employee",
    "employees",
    "department",
    "departments",
    "insurance",
    "product",
    "products",
    "award",
    "awards",
    "plan",
    "plans",
    "premium",
    "deductible",
    "best",
    "top",
    "performer",
    "performers",
    "claims",
    "underwriting",
    "actuarial",
    "coverage",
    "policy",
    "policies",
    "hire",
    "rating",
    "winner",
    "recognition",
    "benefits",
)


def _is_kb_topic(question: str) -> bool:
    q = question.lower()
    return any(keyword in q for keyword in _KB_TOPIC_KEYWORDS)


_PERSON_LOOKUP = re.compile(
    r"^(who is|tell me about|what do you know about)\s+[\w'-]+\??$",
    re.IGNORECASE,
)


def _is_short_person_lookup(question: str) -> bool:
    return bool(_PERSON_LOOKUP.match(question.strip()))


def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key or None,
        temperature=0,
    )


def _format_context(documents: list[Document]) -> str:
    parts = []
    for doc in documents:
        source_id = doc.metadata.get("source_id", "unknown")
        filename = doc.metadata.get("filename", "unknown")
        page = doc.metadata.get("page", doc.metadata.get("page_number", "N/A"))
        parts.append(f"[{source_id}] ({filename}, page {page})\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def _doc_to_source(doc: Document) -> dict:
    page = doc.metadata.get("page")
    if page is None:
        page = doc.metadata.get("page_number")
    if isinstance(page, str) and page.isdigit():
        page = int(page)

    return {
        "document": doc.metadata.get("filename", "unknown"),
        "page": page,
        "snippet": doc.page_content[:300],
        "score": float(doc.metadata.get("rerank_score", doc.metadata.get("grade_score", 0.0))),
    }


def classify_query(state: AgentState) -> dict:
    llm = _get_llm()
    response = llm.invoke(CLASSIFY_PROMPT.format(question=state["question"]))
    route = response.content.strip().lower().replace(" ", "_")

    if route not in VALID_ROUTES:
        route = "factual_lookup"

    if route == "out_of_scope" and _is_kb_topic(state["question"]):
        logger.info("classify_query: overriding out_of_scope -> factual_lookup (KB topic detected)")
        route = "factual_lookup"

    if _is_short_person_lookup(state["question"]):
        logger.info("classify_query: short person lookup -> needs_clarification (rewrite first)")
        route = "needs_clarification"

    logger.info("classify_query: route=%s", route)
    return {"route": route}


def rewrite_query(state: AgentState) -> dict:
    llm = _get_llm()
    response = llm.invoke(
        REWRITE_PROMPT.format(
            question=state["question"],
            department=state.get("department") or "General",
        )
    )
    rewritten = response.content.strip()
    logger.info("rewrite_query: %s -> %s", state["question"], rewritten)
    return {"rewritten_question": rewritten}


def direct_answer(state: AgentState) -> dict:
    llm = _get_llm()
    response = llm.invoke(DIRECT_ANSWER_PROMPT.format(question=state["question"]))
    return {
        "answer": response.content.strip(),
        "sources": [],
        "citations_valid": True,
    }


def out_of_scope_answer(state: AgentState) -> dict:
    llm = _get_llm()
    response = llm.invoke(OUT_OF_SCOPE_PROMPT.format(question=state["question"]))
    return {
        "answer": response.content.strip(),
        "sources": [],
        "citations_valid": True,
    }


def retrieve(state: AgentState) -> dict:
    query = state.get("rewritten_question") or state["question"]
    department = state.get("department")

    docs = similarity_search(query, department=department)
    reranked = rerank_documents(query, docs)

    logger.info("retrieve: found %d docs, reranked to %d", len(docs), len(reranked))
    return {"documents": reranked}


def grade_documents(state: AgentState) -> dict:
    llm = _get_llm()
    question = state.get("rewritten_question") or state["question"]
    graded: list[Document] = []

    for doc in state.get("documents", []):
        response = llm.invoke(
            GRADE_PROMPT.format(question=question, chunk=doc.page_content[:1000])
        )
        try:
            score = float(re.search(r"0?\.\d+|1\.0|1|0", response.content.strip()).group())
        except (AttributeError, ValueError):
            score = 0.0

        doc.metadata["grade_score"] = score
        if score >= settings.relevance_threshold:
            graded.append(doc)

    logger.info("grade_documents: %d/%d passed threshold", len(graded), len(state.get("documents", [])))
    return {"graded_documents": graded}


def generate_answer(state: AgentState) -> dict:
    llm = _get_llm()
    question = state.get("rewritten_question") or state["question"]
    docs = state.get("graded_documents") or state.get("documents", [])
    context = _format_context(docs)

    response = llm.invoke(GENERATE_PROMPT.format(context=context, question=question))
    sources = [_doc_to_source(doc) for doc in docs]

    return {
        "answer": response.content.strip(),
        "sources": sources,
    }


def verify_citations(state: AgentState) -> dict:
    llm = _get_llm()
    docs = state.get("graded_documents") or state.get("documents", [])
    context = _format_context(docs)
    retries = state.get("verification_retries", 0)

    response = llm.invoke(
        VERIFY_PROMPT.format(context=context, answer=state.get("answer", ""))
    )
    valid = response.content.strip().lower().startswith("yes")
    logger.info("verify_citations: valid=%s (attempt %d)", valid, retries + 1)

    if valid:
        return {"citations_valid": True, "verification_retries": retries}

    return {"citations_valid": False, "verification_retries": retries + 1}
