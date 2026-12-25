import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.agent.prompts import (
    CLASSIFY_PROMPT,
    DIRECT_ANSWER_PROMPT,
    GENERATE_PROMPT,
    GRADE_PROMPT,
    OUT_OF_SCOPE_PROMPT,
    REWRITE_PROMPT,
    TOOL_SELECTION_PROMPT,
    VERIFY_PROMPT,
)
from app.agent.state import AgentState
from app.agent.tools.registry import AGENT_TOOLS, run_tool
from app.agent.tools.structured_lookup import lookup_structured_data
from app.agent.tools.vector_search import search_knowledge_base
from app.config import settings
from app.retrieval.timing import retrieval_timer, time_stage

logger = logging.getLogger(__name__)

VALID_ROUTES = {
    "factual_lookup",
    "procedural",
    "needs_clarification",
    "greeting_or_meta",
    "out_of_scope",
}

FAST_RETRIEVE_ROUTES = {"factual_lookup", "procedural"}

REFUSAL_MARKERS = (
    "don't have enough information",
    "do not have enough information",
    "not have enough information",
    "not in the knowledge base",
    "knowledge base to answer",
)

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


def _get_llm(*, streaming: bool = False) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key or None,
        temperature=0,
        streaming=streaming,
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
    llm = _get_llm(streaming=True)
    response = llm.invoke(DIRECT_ANSWER_PROMPT.format(question=state["question"]))
    return {
        "answer": response.content.strip(),
        "sources": [],
        "citations_valid": True,
    }


def out_of_scope_answer(state: AgentState) -> dict:
    llm = _get_llm(streaming=True)
    response = llm.invoke(OUT_OF_SCOPE_PROMPT.format(question=state["question"]))
    return {
        "answer": response.content.strip(),
        "sources": [],
        "citations_valid": True,
    }


def _text_to_documents(text: str, *, tool_name: str, query: str) -> list[Document]:
    if not text or text.startswith("No matching") or text.startswith("No structured"):
        return []

    chunks = text.split("\n\n---\n\n")
    documents: list[Document] = []
    for i, chunk in enumerate(chunks):
        chunk = chunk.strip()
        if not chunk:
            continue
        documents.append(
            Document(
                page_content=chunk,
                metadata={
                    "source_id": f"{tool_name}_result_{i}",
                    "filename": f"{tool_name}.txt",
                    "doc_type": "tool_result",
                    "entity_type": tool_name,
                    "tool_name": tool_name,
                    "rerank_score": 1.0 if tool_name == "lookup_structured_record" else 0.85,
                },
            )
        )
    return documents


def _fallback_vector_search(query: str, department: str | None) -> tuple[list[Document], list[str]]:
    raw = search_knowledge_base.invoke({"query": query, "department": department or ""})
    docs = _text_to_documents(raw, tool_name="search_knowledge_base", query=query)
    return docs, ["search_knowledge_base"]


def _direct_retrieve(query: str, department: str | None) -> tuple[list[Document], list[str]]:
    """Skip tool-selection LLM and retrieve directly for common factual routes."""
    documents, tools_used = _fallback_vector_search(query, department)

    if not documents:
        with time_stage("retrieve.structured"):
            structured_raw = lookup_structured_data(query)
        structured_docs = _text_to_documents(
            structured_raw, tool_name="lookup_structured_record", query=query
        )
        if structured_docs:
            documents.extend(structured_docs)
            tools_used.append("lookup_structured_record")

    return documents, tools_used


def execute_tools(state: AgentState) -> dict:
    with retrieval_timer() as timer:
        result = _execute_tools(state)
    breakdown = {name: round(ms) for name, ms in timer.ms.items()}
    logger.info("retrieve breakdown ms=%s", breakdown)
    return {**result, "step_timings": dict(timer.ms)}


def _execute_tools(state: AgentState) -> dict:
    query = state.get("rewritten_question") or state["question"]
    department = state.get("department") or ""
    route = state.get("route", "")

    if settings.skip_tool_selection_for_factual and route in FAST_RETRIEVE_ROUTES:
        documents, tools_used = _direct_retrieve(query, state.get("department"))
        logger.info(
            "execute_tools: fast path route=%s tools=%s documents=%d",
            route,
            tools_used,
            len(documents),
        )
        return {"documents": documents, "tools_used": tools_used}

    with time_stage("retrieve.tool_select"):
        llm = _get_llm().bind_tools(AGENT_TOOLS)
        response = llm.invoke([
            SystemMessage(content="Select the best tool(s) to gather facts for the user question."),
            HumanMessage(
                content=TOOL_SELECTION_PROMPT.format(question=query, department=department or "none")
            ),
        ])

    documents: list[Document] = []
    tools_used: list[str] = []

    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = dict(tool_call["args"])
            if tool_name == "search_knowledge_base" and department and "department" not in tool_args:
                tool_args["department"] = department

            logger.info("execute_tools: calling %s with %s", tool_name, tool_args)
            try:
                result = run_tool(tool_name, tool_args)
                tools_used.append(tool_name)
                documents.extend(
                    _text_to_documents(result, tool_name=tool_name, query=query)
                )
            except Exception as exc:
                logger.warning("execute_tools: tool %s failed: %s", tool_name, exc)
    else:
        logger.info("execute_tools: no tool calls from LLM, using fallback vector search")
        documents, tools_used = _fallback_vector_search(query, state.get("department"))

    if not documents and "lookup_structured_record" not in tools_used:
        with time_stage("retrieve.structured"):
            structured_raw = lookup_structured_data(query)
        structured_docs = _text_to_documents(
            structured_raw, tool_name="lookup_structured_record", query=query
        )
        if structured_docs:
            documents.extend(structured_docs)
            tools_used.append("lookup_structured_record")

    if not documents:
        documents, fallback_tools = _fallback_vector_search(query, state.get("department"))
        tools_used.extend(fallback_tools)

    logger.info("execute_tools: tools=%s documents=%d", tools_used, len(documents))
    return {"documents": documents, "tools_used": tools_used}


def retrieve(state: AgentState) -> dict:
    """Backward-compatible alias; delegates to execute_tools."""
    return execute_tools(state)


def _grade_one_document(llm: ChatOpenAI, question: str, doc: Document) -> tuple[Document, float]:
    response = llm.invoke(
        GRADE_PROMPT.format(question=question, chunk=doc.page_content[:1000])
    )
    try:
        score = float(re.search(r"0?\.\d+|1\.0|1|0", response.content.strip()).group())
    except (AttributeError, ValueError):
        score = 0.0
    doc.metadata["grade_score"] = score
    return doc, score


def grade_documents(state: AgentState) -> dict:
    llm = _get_llm()
    question = state.get("rewritten_question") or state["question"]
    documents = list(state.get("documents", []))
    if not documents:
        return {"graded_documents": []}

    workers = max(1, min(settings.grade_parallelism, len(documents)))

    if workers == 1 or len(documents) == 1:
        scored_docs = [_grade_one_document(llm, question, doc) for doc in documents]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_grade_one_document, llm, question, doc): idx
                for idx, doc in enumerate(documents)
            }
            results: list[tuple[int, Document, float]] = []
            for future in as_completed(futures):
                idx = futures[future]
                doc, score = future.result()
                results.append((idx, doc, score))
            results.sort(key=lambda item: item[0])
            scored_docs = [(doc, score) for _, doc, score in results]

    graded = [doc for doc, score in scored_docs if score >= settings.relevance_threshold]

    logger.info(
        "grade_documents: %d/%d passed threshold (parallelism=%d)",
        len(graded),
        len(documents),
        workers,
    )
    return {"graded_documents": graded}


def generate_answer(state: AgentState) -> dict:
    llm = _get_llm(streaming=True)
    question = state.get("rewritten_question") or state["question"]
    docs = state.get("graded_documents") or state.get("documents", [])
    context = _format_context(docs)

    response = llm.invoke(GENERATE_PROMPT.format(context=context, question=question))
    sources = [_doc_to_source(doc) for doc in docs]

    return {
        "answer": response.content.strip(),
        "sources": sources,
    }


def answer_looks_like_refusal(answer: str) -> bool:
    text = (answer or "").lower()
    return any(marker in text for marker in REFUSAL_MARKERS)


def citations_look_grounded(answer: str, documents: list[Document]) -> bool | None:
    """Fast heuristic. True/False when confident; None means fall back to LLM verify."""
    answer_text = (answer or "").strip()
    if not answer_text:
        return False

    if answer_looks_like_refusal(answer_text):
        return True

    if not documents:
        return False

    answer_lower = answer_text.lower()
    source_ids = [
        str(doc.metadata.get("source_id", "")).lower()
        for doc in documents
        if doc.metadata.get("source_id")
    ]
    if any(sid and (f"[{sid}]" in answer_lower or sid in answer_lower) for sid in source_ids):
        return True

    context = " ".join(doc.page_content or "" for doc in documents).lower()
    tokens = [tok for tok in re.findall(r"[a-z0-9]+", answer_lower) if len(tok) > 4]
    if not tokens:
        return True

    hits = sum(1 for tok in tokens if tok in context)
    coverage = hits / len(tokens)
    if coverage >= 0.7:
        return True
    if coverage <= 0.25:
        return False
    return None


def verify_citations(state: AgentState) -> dict:
    docs = state.get("graded_documents") or state.get("documents", [])
    retries = state.get("verification_retries", 0)
    answer = state.get("answer", "")

    if not settings.enable_citation_verify:
        logger.info("verify_citations: skipped (ENABLE_CITATION_VERIFY=false)")
        return {"citations_valid": True, "verification_retries": retries}

    heuristic = citations_look_grounded(answer, docs)
    if heuristic is True:
        logger.info("verify_citations: heuristic pass (attempt %d)", retries + 1)
        return {"citations_valid": True, "verification_retries": retries}
    if heuristic is False:
        logger.info("verify_citations: heuristic fail (attempt %d)", retries + 1)
        return {"citations_valid": False, "verification_retries": retries + 1}

    llm = _get_llm()
    context = _format_context(docs)
    response = llm.invoke(VERIFY_PROMPT.format(context=context, answer=answer))
    valid = response.content.strip().lower().startswith("yes")
    logger.info("verify_citations: llm valid=%s (attempt %d)", valid, retries + 1)

    if valid:
        return {"citations_valid": True, "verification_retries": retries}

    return {"citations_valid": False, "verification_retries": retries + 1}
