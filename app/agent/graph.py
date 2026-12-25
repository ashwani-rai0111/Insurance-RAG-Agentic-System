import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agent.nodes import (
    classify_query,
    direct_answer,
    execute_tools,
    generate_answer,
    grade_documents,
    out_of_scope_answer,
    rewrite_query,
    verify_citations,
)
from app.agent.state import AgentState
from app.config import settings


def route_after_classify(state: AgentState) -> str:
    route = state.get("route", "factual_lookup")
    if route == "needs_clarification":
        return "rewrite_query"
    if route == "greeting_or_meta":
        return "direct_answer"
    if route == "out_of_scope":
        return "out_of_scope_answer"
    return "execute_tools"


def route_after_grade(state: AgentState) -> str:
    graded = state.get("graded_documents", [])
    retries = state.get("retrieval_retries", 0)

    if graded:
        return "generate_answer"

    if retries < settings.max_retrieval_retries:
        return "retry_retrieve"

    return "generate_answer"


def retry_retrieve(state: AgentState) -> dict:
    return {"retrieval_retries": state.get("retrieval_retries", 0) + 1}


def route_after_verify(state: AgentState) -> str:
    if state.get("citations_valid", True):
        return END

    retries = state.get("verification_retries", 0)
    if retries >= settings.max_verification_retries:
        return END

    return "generate_answer"


def _timed_node(name: str, fn: Callable[[AgentState], dict]) -> Callable[[AgentState], dict]:
    """Wrap a node so each invocation accumulates wall-clock ms into step_timings."""

    def wrapper(state: AgentState) -> dict:
        started = time.perf_counter()
        out = fn(state) or {}
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        timings = dict(state.get("step_timings") or {})
        timings.update(out.get("step_timings") or {})
        timings[name] = timings.get(name, 0.0) + elapsed_ms
        return {**out, "step_timings": timings}

    return wrapper


def build_agent_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classify_query", _timed_node("classify", classify_query))
    graph.add_node("rewrite_query", _timed_node("rewrite", rewrite_query))
    graph.add_node("execute_tools", _timed_node("retrieve", execute_tools))
    graph.add_node("retry_retrieve", _timed_node("retry", retry_retrieve))
    graph.add_node("grade_documents", _timed_node("grade", grade_documents))
    graph.add_node("generate_answer", _timed_node("generate", generate_answer))
    graph.add_node("verify_citations", _timed_node("verify", verify_citations))
    graph.add_node("direct_answer", _timed_node("direct", direct_answer))
    graph.add_node("out_of_scope_answer", _timed_node("out_of_scope", out_of_scope_answer))

    graph.add_edge(START, "classify_query")
    graph.add_conditional_edges("classify_query", route_after_classify)
    graph.add_edge("rewrite_query", "execute_tools")
    graph.add_edge("execute_tools", "grade_documents")
    graph.add_edge("retry_retrieve", "execute_tools")
    graph.add_conditional_edges("grade_documents", route_after_grade)
    graph.add_edge("generate_answer", "verify_citations")
    graph.add_conditional_edges("verify_citations", route_after_verify)
    graph.add_edge("direct_answer", END)
    graph.add_edge("out_of_scope_answer", END)

    return graph.compile()


agent_graph = build_agent_graph()


def _page_content(doc) -> str:
    if hasattr(doc, "page_content"):
        return doc.page_content or ""
    if isinstance(doc, dict):
        return str(doc.get("page_content", ""))
    return str(doc)


def extract_retrieved_contexts(result: dict) -> list[str]:
    docs = result.get("graded_documents") or result.get("documents") or []
    return [text for text in (_page_content(doc) for doc in docs) if text.strip()]


def format_step_timings(step_timings: dict[str, float] | None) -> str:
    if not step_timings:
        return ""
    parts = [f"{name} {ms / 1000.0:.1f}s" for name, ms in step_timings.items() if ms > 0]
    return " · ".join(parts)


ANSWER_NODES = {"generate_answer", "direct_answer", "out_of_scope_answer"}

NODE_STATUS = {
    "classify_query": ("classify", "Understanding your question…"),
    "rewrite_query": ("rewrite", "Clarifying your question…"),
    "execute_tools": ("retrieve", "Searching the knowledge base…"),
    "retry_retrieve": ("retry", "Searching again…"),
    "grade_documents": ("grade", "Checking which sources match…"),
    "generate_answer": ("generate", "Writing the answer…"),
    "verify_citations": ("verify", "Checking the answer…"),
    "direct_answer": ("generate", "Writing the answer…"),
    "out_of_scope_answer": ("generate", "Writing the answer…"),
}


def _initial_state(question: str, department: str | None) -> AgentState:
    return {
        "question": question,
        "department": department,
        "route": "",
        "rewritten_question": "",
        "documents": [],
        "graded_documents": [],
        "answer": "",
        "sources": [],
        "retrieval_retries": 0,
        "verification_retries": 0,
        "citations_valid": False,
        "tools_used": [],
        "step_timings": {},
        "messages": [],
    }


def _message_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text":
                parts.append(str(block.get("text") or ""))
        return "".join(parts)
    return ""


def _visible_delta(displayed: str, text: str) -> tuple[str, str]:
    """Return updated displayed text and the new suffix to show."""
    if not text or text == displayed or (displayed and displayed.startswith(text)):
        return displayed, ""
    if displayed and text.startswith(displayed):
        return text, text[len(displayed):]
    return displayed + text, text


def _public_result(result: dict, displayed: str) -> dict:
    return {
        "answer": result.get("answer") or displayed,
        "sources": list(result.get("sources") or []),
        "route": result.get("route") or "factual_lookup",
        "tools_used": list(result.get("tools_used") or []),
        "retrieval_retries": result.get("retrieval_retries", 0),
        "verification_retries": result.get("verification_retries", 0),
        "step_timings": dict(result.get("step_timings") or {}),
        "citations_valid": bool(result.get("citations_valid", False)),
    }


def translate_agent_stream(
    chunks: Iterable[tuple[str, Any]],
    *,
    max_verification_retries: int,
) -> Iterator[dict]:
    """Turn LangGraph stream chunks into status, token, reset, and done events."""
    displayed = ""
    latest_values: dict | None = None

    for mode, payload in chunks:
        if mode == "tasks":
            if not isinstance(payload, dict) or "result" in payload:
                continue
            stage = NODE_STATUS.get(payload.get("name"))
            if stage:
                yield {"type": "status", "stage": stage[0], "label": stage[1]}
            continue

        if mode == "messages":
            if not isinstance(payload, tuple) or len(payload) != 2:
                continue
            message, metadata = payload
            node = metadata.get("langgraph_node") if isinstance(metadata, dict) else None
            if node not in ANSWER_NODES:
                continue
            displayed, delta = _visible_delta(displayed, _message_text(message))
            if delta:
                yield {"type": "token", "text": delta}
            continue

        if mode == "updates" and isinstance(payload, dict):
            for node_name, update in payload.items():
                if node_name != "verify_citations" or not isinstance(update, dict):
                    continue
                if update.get("citations_valid") is not False:
                    continue
                retries = int(update.get("verification_retries") or 0)
                if retries < max_verification_retries:
                    displayed = ""
                    yield {"type": "reset"}
            continue

        if mode == "values" and isinstance(payload, dict):
            latest_values = payload

    yield {"type": "done", **_public_result(latest_values or {}, displayed)}


def run_agent(question: str, department: str | None = None) -> dict:
    initial_state = _initial_state(question, department)

    started = time.perf_counter()
    result = agent_graph.invoke(initial_state)
    latency_ms = (time.perf_counter() - started) * 1000.0
    step_timings = dict(result.get("step_timings") or {})

    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "route": result.get("route", "factual_lookup"),
        "tools_used": result.get("tools_used", []),
        "retrieval_retries": result.get("retrieval_retries", 0),
        "verification_retries": result.get("verification_retries", 0),
        "retrieved_contexts": extract_retrieved_contexts(result),
        "citations_valid": bool(result.get("citations_valid", False)),
        "latency_ms": latency_ms,
        "step_timings": step_timings,
    }


def stream_agent(question: str, department: str | None = None) -> Iterator[dict]:
    """Yield status, token, and reset events, then one done event.

    Tokens are emitted as soon as an answer node starts writing, so the client
    can show text before citation checking finishes.
    """
    started = time.perf_counter()
    chunks = agent_graph.stream(
        _initial_state(question, department),
        stream_mode=["tasks", "messages", "updates", "values"],
    )
    for event in translate_agent_stream(
        chunks,
        max_verification_retries=settings.max_verification_retries,
    ):
        if event["type"] == "done":
            event = {
                **event,
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }
        yield event
