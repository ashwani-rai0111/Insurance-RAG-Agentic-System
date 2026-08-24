import time
from collections.abc import Callable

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


def run_agent(question: str, department: str | None = None) -> dict:
    initial_state: AgentState = {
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
