from langgraph.graph import END, START, StateGraph

from app.agent.nodes import (
    classify_query,
    direct_answer,
    generate_answer,
    grade_documents,
    out_of_scope_answer,
    retrieve,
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
    return "retrieve"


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


def build_agent_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classify_query", classify_query)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("retrieve", retrieve)
    graph.add_node("retry_retrieve", retry_retrieve)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("verify_citations", verify_citations)
    graph.add_node("direct_answer", direct_answer)
    graph.add_node("out_of_scope_answer", out_of_scope_answer)

    graph.add_edge(START, "classify_query")
    graph.add_conditional_edges("classify_query", route_after_classify)
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_edge("retry_retrieve", "retrieve")
    graph.add_conditional_edges("grade_documents", route_after_grade)
    graph.add_edge("generate_answer", "verify_citations")
    graph.add_conditional_edges("verify_citations", route_after_verify)
    graph.add_edge("direct_answer", END)
    graph.add_edge("out_of_scope_answer", END)

    return graph.compile()


agent_graph = build_agent_graph()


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
        "messages": [],
    }

    result = agent_graph.invoke(initial_state)

    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "route": result.get("route", "factual_lookup"),
        "retrieval_retries": result.get("retrieval_retries", 0),
        "verification_retries": result.get("verification_retries", 0),
    }
