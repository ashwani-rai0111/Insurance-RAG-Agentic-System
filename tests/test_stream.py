from types import SimpleNamespace

from app.agent.graph import translate_agent_stream
from app.api.routes.chat import format_sse, iter_sse_frames


def _msg(text: str):
    return SimpleNamespace(content=text)


def test_translate_streams_answer_tokens_and_status():
    chunks = [
        ("tasks", {"name": "classify_query", "input": {}}),
        ("messages", (_msg("factual_lookup"), {"langgraph_node": "classify_query"})),
        ("tasks", {"name": "classify_query", "result": {"route": "factual_lookup"}}),
        ("tasks", {"name": "generate_answer", "input": {}}),
        ("messages", (_msg("The "), {"langgraph_node": "generate_answer"})),
        ("messages", (_msg("premium is $20."), {"langgraph_node": "generate_answer"})),
        ("messages", (_msg("The premium is $20."), {"langgraph_node": "generate_answer"})),
        (
            "values",
            {
                "answer": "The premium is $20.",
                "sources": [{"document": "plans.txt", "snippet": "20", "score": 0.9}],
                "route": "factual_lookup",
                "tools_used": ["search_knowledge_base"],
                "retrieval_retries": 0,
                "verification_retries": 0,
                "citations_valid": True,
                "step_timings": {"generate": 12.0},
            },
        ),
    ]

    events = list(translate_agent_stream(chunks, max_verification_retries=2))

    assert [event["type"] for event in events] == ["status", "status", "token", "token", "done"]
    assert events[0]["stage"] == "classify"
    assert events[1]["stage"] == "generate"
    assert events[2]["text"] == "The "
    assert events[3]["text"] == "premium is $20."
    assert events[4]["answer"] == "The premium is $20."
    assert events[4]["sources"][0]["document"] == "plans.txt"
    assert events[4]["tools_used"] == ["search_knowledge_base"]


def test_translate_resets_when_citation_check_asks_for_another_draft():
    chunks = [
        ("messages", (_msg("Draft one."), {"langgraph_node": "generate_answer"})),
        ("updates", {"verify_citations": {"citations_valid": False, "verification_retries": 1}}),
        ("messages", (_msg("Draft two."), {"langgraph_node": "generate_answer"})),
        ("updates", {"verify_citations": {"citations_valid": False, "verification_retries": 2}}),
        ("values", {"answer": "Draft two.", "sources": [], "route": "factual_lookup"}),
    ]

    events = list(translate_agent_stream(chunks, max_verification_retries=2))
    types = [event["type"] for event in events]

    assert types == ["token", "reset", "token", "done"]
    assert events[0]["text"] == "Draft one."
    assert events[2]["text"] == "Draft two."
    assert events[3]["answer"] == "Draft two."


def test_format_sse_frame():
    frame = format_sse({"type": "token", "text": "Hello"})
    assert frame == 'event: token\ndata: {"text": "Hello"}\n\n'


def test_iter_sse_frames_emits_error_event(monkeypatch):
    def _boom(question, department=None):
        raise RuntimeError("stream broke")
        yield  # pragma: no cover

    monkeypatch.setattr("app.api.routes.chat.stream_agent", _boom)

    frames = list(iter_sse_frames("What is the premium?", None))
    assert frames == ['event: error\ndata: {"detail": "stream broke"}\n\n']
