"""Gradio chat UI for CorpKB Agent with synthetic data RAG."""

import logging
import time
from collections.abc import Iterator

import gradio as gr

from app.agent.graph import stream_agent
from app.config import settings
from app.retrieval.embeddings import warmup_embeddings
from app.retrieval.pinecone_client import ensure_pinecone_index
from app.retrieval.reranker import warmup_reranker
from app.services.speech import synthesize_speech, transcribe_audio
from app.synthetic.ingest import ingest_synthetic_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LATENCY_IDLE = "Response time: —"


def _format_latency(elapsed_ms: float, step_timings: dict | None = None) -> str:
    seconds = elapsed_ms / 1000.0
    label = f"Response time: {seconds:.2f}s ({elapsed_ms:.0f} ms)"
    if step_timings:
        from app.agent.graph import format_step_timings

        breakdown = format_step_timings(step_timings)
        if breakdown:
            label = f"{label} | {breakdown}"
    return label


def _format_sources(sources: list[dict]) -> str:
    if not sources:
        return ""
    lines = ["**Sources:**"]
    seen = set()
    for src in sources:
        key = (src.get("document"), src.get("snippet", "")[:80])
        if key in seen:
            continue
        seen.add(key)
        doc = src.get("document", "unknown")
        score = src.get("score", 0)
        snippet = src.get("snippet", "")[:200].replace("\n", " ")
        lines.append(f"- **{doc}** (score: {score:.2f}): {snippet}...")
    return "\n".join(lines)


def _normalize_department(department: str | None) -> str | None:
    if department and department != "All":
        return department
    return None


def _compose_reply(result: dict) -> str:
    answer = result.get("answer", "")
    sources_md = _format_sources(result.get("sources", []))
    route = result.get("route", "")
    tools_used = result.get("tools_used", [])
    full_reply = answer
    if sources_md:
        full_reply += f"\n\n---\n{sources_md}"
    if tools_used:
        full_reply += f"\n\n*Tools used: {', '.join(tools_used)}*"
    if route:
        full_reply += f"\n\n*Route: {route}*"
    return full_reply


def _history_snapshot(history: list) -> list:
    return [dict(item) for item in history]


def _stream_reply(message: str, department: str | None, history: list):
    """Yield (history, status_label, final_event) as the answer is written."""
    history.append({"role": "assistant", "content": ""})
    if not settings.openai_api_key:
        history[-1]["content"] = "Error: OPENAI_API_KEY is not set in `.env`."
        yield _history_snapshot(history), LATENCY_IDLE, None
        return

    visible = ""
    final = None
    try:
        for event in stream_agent(message, department=_normalize_department(department)):
            event_type = event["type"]
            if event_type == "status":
                label = event.get("label") or "Working…"
                if not visible:
                    history[-1]["content"] = f"*{label}*"
                yield _history_snapshot(history), label, None
            elif event_type == "token":
                visible += event.get("text") or ""
                history[-1]["content"] = visible
                yield _history_snapshot(history), "Writing the answer…", None
            elif event_type == "reset":
                visible = ""
                history[-1]["content"] = "*Rewriting the answer…*"
                yield _history_snapshot(history), "Rewriting the answer…", None
            elif event_type == "done":
                final = event
    except Exception as exc:
        history[-1]["content"] = f"Error: {exc}"
        yield _history_snapshot(history), LATENCY_IDLE, None
        return

    if final is None:
        history[-1]["content"] = visible or "Error: the assistant returned no answer."
        yield _history_snapshot(history), LATENCY_IDLE, None
        return

    history[-1]["content"] = _compose_reply(final)
    yield _history_snapshot(history), None, final


def chat(message: str, history: list, department: str | None) -> Iterator[tuple[str, list, str]]:
    if not message.strip():
        yield "", history, LATENCY_IDLE
        return

    history = list(history or [])
    history.append({"role": "user", "content": message})
    started = time.perf_counter()
    for updated, label, final in _stream_reply(message, department, history):
        if final is None:
            yield "", updated, label
            continue
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        yield "", updated, _format_latency(elapsed_ms, final.get("step_timings") or {})


def voice_chat(
    audio_path: str | None,
    history: list,
    department: str | None,
) -> Iterator[tuple[list, str, str | None, str]]:
    history = list(history or [])
    started = time.perf_counter()

    if not audio_path:
        yield history, "No audio recorded — please try again.", None, LATENCY_IDLE
        return

    try:
        transcript = transcribe_audio(audio_path)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        yield history, f"Transcription error: {exc}", None, _format_latency(elapsed_ms)
        return

    history.append({"role": "user", "content": f"[Voice] {transcript}"})
    for updated, label, event in _stream_reply(transcript, department, history):
        if event is None:
            yield updated, transcript, None, label
            continue

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        latency_label = _format_latency(elapsed_ms, event.get("step_timings") or {})
        yield updated, transcript, None, latency_label

        audio_out = None
        try:
            audio_out = synthesize_speech(event.get("answer") or "")
        except Exception as exc:
            logger.warning("TTS failed: %s", exc)
        yield updated, transcript, audio_out, latency_label


def build_ui() -> gr.Blocks:
    departments = ["All", "Sales", "Underwriting", "Claims", "Human Resources", "Actuarial", "HR"]

    with gr.Blocks(title="CorpKB Agent") as demo:
        gr.Markdown("# Insurance Assistant Knowledge Base")

        with gr.Row():
            dept_filter = gr.Dropdown(
                choices=departments,
                value="All",
                label="Department filter (optional)",
            )

        chatbot = gr.Chatbot(label="Chat", height=450)
        latency_status = gr.Textbox(
            value=LATENCY_IDLE,
            label="Latency",
            interactive=False,
            elem_id="response-latency",
        )
        msg = gr.Textbox(
            label="Your question",
            placeholder="e.g. Who won an award in Claims? What auto insurance products do we offer?",
        )

        with gr.Row():
            submit = gr.Button("Send", variant="primary")
            clear = gr.Button("Clear")

        gr.Examples(
            examples=[
                "Who are the top 5 best employees?",
                "What insurance products target small businesses?",
                "Which employees work in the Claims department?",
                "What is the monthly premium for the Comprehensive Health Plan?",
                "Who won an Excellence award in 2024?",
            ],
            inputs=msg,
        )

        gr.Markdown("### Voice")
        with gr.Row():
            voice_input = gr.Audio(
                sources=["microphone"],
                type="filepath",
                label="Record your question",
            )
            voice_submit = gr.Button("Ask with Voice", variant="secondary")

        transcript_box = gr.Textbox(label="Transcript", interactive=False)
        voice_output = gr.Audio(label="Voice response", interactive=False)

        msg.submit(chat, [msg, chatbot, dept_filter], [msg, chatbot, latency_status])
        submit.click(chat, [msg, chatbot, dept_filter], [msg, chatbot, latency_status])
        clear.click(lambda: ([], "", LATENCY_IDLE), outputs=[chatbot, msg, latency_status])
        voice_submit.click(
            voice_chat,
            [voice_input, chatbot, dept_filter],
            [chatbot, transcript_box, voice_output, latency_status],
        )

    return demo


def main() -> None:
    logger.info("Warming up models...")
    if settings.uses_pinecone:
        ensure_pinecone_index()
    warmup_embeddings()
    warmup_reranker()
    settings.audio_output_path.mkdir(parents=True, exist_ok=True)

    logger.info("Clearing old data and ingesting synthetic dataset...")
    stats = ingest_synthetic_dataset(clear_existing=True)
    logger.info("Ready: %s", stats)

    demo = build_ui()
    demo.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
