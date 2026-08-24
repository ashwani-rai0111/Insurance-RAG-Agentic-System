"""Gradio chat UI for CorpKB Agent with synthetic data RAG."""

import logging
import time

import gradio as gr

from app.agent.graph import run_agent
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


def _run_query(message: str, department: str | None) -> dict:
    if not settings.openai_api_key:
        return {"error": "OPENAI_API_KEY is not set in `.env`."}

    dept = _normalize_department(department)
    try:
        result = run_agent(message, department=dept)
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
        return {
            "answer": answer,
            "full_reply": full_reply,
            "step_timings": result.get("step_timings") or {},
            "latency_ms": float(result.get("latency_ms", 0.0)),
        }
    except Exception as exc:
        return {"error": str(exc)}


def chat(message: str, history: list, department: str | None) -> tuple[str, list, str]:
    if not message.strip():
        return "", history, LATENCY_IDLE

    history = list(history or [])
    started = time.perf_counter()
    result = _run_query(message, department)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    full_reply = result.get("full_reply") or f"Error: {result.get('error', 'Unknown error')}"
    step_timings = result.get("step_timings") or {}

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": full_reply})
    return "", history, _format_latency(elapsed_ms, step_timings)


def voice_chat(
    audio_path: str | None,
    history: list,
    department: str | None,
) -> tuple[list, str, str | None, str]:
    history = list(history or [])
    started = time.perf_counter()

    if not audio_path:
        return history, "No audio recorded — please try again.", None, LATENCY_IDLE

    try:
        transcript = transcribe_audio(audio_path)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return history, f"Transcription error: {exc}", None, _format_latency(elapsed_ms)

    result = _run_query(transcript, department)
    if "error" in result:
        history.append({"role": "user", "content": f"[Voice] {transcript}"})
        history.append({"role": "assistant", "content": f"Error: {result['error']}"})
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return history, transcript, None, _format_latency(elapsed_ms)

    full_reply = result["full_reply"]
    history.append({"role": "user", "content": f"[Voice] {transcript}"})
    history.append({"role": "assistant", "content": full_reply})

    # Capture answer-ready latency before TTS so the status reflects time-to-text-answer.
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    latency_label = _format_latency(elapsed_ms, result.get("step_timings") or {})

    audio_out = None
    try:
        audio_out = synthesize_speech(result["answer"])
    except Exception as exc:
        logger.warning("TTS failed: %s", exc)

    return history, transcript, audio_out, latency_label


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
