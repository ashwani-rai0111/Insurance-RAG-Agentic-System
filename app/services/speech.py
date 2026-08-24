"""OpenAI speech-to-text and text-to-speech helpers."""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path

from openai import OpenAI

from app.config import settings

logger = logging.getLogger(__name__)


def _get_client() -> OpenAI:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in `.env`.")
    return OpenAI(api_key=settings.openai_api_key)


def _sanitize_for_tts(text: str) -> str:
    """Strip markdown and citation blocks so TTS reads naturally."""
    cleaned = re.sub(r"---[\s\S]*", "", text)
    cleaned = re.sub(r"\*\*Sources:\*\*[\s\S]*", "", cleaned)
    cleaned = re.sub(r"\*Tools used:[\s\S]*", "", cleaned)
    cleaned = re.sub(r"\*Route:[\s\S]*", "", cleaned)
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*(.+?)\*", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > settings.max_tts_chars:
        logger.warning("TTS input truncated from %d to %d chars", len(cleaned), settings.max_tts_chars)
        cleaned = cleaned[: settings.max_tts_chars]
    return cleaned


def transcribe_audio(audio_path: str) -> str:
    """Transcribe a local audio file using OpenAI Whisper."""
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    client = _get_client()
    with path.open("rb") as audio_file:
        response = client.audio.transcriptions.create(
            model=settings.whisper_model,
            file=audio_file,
        )
    transcript = (response.text or "").strip()
    if not transcript:
        raise ValueError("No speech detected in the recording.")
    return transcript


def synthesize_speech(text: str, output_path: str | None = None) -> str:
    """Convert text to speech and write an MP3 file. Returns the output path."""
    spoken_text = _sanitize_for_tts(text)
    if not spoken_text:
        raise ValueError("No speakable text in the response.")

    settings.audio_output_path.mkdir(parents=True, exist_ok=True)
    out_path = Path(output_path) if output_path else settings.audio_output_path / f"tts_{uuid.uuid4().hex}.mp3"

    client = _get_client()
    with client.audio.speech.with_streaming_response.create(
        model=settings.tts_model,
        voice=settings.tts_voice,
        input=spoken_text,
        speed=settings.tts_speed,
    ) as response:
        response.stream_to_file(str(out_path))

    return str(out_path)
