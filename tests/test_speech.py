from unittest.mock import MagicMock, patch

import pytest

from app.services import speech


def test_sanitize_for_tts_strips_markdown_and_sources():
    text = (
        "The answer is 42.\n\n---\n**Sources:**\n- doc.txt\n\n"
        "*Tools used: vector_search*\n*Route: factual_lookup*"
    )
    cleaned = speech._sanitize_for_tts(text)
    assert cleaned == "The answer is 42."


def test_sanitize_for_tts_truncates_long_text(monkeypatch):
    monkeypatch.setattr(speech.settings, "max_tts_chars", 10)
    assert speech._sanitize_for_tts("hello world this is long") == "hello worl"


@patch("app.services.speech._get_client")
def test_transcribe_audio(mock_get_client, tmp_path):
    audio_file = tmp_path / "sample.webm"
    audio_file.write_bytes(b"fake-audio")

    mock_client = MagicMock()
    mock_client.audio.transcriptions.create.return_value = MagicMock(text="Who won the award?")
    mock_get_client.return_value = mock_client

    result = speech.transcribe_audio(str(audio_file))
    assert result == "Who won the award?"
    mock_client.audio.transcriptions.create.assert_called_once()


@patch("app.services.speech._get_client")
def test_transcribe_audio_empty_raises(mock_get_client, tmp_path):
    audio_file = tmp_path / "empty.webm"
    audio_file.write_bytes(b"fake-audio")

    mock_client = MagicMock()
    mock_client.audio.transcriptions.create.return_value = MagicMock(text="  ")
    mock_get_client.return_value = mock_client

    with pytest.raises(ValueError, match="No speech detected"):
        speech.transcribe_audio(str(audio_file))


@patch("app.services.speech._get_client")
def test_synthesize_speech(mock_get_client, tmp_path, monkeypatch):
    monkeypatch.setattr(speech.settings, "audio_output_dir", str(tmp_path))

    mock_stream = MagicMock()
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=False)
    mock_stream.stream_to_file = MagicMock()

    mock_client = MagicMock()
    mock_client.audio.speech.with_streaming_response.create.return_value = mock_stream
    mock_get_client.return_value = mock_client

    out_path = speech.synthesize_speech("Hello **world**")
    assert out_path.endswith(".mp3")
    mock_stream.stream_to_file.assert_called_once()


def test_synthesize_speech_no_api_key(monkeypatch):
    monkeypatch.setattr(speech.settings, "openai_api_key", "")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        speech.synthesize_speech("hello")
