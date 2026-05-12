"""
utils.py
Speech-to-Text and audio processing helpers.

Uses Groq's Whisper API (whisper-large-v3) for transcription.
Audio bytes are written to a temp file, transcribed, then cleaned up.
"""

from __future__ import annotations

import os
import tempfile
import logging
from pathlib import Path

from groq import Groq
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Supported audio MIME types accepted by Groq Whisper
_MIME_MAP: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
}

WHISPER_MODEL = "whisper-large-v3"


def detect_audio_format(filename: str) -> str:
    """
    Infer the MIME type from the file extension.

    Args:
        filename: Original filename with extension (e.g. 'voice.wav').

    Returns:
        MIME type string.

    Raises:
        ValueError: If the extension is not in the supported list.
    """
    ext = Path(filename).suffix.lower()
    mime = _MIME_MAP.get(ext)
    if not mime:
        supported = ", ".join(_MIME_MAP.keys())
        raise ValueError(
            f"Unsupported audio format '{ext}'. Supported formats: {supported}"
        )
    return mime


def save_temp_audio(audio_bytes: bytes, suffix: str = ".wav") -> Path:
    """
    Persist raw audio bytes to a temporary file on disk.

    Groq's Whisper endpoint requires a file path, not raw bytes.

    Args:
        audio_bytes: Raw binary audio data.
        suffix:      File extension including the dot (default '.wav').

    Returns:
        Path object pointing to the created temp file.
    """
    tmp = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix,
        prefix="voice_agent_",
    )
    tmp.write(audio_bytes)
    tmp.flush()
    tmp.close()
    logger.debug("Saved temp audio: %s (%d bytes)", tmp.name, len(audio_bytes))
    return Path(tmp.name)


def cleanup_temp(path: Path) -> None:
    """
    Remove a temporary audio file from disk.

    Silently ignores missing files so this is safe to call in finally blocks.

    Args:
        path: Path to the temp file to delete.
    """
    try:
        path.unlink(missing_ok=True)
        logger.debug("Deleted temp file: %s", path)
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not delete temp file %s: %s", path, exc)


def transcribe_audio(audio_bytes: bytes, original_filename: str) -> str:
    """
    Transcribe audio bytes to text using Groq's Whisper API.

    Flow:
        1. Detect MIME type from filename extension.
        2. Write bytes to a temp file.
        3. Call Groq Whisper (whisper-large-v3).
        4. Clean up the temp file.
        5. Return the transcript string.

    Args:
        audio_bytes:       Raw audio binary data.
        original_filename: Original filename — used only for extension detection.

    Returns:
        Transcribed text string.

    Raises:
        ValueError:  Unsupported audio format.
        RuntimeError: Groq API error.
    """
    api_key = os.getenv("groq_api_key") or os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in environment / .env")

    client = Groq(api_key=api_key, timeout=60.0)  # 60 second timeout

    # Determine file extension and MIME type
    ext = Path(original_filename).suffix.lower() or ".wav"
    detect_audio_format(original_filename)  # raises early if unsupported

    temp_path = save_temp_audio(audio_bytes, suffix=ext)
    try:
        logger.info("Transcribing audio via Groq Whisper (%s)…", WHISPER_MODEL)
        with open(temp_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model=WHISPER_MODEL,
                file=(original_filename, audio_file),
                response_format="text",
            )
        transcript = transcription if isinstance(transcription, str) else transcription.text
        logger.info("Transcription complete (%d chars)", len(transcript))
        return transcript.strip()
    except Exception as exc:
        logger.error("Groq Whisper transcription failed: %s", exc)
        raise RuntimeError(f"Transcription failed: {exc}") from exc
    finally:
        cleanup_temp(temp_path)
