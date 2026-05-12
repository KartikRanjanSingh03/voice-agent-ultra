"""
main.py
FastAPI entry point for Voice Agent Pro.

Routes:
  POST /chat            — text input → agent → AgentResponse
  POST /voice           — audio upload → STT → agent → AgentResponse
  POST /confirm         — human-in-the-loop: approve / cancel a pending action
  GET  /files           — list all files in output/
  GET  /files/{name}    — read a specific output file
  DELETE /files/{name}  — delete a specific output file
  GET  /health          — liveness check
"""

from __future__ import annotations

import asyncio
import os
import logging
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from .app.agent import run_agent
from .app.utils import transcribe_audio
from .app.schemas import (
    ChatRequest,
    ConfirmRequest,
    AgentResponse,
    ListFilesResponse,
    FileInfo,
    FileContentResponse,
)
from .app.history_manager import get_file_history, get_chat_history

# ── Bootstrap ──────────────────────────────────────────────────────────────

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger(__name__)

from .app.tools import OUTPUT_DIR                  # single source of truth


# Thread pool — keeps blocking agent/STT work off the async event loop
EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="agent_")

# ── Human-in-the-loop pending store ───────────────────────────────────────
# Maps session_id → the last AgentResponse that had pending_confirmation=True
# so that /confirm can re-invoke run_agent with confirmed=True.

_pending: dict[str, dict] = {}   # session_id → {user_text, history}

# ── App ────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Voice Agent Pro",
    description="Multimodal AI agent: voice / text → intent → tool execution.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health_check():
    return {"status": "ok", "output_dir": str(OUTPUT_DIR)}


@app.post("/chat", response_model=AgentResponse, tags=["Agent"])
async def chat_endpoint(body: ChatRequest):
    """
    Accept plain text, run through the LangGraph agent, return AgentResponse.
    If the agent returns pending_confirmation=True, the result is cached and
    the UI is expected to call POST /confirm to proceed.
    """
    logger.info("POST /chat  session=%s  message=%.80r", body.session_id, body.message)
    try:
        loop   = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            EXECUTOR, run_agent, body.message, body.session_id, body.confirmed,
        )
    except Exception as exc:
        logger.error("Agent error: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))

    # Cache if confirmation is still pending
    if result.get("pending_confirmation"):
        _pending[body.session_id] = {"user_text": body.message}

    return AgentResponse(**result)


@app.post("/voice", response_model=AgentResponse, tags=["Agent"])
async def voice_endpoint(
    audio:      UploadFile = File(...),
    session_id: str        = Form(default="default"),
):
    """
    Accept an audio upload → Groq Whisper STT → agent → AgentResponse.
    """
    logger.info("POST /voice  session=%s  file=%s", session_id, audio.filename)

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty audio file.")

    # STT
    try:
        loop       = asyncio.get_running_loop()
        transcript = await loop.run_in_executor(
            EXECUTOR, transcribe_audio, audio_bytes, audio.filename or "upload.wav",
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except Exception as exc:
        logger.error("STT error: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))

    if not transcript:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Transcription returned empty text. Please try again.",
        )

    logger.info("Transcript: %.120r", transcript)

    # Agent
    try:
        loop   = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            EXECUTOR, run_agent, transcript, session_id, False,
        )
    except Exception as exc:
        logger.error("Agent error: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))

    if result.get("pending_confirmation"):
        _pending[session_id] = {"user_text": transcript}

    return AgentResponse(transcript=transcript, **result)


@app.post("/confirm", response_model=AgentResponse, tags=["Agent"])
async def confirm_endpoint(body: ConfirmRequest):
    """
    Human-in-the-loop confirmation gate.

    The UI calls this after presenting the pending action to the user.
    - approved=True  → re-run agent with confirmed=True so it bypasses the gate
    - approved=False → cancel; return a polite cancellation message
    """
    pending = _pending.pop(body.session_id, None)

    if not pending:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No pending action found for session '{body.session_id}'.",
        )

    if not body.approved:
        return AgentResponse(
            reply         = "❌ Action cancelled. No files were created or modified.",
            action_taken  = "User cancelled the operation.",
            primary_intent= "chat",
            intents       = ["chat"],
        )

    # Re-run with confirmed=True
    user_text = pending["user_text"]
    try:
        loop   = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            EXECUTOR, run_agent, user_text, body.session_id, True,
        )
    except Exception as exc:
        logger.error("Confirmed agent run failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))

    return AgentResponse(**result)


# ── File management routes ─────────────────────────────────────────────────

@app.get("/files", response_model=ListFilesResponse, tags=["Files"])
def list_files_endpoint():
    files: list[FileInfo] = []
    for entry in sorted(OUTPUT_DIR.iterdir()):
        if entry.is_file() and entry.name != ".gitkeep":
            stat = entry.stat()
            files.append(FileInfo(
                filename    = entry.name,
                size_bytes  = stat.st_size,
                modified_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            ))
    return ListFilesResponse(files=files, total=len(files))


@app.get("/files/{filename}", response_model=FileContentResponse, tags=["Files"])
def read_file_endpoint(filename: str):
    path = OUTPUT_DIR / filename
    if not str(path.resolve()).startswith(str(OUTPUT_DIR)):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"'{filename}' not found.")
    content = path.read_text(encoding="utf-8")
    return FileContentResponse(filename=filename, content=content, size_bytes=len(content.encode()))


@app.delete("/files/{filename}", tags=["Files"])
def delete_file_endpoint(filename: str):
    path = OUTPUT_DIR / filename
    if not str(path.resolve()).startswith(str(OUTPUT_DIR)):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"'{filename}' not found.")
    path.unlink()
    logger.info("Deleted via API: %s", path)
    return {"deleted": filename}


# ── History routes ────────────────────────────────────────────────────────

@app.get("/history/files", tags=["History"])
def get_files_history(limit: int = 10):
    """Get brief history of recently created files (name + summary only)."""
    return {"files": get_file_history(limit=limit)}


@app.get("/history/chats", tags=["History"])
def get_chats_history(session_id: str = None, limit: int = 10):
    """Get brief chat history (no full conversations, just summaries)."""
    return {"chats": get_chat_history(session_id=session_id, limit=limit)}