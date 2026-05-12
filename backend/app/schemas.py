"""
schemas.py
Pydantic request / response models for Voice Agent Pro.

Expanded to carry:
  - action_taken         visible in UI as a distinct "Action" row
  - intents              list of all intents detected (supports compound commands)
  - primary_intent       dominant intent for UI badge colouring
  - pending_confirmation True when human-in-the-loop gate is waiting for approval
  - transcript           STT output (populated by /voice route only)
"""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


# ── Requests ───────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message:    str = Field(..., min_length=1, description="User's text message.")
    session_id: str = Field(default="default", description="Session identifier.")
    confirmed:  bool = Field(
        default=False,
        description="Set True when the user approves a human-in-the-loop confirmation.",
    )


class ConfirmRequest(BaseModel):
    """Sent by the UI when the user clicks Yes/No on a pending confirmation."""
    session_id: str  = Field(..., description="Session this confirmation belongs to.")
    approved:   bool = Field(..., description="True = proceed, False = cancel.")



# ── Responses ──────────────────────────────────────────────────────────────

class AgentResponse(BaseModel):
    """
    Unified response returned by both /chat and /voice endpoints.
    """
    # Core
    reply:          str             = Field(..., description="Agent's natural-language reply.")
    primary_intent: str             = Field(default="chat", description="Dominant intent label.")
    intents:        List[str]       = Field(default_factory=list, description="All detected intents.")
    action_taken:   str             = Field(default="", description="Human-readable action description.")
    files_affected: List[str]       = Field(default_factory=list, description="Filenames created/modified/deleted.")

    # Human-in-the-loop
    pending_confirmation: bool      = Field(
        default=False,
        description="True when the agent is waiting for user confirmation before executing.",
    )

    # Voice-only
    transcript:     Optional[str]   = Field(default=None, description="STT transcript (voice input only).")


class FileInfo(BaseModel):
    filename:    str
    size_bytes:  int
    modified_at: str   # ISO-8601


class ListFilesResponse(BaseModel):
    files: List[FileInfo]
    total: int


class FileContentResponse(BaseModel):
    filename:   str
    content:    str
    size_bytes: int
