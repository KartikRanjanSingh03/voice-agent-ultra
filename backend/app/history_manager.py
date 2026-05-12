"""
history_manager.py
Lightweight history tracking for files and chat sessions.
Stores only metadata: name, timestamp, brief summary (not full content).
"""

import json
import os
from datetime import datetime
from typing import Optional, Dict, List


HISTORY_PATH = os.path.join(os.path.dirname(__file__), "../history/history.json")


def _ensure_history_exists():
    """Create history.json if it doesn't exist."""
    if not os.path.exists(HISTORY_PATH):
        os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
        with open(HISTORY_PATH, "w") as f:
            json.dump({"chats": [], "files": []}, f, indent=2)


def add_file_to_history(filename: str, summary: str, file_type: str = "code") -> None:
    """
    Log a generated file to history (brief summary only, no content).
    
    Args:
        filename: Name of the file created
        summary: One-line summary of what the file does
        file_type: "code", "document", etc.
    """
    _ensure_history_exists()
    
    with open(HISTORY_PATH, "r") as f:
        history = json.load(f)
    
    history["files"].append({
        "filename": filename,
        "summary": summary,
        "type": file_type,
        "created_at": datetime.now().isoformat(),
    })
    
    # Keep only last 50 files
    if len(history["files"]) > 50:
        history["files"] = history["files"][-50:]
    
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)


def add_chat_to_history(session_id: str, user_input: str, summary: str) -> None:
    """
    Log a chat interaction (brief summary only).
    
    Args:
        session_id: Session identifier
        user_input: The user's original message
        summary: One-line summary of agent's response/action
    """
    _ensure_history_exists()
    
    with open(HISTORY_PATH, "r") as f:
        history = json.load(f)
    
    history["chats"].append({
        "session_id": session_id,
        "user_input": user_input[:100],  # First 100 chars only
        "summary": summary[:150],  # Brief summary
        "timestamp": datetime.now().isoformat(),
    })
    
    # Keep only last 100 chat entries
    if len(history["chats"]) > 100:
        history["chats"] = history["chats"][-100:]
    
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)


def get_file_history(limit: int = 10) -> List[Dict]:
    """Get brief history of last N created files."""
    _ensure_history_exists()
    
    with open(HISTORY_PATH, "r") as f:
        history = json.load(f)
    
    return history["files"][-limit:]


def get_chat_history(session_id: Optional[str] = None, limit: int = 10) -> List[Dict]:
    """
    Get brief chat history.
    
    Args:
        session_id: Filter by session (None = all sessions)
        limit: Number of recent entries to return
    """
    _ensure_history_exists()
    
    with open(HISTORY_PATH, "r") as f:
        history = json.load(f)
    
    chats = history["chats"]
    if session_id:
        chats = [c for c in chats if c["session_id"] == session_id]
    
    return chats[-limit:]


def clear_history() -> None:
    """Clear all history (for testing or reset)."""
    _ensure_history_exists()
    with open(HISTORY_PATH, "w") as f:
        json.dump({"chats": [], "files": []}, f, indent=2)
