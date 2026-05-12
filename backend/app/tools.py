"""
tools.py
LangGraph @tool-decorated functions for sandboxed file operations.

All operations are restricted to OUTPUT_DIR (from .env).
Any path that resolves outside OUTPUT_DIR raises PermissionError immediately.
"""

from __future__ import annotations

import os
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Output directory — resolved once at import time
# ---------------------------------------------------------------------------

def _get_output_dir() -> Path:
    """
    Resolve OUTPUT_DIR relative to the *project root* (two levels up from
    this file: tools.py → app/ → backend/ → project root), so that it
    works regardless of the process's current working directory.
    """
    raw = os.getenv("OUTPUT_DIR", "")
    if raw:
        candidate = Path(raw)
        if candidate.is_absolute():
            path = candidate
        else:
            # Anchor relative paths to the project root, not os.getcwd()
            project_root = Path(__file__).resolve().parent.parent.parent
            path = (project_root / raw).resolve()
    else:
        # Default: <project_root>/backend/output
        path = Path(__file__).resolve().parent.parent / "output"
    path.mkdir(parents=True, exist_ok=True)
    logger.info("OUTPUT_DIR resolved to: %s", path)
    return path


OUTPUT_DIR: Path = _get_output_dir()


# ---------------------------------------------------------------------------
# Private sandbox guard
# ---------------------------------------------------------------------------

def _resolve_safe_path(filename: str) -> Path:
    """
    Resolve *filename* relative to OUTPUT_DIR and assert it stays inside it.

    Prevents path-traversal attacks like '../../etc/passwd'.

    Args:
        filename: Bare filename or relative sub-path (e.g. 'report.txt').

    Returns:
        Absolute Path inside OUTPUT_DIR.

    Raises:
        PermissionError: If the resolved path escapes OUTPUT_DIR.
        ValueError:      If filename is empty.
    """
    if not filename or not filename.strip():
        raise ValueError("Filename must not be empty.")

    # Strip leading slashes / backslashes so Path doesn't treat it as absolute
    safe_name = filename.lstrip("/\\")
    resolved = (OUTPUT_DIR / safe_name).resolve()

    if not str(resolved).startswith(str(OUTPUT_DIR)):
        raise PermissionError(
            f"Access denied: '{filename}' resolves outside the output directory."
        )
    return resolved


# ---------------------------------------------------------------------------
# Tool implementations (raw, non-decorated functions)
# ---------------------------------------------------------------------------

def create_file(filename: str, content: str) -> str:
    """
    Create a NEW file inside the protected output directory.

    Use this when the user asks to create, write, or generate a new file.
    Fails if the file already exists — use overwrite_file to replace.

    Args:
        filename: Name of the file to create (e.g. 'notes.txt').
        content:  Text content to write into the file.

    Returns:
        Confirmation message with the full path.
    """
    path = _resolve_safe_path(filename)
    if path.exists():
        return (
            f"❌ File '{filename}' already exists. "
            "Use overwrite_file to replace it or append_to_file to add content."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    logger.info("Created file: %s", path)
    return f"✅ File created: {filename} ({len(content)} chars written)"


def overwrite_file(filename: str, content: str) -> str:
    """
    Create or completely replace a file inside the protected output directory.

    Use this when the user wants to update/rewrite an existing file, or create
    one without caring whether it already exists.

    Args:
        filename: Name of the file to create or overwrite.
        content:  New text content (replaces everything previously in the file).

    Returns:
        Confirmation message.
    """
    path = _resolve_safe_path(filename)
    existed = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    action = "Overwritten" if existed else "Created"
    logger.info("%s file: %s", action, path)
    return f"✅ {action}: {filename} ({len(content)} chars)"


def read_file(filename: str) -> str:
    """
    Read and return the full text content of a file in the output directory.

    Use this when the user asks to view, show, read, or print a file.

    Args:
        filename: Name of the file to read.

    Returns:
        The file's text content.
    """
    path = _resolve_safe_path(filename)
    if not path.exists():
        return f"❌ File not found: '{filename}'. Use list_output_files to see available files."
    content = path.read_text(encoding="utf-8")
    logger.info("Read file: %s (%d chars)", path, len(content))
    return content


def append_to_file(filename: str, content: str) -> str:
    """
    Append text to the end of an existing file in the output directory.

    Adds a newline separator before the new content if the file is not empty.
    Use this when the user says 'add to', 'append', or 'insert at end'.

    Args:
        filename: Name of the file to append to.
        content:  Text to add at the end of the file.

    Returns:
        Confirmation message.
    """
    path = _resolve_safe_path(filename)
    if not path.exists():
        return f"❌ File not found: '{filename}'. Use create_file to create it first."
    existing = path.read_text(encoding="utf-8")
    separator = "\n" if existing and not existing.endswith("\n") else ""
    path.write_text(existing + separator + content, encoding="utf-8")
    logger.info("Appended to file: %s (+%d chars)", path, len(content))
    return f"✅ Appended {len(content)} chars to '{filename}'"


def delete_file(filename: str) -> str:
    """
    Permanently delete a file from the output directory.

    Use this when the user explicitly asks to delete or remove a file.

    Args:
        filename: Name of the file to delete.

    Returns:
        Confirmation message.
    """
    path = _resolve_safe_path(filename)
    if not path.exists():
        return f"❌ File not found: '{filename}'. Nothing was deleted."
    path.unlink()
    logger.info("Deleted file: %s", path)
    return f"✅ Deleted: '{filename}'"


def list_output_files() -> list[dict[str, Any]]:
    """
    List all files currently in the protected output directory.

    Use this when the user asks what files exist, to show the directory,
    or before reading/deleting a file to confirm it exists.

    Returns:
        List of dicts with keys: name, size_bytes, modified_at (ISO-8601).
    """
    files = []
    for entry in sorted(OUTPUT_DIR.iterdir()):
        if entry.is_file() and entry.name != ".gitkeep":
            stat = entry.stat()
            files.append({
                "name": entry.name,
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).isoformat(),
            })
    logger.info("Listed %d output files", len(files))
    return files


# ---------------------------------------------------------------------------
# LangChain tool-wrapped versions (for LLM binding)
# ---------------------------------------------------------------------------

@tool
def create_file_tool(filename: str, content: str) -> str:
    """Create a new file in the output directory."""
    return create_file(filename, content)


@tool
def overwrite_file_tool(filename: str, content: str) -> str:
    """Overwrite or create a file in the output directory."""
    return overwrite_file(filename, content)


@tool
def read_file_tool(filename: str) -> str:
    """Read a file from the output directory."""
    return read_file(filename)


@tool
def append_to_file_tool(filename: str, content: str) -> str:
    """Append content to a file in the output directory."""
    return append_to_file(filename, content)


@tool
def delete_file_tool(filename: str) -> str:
    """Delete a file from the output directory."""
    return delete_file(filename)


@tool
def list_output_files_tool() -> list[dict[str, Any]]:
    """List all files in the output directory."""
    return list_output_files()


# ---------------------------------------------------------------------------
# Convenience: all tools as a flat list for LangGraph tool binding
# ---------------------------------------------------------------------------

ALL_TOOLS = [
    create_file_tool,
    overwrite_file_tool,
    read_file_tool,
    append_to_file_tool,
    delete_file_tool,
    list_output_files_tool,
]
