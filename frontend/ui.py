"""
ui.py
Streamlit frontend for Voice Agent Pro.

Spec requirements met:
  ✅ Microphone input (st.audio_input — non-blocking, browser-native)
  ✅ Audio file upload
  ✅ Displays transcribed text
  ✅ Displays detected intent (badge per intent, supports compound list)
  ✅ Displays specific action taken (distinct "Action" row in every agent bubble)
  ✅ Displays final output / result
  ✅ All four intents: chat | write_code | summarize | file_op

Bonus features:
  ✅ Compound commands — multiple intent badges shown per message
  ✅ Human-in-the-loop — confirmation dialog for write_code / destructive file_op
  ✅ Graceful degradation — errors shown inline, never crashes the UI
  ✅ Session memory — conversation history preserved within session
"""

from __future__ import annotations

import time
import httpx
import streamlit as st

# ── Config ─────────────────────────────────────────────────────────────────

BACKEND_URL = "http://localhost:8000"
PAGE_TITLE  = "🎙️ Voice Agent Pro"

# Badge colour map — one colour per intent
INTENT_META = {
    "chat":       {"emoji": "💬", "label": "Chat",       "color": "#10b981"},
    "write_code": {"emoji": "💻", "label": "Write Code", "color": "#6366f1"},
    "summarize":  {"emoji": "📋", "label": "Summarize",  "color": "#3b82f6"},
    "file_op":    {"emoji": "📁", "label": "File Op",    "color": "#f59e0b"},
}

# ── Page setup ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .stApp { background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%); }
  [data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    border-right: 1px solid rgba(255,255,255,0.08);
  }

  /* ── Chat bubbles ── */
  .msg-user {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: #fff; padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    margin: 8px 0 8px 80px;
    font-size: 0.95rem; line-height: 1.55;
    box-shadow: 0 4px 15px rgba(99,102,241,0.3);
  }
  .msg-agent {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.1);
    color: #e2e8f0; padding: 14px 18px;
    border-radius: 18px 18px 18px 4px;
    margin: 8px 80px 8px 0;
    font-size: 0.95rem; line-height: 1.55;
    backdrop-filter: blur(10px);
  }

  /* ── Meta rows inside agent bubble ── */
  .meta-row {
    display: flex; align-items: center; flex-wrap: wrap;
    gap: 6px; margin-bottom: 8px;
  }
  .badge {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 3px 10px; border-radius: 99px;
    font-size: 0.72rem; font-weight: 600; color: #fff;
  }
  .action-row {
    font-size: 0.78rem; color: #94a3b8;
    background: rgba(255,255,255,0.05);
    border-left: 3px solid #475569;
    padding: 4px 10px; border-radius: 0 6px 6px 0;
    margin-bottom: 10px;
  }
  .transcript-box {
    background: rgba(99,102,241,0.1); border-left: 3px solid #6366f1;
    padding: 6px 12px; border-radius: 0 8px 8px 0;
    color: #a5b4fc; font-style: italic; margin-bottom: 10px; font-size: 0.85rem;
  }
  .separator { border: none; border-top: 1px solid rgba(255,255,255,0.08); margin: 8px 0; }

  /* ── Confirmation banner ── */
  .confirm-box {
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid #f59e0b;
    border-radius: 12px; padding: 14px 18px; margin: 10px 0;
    color: #fcd34d; font-size: 0.92rem; line-height: 1.6;
  }

  /* ── Sidebar ── */
  .dot-green { color: #10b981; font-size: 1.1rem; }
  .dot-red   { color: #ef4444; font-size: 1.1rem; }

  #MainMenu { visibility: hidden; }
  footer    { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────

def _init_state():
    defaults = {
        "messages":        [],
        "session_id":      f"session-{int(time.time())}",
        "last_audio_key":  None,
        "last_upload_key": None,
        # human-in-the-loop
        "pending":         False,   # True when waiting for confirm/cancel
        "pending_msg_idx": None,    # index in messages list of the pending bubble
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ── Cached API helpers ─────────────────────────────────────────────────────

@st.cache_data(ttl=10, show_spinner=False)
def _check_health() -> bool:
    try:
        with httpx.Client(timeout=4) as c:
            return c.get(f"{BACKEND_URL}/health").status_code == 200
    except Exception:
        return False


@st.cache_data(ttl=5, show_spinner=False)
def _get_files() -> list[dict]:
    try:
        with httpx.Client(timeout=10) as c:
            r = c.get(f"{BACKEND_URL}/files")
            r.raise_for_status()
            return r.json().get("files", [])
    except Exception:
        return []


@st.cache_data(ttl=30, show_spinner=False)
def _get_file_content(filename: str) -> str:
    try:
        with httpx.Client(timeout=10) as c:
            r = c.get(f"{BACKEND_URL}/files/{filename}")
            r.raise_for_status()
            return r.json().get("content", "")
    except Exception:
        return ""


@st.cache_data(ttl=5, show_spinner=False)
def _get_file_history(limit: int = 15) -> list[dict]:
    """Get brief history of recently created files (no content)."""
    try:
        with httpx.Client(timeout=10) as c:
            r = c.get(f"{BACKEND_URL}/history/files?limit={limit}")
            r.raise_for_status()
            return r.json().get("files", [])
    except Exception:
        return []


@st.cache_data(ttl=5, show_spinner=False)
def _get_chat_history(limit: int = 10) -> list[dict]:
    """Get brief chat interaction history."""
    try:
        with httpx.Client(timeout=10) as c:
            r = c.get(f"{BACKEND_URL}/history/chats?limit={limit}")
            r.raise_for_status()
            return r.json().get("chats", [])
    except Exception:
        return []


def _bust_file_cache():
    _get_files.clear()
    _get_file_content.clear()
    _get_file_history.clear()
    _get_chat_history.clear()


def _delete_file(filename: str) -> bool:
    try:
        with httpx.Client(timeout=10) as c:
            return c.delete(f"{BACKEND_URL}/files/{filename}").status_code == 200
    except Exception:
        return False


def _post_chat(message: str, confirmed: bool = False) -> dict:
    with httpx.Client(timeout=60) as c:
        r = c.post(
            f"{BACKEND_URL}/chat",
            json={
                "message":    message,
                "session_id": st.session_state.session_id,
                "confirmed":  confirmed,
            },
        )
        r.raise_for_status()
        return r.json()


def _post_voice(audio_bytes: bytes, filename: str) -> dict:
    with httpx.Client(timeout=120) as c:
        r = c.post(
            f"{BACKEND_URL}/voice",
            files={"audio": (filename, audio_bytes)},
            data={"session_id": st.session_state.session_id},
        )
        r.raise_for_status()
        return r.json()


def _post_confirm(approved: bool) -> dict:
    with httpx.Client(timeout=60) as c:
        r = c.post(
            f"{BACKEND_URL}/confirm",
            json={"session_id": st.session_state.session_id, "approved": approved},
        )
        r.raise_for_status()
        return r.json()


# ── Render helpers ─────────────────────────────────────────────────────────

def _intent_badges_html(intents: list[str]) -> str:
    """Build coloured badge HTML for every intent in a compound command."""
    parts = []
    for intent in intents:
        meta  = INTENT_META.get(intent, {"emoji": "🔹", "label": intent.title(), "color": "#64748b"})
        parts.append(
            f'<span class="badge" style="background:{meta["color"]}">'
            f'{meta["emoji"]} {meta["label"]}</span>'
        )
    return '<div class="meta-row">' + "".join(parts) + "</div>"


def _render_message(msg: dict, idx: int):
    """Render a single message bubble (user or agent)."""
    if msg["role"] == "user":
        st.markdown(
            f'<div class="msg-user">👤 {msg["content"]}</div>',
            unsafe_allow_html=True,
        )
        return

    # ── Agent bubble ──
    intents      = msg.get("intents", [msg.get("intent", "chat")])
    action_taken = msg.get("action_taken", "")
    transcript   = msg.get("transcript")
    content      = msg.get("content", "")
    files        = msg.get("files", [])
    is_pending   = msg.get("pending_confirmation", False)

    inner = ""

    # Transcript (voice input only)
    if transcript:
        inner += f'<div class="transcript-box">🎤 Heard: "{transcript}"</div>'

    # Intent badges
    inner += _intent_badges_html(intents)

    # Action taken row — distinct element required by spec
    if action_taken:
        inner += f'<div class="action-row">⚡ {action_taken}</div>'

    inner += '<hr class="separator"/>'

    # Main reply content
    inner += content

    # Affected files
    if files:
        files_html = "".join(f'<br/>📄 <code>{f}</code>' for f in files)
        inner += f'<div style="margin-top:8px;font-size:0.85rem;color:#94a3b8;">{files_html}</div>'

    # Pending confirmation banner
    if is_pending:
        inner += (
            '<div class="confirm-box" style="margin-top:12px;">'
            '⚠️ Awaiting your confirmation — use the buttons below.'
            '</div>'
        )

    st.markdown(f'<div class="msg-agent">{inner}</div>', unsafe_allow_html=True)

    # Confirmation buttons rendered outside the HTML (Streamlit native)
    if is_pending and idx == st.session_state.pending_msg_idx:
        col_yes, col_no, _ = st.columns([1, 1, 4])
        with col_yes:
            if st.button("✅ Yes, proceed", key=f"confirm_yes_{idx}", use_container_width=True):
                _handle_confirm(approved=True)
        with col_no:
            if st.button("❌ Cancel", key=f"confirm_no_{idx}", use_container_width=True):
                _handle_confirm(approved=False)


def _handle_confirm(approved: bool):
    """Called when user clicks Yes/No on a pending confirmation."""
    with st.spinner("Processing…"):
        try:
            resp = _post_confirm(approved)
            # Replace the pending bubble with a resolved one
            if st.session_state.pending_msg_idx is not None:
                idx = st.session_state.pending_msg_idx
                st.session_state.messages[idx]["pending_confirmation"] = False

            # Append the resolved agent reply
            st.session_state.messages.append(_resp_to_msg(resp))
            if resp.get("files_affected"):
                _bust_file_cache()
        except Exception as exc:
            st.error(f"Confirmation error: {exc}")

    st.session_state.pending         = False
    st.session_state.pending_msg_idx = None
    st.rerun()


def _resp_to_msg(resp: dict) -> dict:
    """Convert an API response dict into a message record for session state."""
    return {
        "role":                 "agent",
        "content":              resp.get("reply", ""),
        "intents":              resp.get("intents", [resp.get("primary_intent", "chat")]),
        "action_taken":         resp.get("action_taken", ""),
        "files":                resp.get("files_affected", []),
        "transcript":           resp.get("transcript"),
        "pending_confirmation": resp.get("pending_confirmation", False),
    }


def _handle_response(resp: dict):
    """Append agent response to state; handle pending confirmation."""
    msg = _resp_to_msg(resp)
    st.session_state.messages.append(msg)

    if resp.get("pending_confirmation"):
        st.session_state.pending         = True
        st.session_state.pending_msg_idx = len(st.session_state.messages) - 1
    else:
        st.session_state.pending         = False
        st.session_state.pending_msg_idx = None
        if resp.get("files_affected"):
            _bust_file_cache()


# ── Sidebar ────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🎙️ Voice Agent Pro")
    st.markdown("---")

    healthy    = _check_health()
    dot        = '<span class="dot-green">●</span>' if healthy else '<span class="dot-red">●</span>'
    status_txt = "Backend connected" if healthy else "Backend offline"
    st.markdown(f"{dot} {status_txt}", unsafe_allow_html=True)
    st.markdown(f"**Session:** `{st.session_state.session_id}`")
    st.markdown("---")

    # ── Brief file history (no content loading) ──
    st.markdown("### 📁 Recent Files (Last 15)")
    file_history = _get_file_history(limit=15)

    if not file_history:
        st.caption("No files created yet — ask the agent to create one!")
    else:
        for idx, item in enumerate(file_history):
            # Show filename + brief summary (no content) — instant load
            st.markdown(
                f"📄 **{item['filename']}**  \n"
                f"<small>{item['summary']}</small>",
                unsafe_allow_html=True,
            )
            if st.button(f"View & Delete", key=f"view_{idx}_{item['filename']}"):
                st.session_state[f"show_file_{idx}_{item['filename']}"] = True

            # Lazy-load content only if user explicitly clicked "View & Delete"
            if st.session_state.get(f"show_file_{idx}_{item['filename']}"):
                with st.expander("View file content", expanded=True):
                    content = _get_file_content(item["filename"])
                    st.code(
                        content[:1500] + ("…" if len(content) > 1500 else ""),
                        language="text",
                    )
                    if st.button(f"🗑️ Delete", key=f"del_{idx}_{item['filename']}"):
                        if _delete_file(item["filename"]):
                            _bust_file_cache()
                            st.session_state.pop(f"show_file_{idx}_{item['filename']}", None)
                            st.success("Deleted!")
                            st.rerun()
                        else:
                            st.error("Delete failed.")
            st.divider()

    st.markdown("---")

    # ── Brief chat history ──
    st.markdown("### 💬 Recent Interactions (Last 10)")
    chat_history = _get_chat_history(limit=10)

    if not chat_history:
        st.caption("No history yet — start chatting!")
    else:
        for idx, item in enumerate(chat_history):
            st.markdown(
                f"**Q:** {item['user_input'][:60]}…  \n"
                f"<small>📝 {item['summary'][:80]}…</small>",
                unsafe_allow_html=True,
            )
            st.divider()

    st.markdown("---")

    # Intent legend
    st.markdown("### 🏷️ Intent Legend")
    for key, meta in INTENT_META.items():
        st.markdown(
            f'<span style="background:{meta["color"]};color:#fff;padding:2px 8px;'
            f'border-radius:99px;font-size:0.72rem;font-weight:600;">'
            f'{meta["emoji"]} {meta["label"]}</span>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages        = []
        st.session_state.pending         = False
        st.session_state.pending_msg_idx = None
        st.rerun()

# ── Main ───────────────────────────────────────────────────────────────────

st.markdown(f"# {PAGE_TITLE}")
st.markdown(
    "Chat, record, or upload audio. "
    "Supports **chat**, **code generation**, **summarization**, and **file operations**. "
    "Compound commands work too — try *\"Write a Python retry function and save it, then summarize it.\"*"
)
st.markdown("---")

# Chat history
for idx, msg in enumerate(st.session_state.messages):
    _render_message(msg, idx)

st.markdown("---")

# ── Input area (disabled while waiting for confirmation) ──────────────────

input_disabled = st.session_state.pending

if input_disabled:
    st.info("⏳ Please confirm or cancel the pending action above before sending a new message.")

# ── Voice: browser recording ───────────────────────────────────────────────

st.markdown("### 🎙️ Record Voice")
audio_value = st.audio_input(
    "Click the mic to record, click again to stop",
    disabled=input_disabled,
)

if audio_value is not None and not input_disabled:
    audio_bytes = audio_value.read()
    audio_key   = hash(audio_bytes)

    if audio_key != st.session_state.last_audio_key:
        st.session_state.last_audio_key = audio_key

        st.session_state.messages.append({
            "role":    "user",
            "content": "[🎤 Voice message: recorded audio]",
        })

        with st.spinner("🎤 Transcribing & thinking…"):
            try:
                resp = _post_voice(audio_bytes, "recording.wav")
                _handle_response(resp)
            except Exception as exc:
                st.error(f"Voice API error: {exc}")

        st.rerun()

# ── Voice: file upload ─────────────────────────────────────────────────────

st.markdown("### 📤 Upload Audio File")
audio_file = st.file_uploader(
    "Upload an audio file",
    type=["wav", "mp3", "m4a", "webm", "ogg", "flac"],
    label_visibility="collapsed",
    disabled=input_disabled,
)

if audio_file is not None and not input_disabled:
    upload_bytes = audio_file.read()
    upload_key   = hash(upload_bytes)

    if upload_key != st.session_state.get("last_upload_key"):
        st.session_state.last_upload_key = upload_key

        st.session_state.messages.append({
            "role":    "user",
            "content": f"[🎤 Voice message: `{audio_file.name}`]",
        })

        with st.spinner("🎤 Transcribing & thinking…"):
            try:
                resp = _post_voice(upload_bytes, audio_file.name)
                _handle_response(resp)
            except Exception as exc:
                st.error(f"Voice API error: {exc}")

        st.rerun()

# ── Text chat ──────────────────────────────────────────────────────────────

st.markdown("---")
user_input = st.chat_input(
    "Type your message… (try compound: 'Write a Python retry function and save it')",
    disabled=input_disabled,
)

if user_input and not input_disabled:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.spinner("💭 Thinking…"):
        try:
            resp = _post_chat(user_input)
            _handle_response(resp)
        except Exception as exc:
            st.error(f"API error: {exc}")

    st.rerun()