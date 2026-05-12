# 🎙️ Voice Agent Pro

An intelligent multimodal AI agent that accepts **text or voice input**, detects user intent via Groq's LLM, and either engages in natural conversation, generates code, summarizes text, or performs file operations in a secure sandbox — all orchestrated with **LangGraph** and served via **FastAPI + Streamlit**.

**Key Features:**
- 🎤 **Voice Processing** — Real-time audio transcription using Groq Whisper API, browser-native mic recording, and audio file upload
- 🧠 **Multi-Intent Detection** — LLM-powered classification across 4 intents: `chat`, `write_code`, `summarize`, `file_op`
- 🔀 **Compound Commands** — A single utterance can carry multiple intents, all executed in sequence
- 📁 **Sandboxed File Operations** — Secure CRUD operations in a protected `output/` directory with path-traversal prevention
- ✋ **Human-in-the-Loop** — Destructive operations (create/overwrite/delete files, code generation) require explicit user confirmation before executing
- 💬 **Natural Conversations** — Contextual chat with full message history preserved per session
- 📜 **History Tracking** — Lightweight logging of file creations and chat interactions (metadata only, no full content)
- 🎯 **Stateful Graph** — LangGraph `StateGraph` orchestration with conditional routing and fan-out for compound commands
- 🛡️ **Graceful Degradation** — Unintelligible audio or unmapped intents return a polite fallback, never crash the API
- 🌐 **Glassmorphic UI** — Dark-themed Streamlit interface with custom CSS, intent badges, confirmation dialogs, and real-time file explorer

---

## 📐 Architecture Overview

```
User (Streamlit UI)
    │
    │  text / audio file upload / mic recording
    ▼
FastAPI Backend  (/chat  or  /voice)
    │
    │  raw text / transcribed text
    ▼
utils.py  ──►  STT (Groq Whisper API — whisper-large-v3)
    │
    ▼
agent.py  ──►  LangGraph StateGraph
    │               │
    │         classify_intents node
    │               │
    │         check_confirmation node  ← (human-in-the-loop gate)
    │               │
    │     ┌─────────┼─────────┬──────────────┐
    │  "chat"    "write_code"  "summarize"  "file_op"
    │     │         │             │             │
    │  handle    handle        handle        handle
    │  _chat     _write_code   _summarize    _file_op
    │     │         │             │             │
    │     └─────────┴─────────────┴──────┬──────┘
    ▼                                    ▼
  Chat reply / Code saved / Summary / File written to output/
    │
    ▼
  FastAPI response (AgentResponse)
    │
    ▼
  Streamlit UI (chat bubbles, intent badges, file explorer)
```

---

## 📁 Project Structure

```
voice-agent-pro/
├── backend/
│   ├── app/
│   │   ├── __init__.py            # Package marker
│   │   ├── agent.py               # LangGraph StateGraph: intent classification, routing,
│   │   │                          #   and handler nodes (chat, write_code, summarize, file_op)
│   │   ├── tools.py               # File operation tools: create, overwrite, read, append,
│   │   │                          #   delete, list — all sandboxed to OUTPUT_DIR
│   │   ├── schemas.py             # Pydantic request/response models (ChatRequest, ConfirmRequest,
│   │   │                          #   AgentResponse, FileInfo, ListFilesResponse, FileContentResponse)
│   │   ├── utils.py               # STT helpers: Groq Whisper transcription, temp file handling,
│   │   │                          #   MIME type detection, cleanup
│   │   └── history_manager.py     # Lightweight history logger: file metadata + chat summaries
│   │                              #   stored in JSON (auto-truncates: 50 files, 100 chats)
│   ├── main.py                    # FastAPI app: routes (/chat, /voice, /confirm, /files, /health,
│   │                              #   /history), CORS, thread pool executor
│   ├── output/                    # Protected sandbox directory — agent writes files here only
│   │   └── .gitkeep
│   └── history/
│       └── history.json           # Persistent history storage (auto-created)
│
├── frontend/
│   ├── ui.py                      # Streamlit chat + voice interface: glassmorphic dark theme,
│   │                              #   chat bubbles, intent badges, confirmation dialogs,
│   │                              #   file explorer sidebar, history panels
│   └── audio_recorder.py          # Microphone recording utilities: AudioRecorder class,
│                                  #   numpy/scipy WAV conversion (used for system-level recording)
│
├── .env                           # Environment variables: API keys, model config, output dir
├── .gitignore                     # Git ignore rules (venv, output/, .env, __pycache__, etc.)
├── requirements.txt               # Python dependencies
├── start.py                       # One-command launcher: starts both backend + frontend
├── start_app.bat                  # Windows batch launcher (alternative)
├── HISTORY_SYSTEM.md              # Documentation for the history tracking system
└── README.md                      # This file
```

---

## 🔧 File Details

### Backend — `backend/`

#### `backend/main.py` — FastAPI Entry Point

The HTTP API that wires together STT, the LangGraph agent, file management, and history.

| Method   | Path                 | Description |
|----------|----------------------|-------------|
| `POST`   | `/chat`              | Text input → agent → `AgentResponse`. Supports `confirmed` flag for human-in-the-loop. |
| `POST`   | `/voice`             | Audio upload → Groq Whisper STT → agent → `AgentResponse` with `transcript`. |
| `POST`   | `/confirm`           | Human-in-the-loop: approve (`approved=true`) or cancel a pending action. |
| `GET`    | `/files`             | List all files in `output/` with size and modification time. |
| `GET`    | `/files/{filename}`  | Read raw content of a specific output file. |
| `DELETE` | `/files/{filename}`  | Delete a specific output file. |
| `GET`    | `/history/files`     | Brief metadata history of recently created files. |
| `GET`    | `/history/chats`     | Brief chat interaction history (summaries only). |
| `GET`    | `/health`            | Liveness check — returns `{"status": "ok"}`. |

- Uses a `ThreadPoolExecutor` (4 workers) to run blocking agent/STT work off the async event loop
- CORS enabled for `localhost:8501` and `127.0.0.1:8501`
- Caches a pending-action store (`_pending`) for the human-in-the-loop confirmation flow

---

#### `backend/app/agent.py` — LangGraph Agent

Defines the stateful conversation graph with 4 intent handlers.

**Supported Intents:**
| Intent       | Description |
|--------------|-------------|
| `chat`       | General Q&A, greetings, explanations |
| `write_code` | LLM generates code and saves to `output/` |
| `summarize`  | LLM summarizes provided text, optionally saves to file |
| `file_op`    | Create / overwrite / read / append / delete / list files |

**Graph Nodes:**

| Node                  | Description |
|-----------------------|-------------|
| `classify_intents`    | Calls Groq LLM with a JSON-only system prompt to classify user input into one or more `SubIntent` objects. Falls back to `chat` on any parse failure. |
| `check_confirmation`  | Human-in-the-loop gate. Sets `pending_confirmation=True` for `write_code` and destructive `file_op` (create/overwrite/append/delete) unless `confirmed=True`. |
| `handle_chat`         | General Q&A using full conversation history. |
| `handle_write_code`   | Generates code with the LLM, then saves it via `create_file`. Supports multiple code-gen sub-intents. |
| `handle_summarize`    | Summarizes text with the LLM. Optionally saves summary to a file. |
| `handle_file_op`      | Dispatches to the appropriate file tool function (create, overwrite, read, append, delete, list). |

**Graph Shape:**
```
START → classify_intents → check_confirmation → route()
                                                  ├ → handle_chat       → END
                                                  ├ → handle_write_code → END
                                                  ├ → handle_summarize  → END
                                                  └ → handle_file_op   → END
```

**LLM Configuration (4 specialized instances):**
| LLM Instance       | Temperature | Purpose |
|--------------------|-------------|---------|
| `_llm_classifier`  | 0.0         | Intent classification (strict JSON output) |
| `_llm_code`        | 0.2         | Code generation |
| `_llm_summarize`   | 0.3         | Text summarization |
| `_llm_chat`        | 0.7         | General conversation |

All use `ChatGroq` with the model specified by `GROQ_MODEL` env var.

---

#### `backend/app/tools.py` — Sandboxed File Operations

Exposes file CRUD as both raw functions and LangChain `@tool`-decorated wrappers.

> ⚠️ All paths are resolved via `_resolve_safe_path()` — any path traversal attempt raises `PermissionError`.

| Function             | Description |
|----------------------|-------------|
| `create_file`        | Creates a new file. Fails if file already exists. |
| `overwrite_file`     | Creates or completely replaces a file. |
| `read_file`          | Returns full text content of a file. |
| `append_to_file`     | Appends text to an existing file (with newline separator). |
| `delete_file`        | Permanently deletes a file. |
| `list_output_files`  | Returns `[{name, size_bytes, modified_at}]` for all files. |
| `_resolve_safe_path` | **Private.** Validates filename stays inside `OUTPUT_DIR`. |

`OUTPUT_DIR` is resolved once at import time — relative paths are anchored to the project root.

---

#### `backend/app/schemas.py` — Pydantic Models

| Model                | Fields | Used For |
|----------------------|--------|----------|
| `ChatRequest`        | `message`, `session_id`, `confirmed` | `POST /chat` body |
| `ConfirmRequest`     | `session_id`, `approved` | `POST /confirm` body |
| `AgentResponse`      | `reply`, `primary_intent`, `intents`, `action_taken`, `files_affected`, `pending_confirmation`, `transcript` | All agent responses |
| `FileInfo`           | `filename`, `size_bytes`, `modified_at` | File listing item |
| `ListFilesResponse`  | `files`, `total` | `GET /files` response |
| `FileContentResponse`| `filename`, `content`, `size_bytes` | `GET /files/{filename}` response |

---

#### `backend/app/utils.py` — STT & Audio Processing

| Function             | Description |
|----------------------|-------------|
| `transcribe_audio`   | Sends audio to Groq Whisper (`whisper-large-v3`), returns transcript string. |
| `save_temp_audio`    | Writes raw bytes to a temp file for Whisper. |
| `cleanup_temp`       | Deletes temp audio file after transcription. |
| `detect_audio_format`| Infers MIME type from extension (`.wav`, `.mp3`, `.m4a`, `.webm`, `.ogg`, `.flac`). |

---

#### `backend/app/history_manager.py` — History Tracking

Lightweight logger that stores only metadata (no full file content or verbose chat logs).

| Function              | Description |
|-----------------------|-------------|
| `add_file_to_history` | Logs filename + summary + type + timestamp. Auto-truncates to last 50. |
| `add_chat_to_history` | Logs session_id + user_input (100 chars) + summary (150 chars). Auto-truncates to last 100. |
| `get_file_history`    | Returns last N file entries. |
| `get_chat_history`    | Returns last N chat entries (optional session filter). |
| `clear_history`       | Resets all history. |

Storage: `backend/history/history.json`

---

### Frontend — `frontend/`

#### `frontend/ui.py` — Streamlit Interface

| Section              | Description |
|----------------------|-------------|
| **Sidebar**          | Backend health indicator (green/red dot), session ID, recent files history (last 15, lazy-load content on click), recent chat history (last 10), intent legend, clear chat button. |
| **Chat Panel**       | Scrollable message bubbles with intent badges, action rows, transcript boxes (voice), and file-affected indicators. |
| **Voice: Mic Input** | Browser-native `st.audio_input` — click to record, click to stop. |
| **Voice: File Upload**| `st.file_uploader` accepting `.wav`, `.mp3`, `.m4a`, `.webm`, `.ogg`, `.flac`. |
| **Text Input**       | `st.chat_input` at bottom. Disabled while awaiting human-in-the-loop confirmation. |
| **Confirmation UI**  | Yes/No buttons rendered for pending actions, inline in the chat. |

#### `frontend/audio_recorder.py` — Microphone Recording Utilities

Provides an `AudioRecorder` class for system-level microphone recording using `sounddevice` and `scipy`.

| Component               | Description |
|--------------------------|-------------|
| `AudioRecorder` class    | Start/stop recording, convert float32 audio to int16 WAV bytes. |
| `record_audio()`         | Blocking fixed-duration recording function. |
| `audio_array_to_wav_bytes()` | Convenience function for numpy → WAV conversion. |
| `get_audio_duration()`   | Calculate duration from array length and sample rate. |

---

### Root Files

| File               | Description |
|--------------------|-------------|
| `start.py`         | **One-command launcher.** Starts both backend (uvicorn) and frontend (streamlit) as subprocesses. Checks dependencies at startup. Handles Ctrl+C graceful shutdown. Fixes Windows console encoding for emoji. |
| `start_app.bat`    | **Windows batch alternative.** Opens backend and frontend in separate CMD windows. |
| `.env`             | API keys and configuration (`.gitignore`'d — must be created manually). |
| `requirements.txt` | Python dependencies for pip install. |
| `.gitignore`       | Excludes venv, `.env`, `output/`, `__pycache__`, audio files, history, etc. |
| `HISTORY_SYSTEM.md`| Documentation for the history tracking subsystem. |

---

## 🔑 Environment Variables (`.env`)

| Variable                  | Required | Default              | Description |
|---------------------------|----------|----------------------|-------------|
| `GROQ_API_KEY` or `groq_api_key` | ✅ Yes  | —                    | Groq Cloud API key (LLM + Whisper STT) |
| `GROQ_MODEL`              | ❌ No    | `llama3-70b-8192`    | LLM model name (any Groq-supported model) |
| `OUTPUT_DIR`              | ❌ No    | `./backend/output`   | Protected directory for file operations |
| `MEM0_API_KEY`            | ❌ No    | —                    | Mem0 API key (for persistent memory, future phase) |
| `HUGGINGFACEHUB_API_TOKEN`| ❌ No    | —                    | HuggingFace token (for future integrations) |

**Example `.env`:**
```env
# API Keys — do NOT commit this file
groq_api_key=gsk_your_groq_api_key_here
GROQ_MODEL=llama3-70b-8192
OUTPUT_DIR=./backend/output
MEM0_API_KEY=your_mem0_api_key_here
```

---

## 📦 Dependencies (`requirements.txt`)

| Package            | Purpose |
|--------------------|---------|
| `fastapi`          | Backend web framework |
| `uvicorn[standard]`| ASGI server for FastAPI |
| `streamlit`        | Frontend UI framework |
| `langchain`        | LangChain core framework |
| `langgraph`        | Agent graph orchestration (StateGraph) |
| `langchain-groq`   | LangChain adapter for Groq LLMs |
| `groq`             | Official Groq Python SDK (Whisper STT) |
| `pydantic`         | Request/response validation |
| `python-dotenv`    | `.env` file loading |
| `python-multipart` | Multipart file uploads in FastAPI |
| `openai-whisper`   | OpenAI Whisper (local fallback) |
| `mem0ai`           | Persistent memory layer (future phase) |
| `httpx`            | HTTP client (Streamlit → FastAPI communication) |

---

## 🚀 How to Replicate the Project

### Prerequisites

- **Python 3.10+** installed on your system
- **Git** installed
- A **[Groq API Key](https://console.groq.com/)** (free tier available — used for both LLM and Whisper STT)
- (Optional) **[Mem0 API Key](https://mem0.ai/)** for persistent memory features

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd voice-agent-pro
```

### Step 2: Create a Virtual Environment

**Windows (Command Prompt):**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `sounddevice` and `scipy` are required by `frontend/audio_recorder.py` for system-level microphone recording. If you only need browser-based recording (via `st.audio_input`), these are optional.

### Step 4: Configure Environment Variables

Create a `.env` file in the project root:

```bash
# Windows (PowerShell)
@"
# API Keys — do NOT commit this file
groq_api_key=gsk_YOUR_GROQ_API_KEY_HERE
GROQ_MODEL=llama3-70b-8192
OUTPUT_DIR=./backend/output
"@ | Set-Content .env
```

```bash
# macOS / Linux
cat > .env << 'EOF'
# API Keys — do NOT commit this file
groq_api_key=gsk_YOUR_GROQ_API_KEY_HERE
GROQ_MODEL=llama3-70b-8192
OUTPUT_DIR=./backend/output
EOF
```

**Or manually** create a file named `.env` in the project root with:
```env
groq_api_key=gsk_YOUR_GROQ_API_KEY_HERE
GROQ_MODEL=llama3-70b-8192
OUTPUT_DIR=./backend/output
```

> 🔑 Get your Groq API key at [console.groq.com](https://console.groq.com/) → API Keys → Create API Key.

### Step 5: Start the Application

**Option A: One-command launcher (recommended)**
```bash
python start.py
```
This starts both backend and frontend, checks dependencies, and handles graceful shutdown with `Ctrl+C`.

**Option B: Windows batch file**
```bash
start_app.bat
```

**Option C: Manual start (two terminals)**

**Terminal 1 — Backend:**
```bash
uvicorn backend.main:app --reload --reload-dir backend/app --port 8000
```

**Terminal 2 — Frontend:**
```bash
streamlit run frontend/ui.py
```

### Step 6: Access the Application

| Service     | URL |
|-------------|-----|
| **Frontend**| [http://localhost:8501](http://localhost:8501) |
| **Backend API** | [http://localhost:8000](http://localhost:8000) |
| **API Docs (Swagger)** | [http://localhost:8000/docs](http://localhost:8000/docs) |
| **Health Check** | [http://localhost:8000/health](http://localhost:8000/health) |

### Step 7: Verify Everything Works

1. Open [http://localhost:8501](http://localhost:8501)
2. Check the sidebar — the backend status dot should be **green** (●)
3. Type a message like *"Hello, what can you do?"* → should get a chat response
4. Try *"Create a Python file called hello.py that prints hello world"* → should trigger a confirmation dialog → click **Yes, proceed** → file appears in file explorer
5. Try uploading an audio file or recording via the mic widget → should transcribe and respond

---

## 🌊 Request Flow — End to End

### Text Chat
```
1. User types message in Streamlit
2. POST /chat  { message, session_id, confirmed: false }
3. FastAPI → agent.py (LangGraph graph.invoke)
4.   classify_intents: Groq LLM classifies into SubIntents
5.   check_confirmation: determines if approval is needed
6.     If pending → return AgentResponse with pending_confirmation=true
7.     If confirmed or no confirmation needed → route to handler
8.   handle_chat: Groq generates reply with conversation history
9. FastAPI returns AgentResponse { reply, intent, files_affected, ... }
10. Streamlit renders reply in chat bubble with intent badge
```

### Voice → Code Generation (with Human-in-the-Loop)
```
1. User records audio or uploads file in Streamlit
2. POST /voice  { file, session_id }
3. FastAPI → utils.transcribe_audio()  (Groq Whisper whisper-large-v3)
4. Transcript text → agent.py (LangGraph)
5.   classify_intents: detects "write_code" intent
6.   check_confirmation: requires approval → returns pending
7. UI shows confirmation banner: "⚠️ Generate python code for: ... → save as script.py"
8. User clicks "✅ Yes, proceed"
9. POST /confirm  { session_id, approved: true }
10. FastAPI → re-runs agent with confirmed=true
11.   handle_write_code: generates code with LLM, saves via create_file
12. AgentResponse returned with code preview and files_affected
13. Streamlit shows code + file explorer updates
```

---

## 📖 Usage Examples

### Example 1: General Chat
**Input:** *"What is the capital of France?"*
- Intent: `chat` → LLM responds with answer
- No files affected

### Example 2: Code Generation
**Input:** *"Write a Python function that checks if a number is prime"*
- Intent: `write_code` → Confirmation prompt → LLM generates code → saved to `prime_checker.py`

### Example 3: File Operations
**Input:** *"Create a file called notes.txt with my meeting notes: discussed project timeline"*
- Intent: `file_op` → Confirmation prompt → `create_file("notes.txt", "...")` → file appears in explorer

### Example 4: Compound Command
**Input:** *"Write a Python retry function and save it, then summarize what it does"*
- Intents: `write_code` + `summarize` → Both execute in sequence → code saved + summary displayed

### Example 5: Text Summarization
**Input:** *"Summarize this: Machine learning is a subset of artificial intelligence that..."*
- Intent: `summarize` → LLM generates concise summary (3-5 sentences)

---

## 🔐 Security Considerations

1. **Path Traversal Protection** — `_resolve_safe_path()` prevents `../../`, `..%2F`, absolute paths — all file operations confined to `OUTPUT_DIR`
2. **API Key Management** — `.env` is `.gitignore`'d; never committed to version control
3. **File Sandboxing** — All writes restricted to `OUTPUT_DIR` exclusively
4. **CORS** — Configured for localhost only (`8501`)
5. **Human-in-the-Loop** — Destructive ops require explicit user approval before execution
6. **Input Validation** — Pydantic models validate all API request/response data

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| `GROQ_API_KEY is not set in environment / .env` | Add your Groq API key to `.env` (both `groq_api_key` and `GROQ_API_KEY` are checked) |
| Audio upload fails | Check file format (`.wav`, `.mp3`, `.m4a`, `.webm`, `.ogg`, `.flac`), max ~25MB |
| "Permission Denied" on file operations | Use relative filenames only (`report.txt`, not `/etc/passwd`) |
| Frontend can't connect to backend | Ensure backend is running on port 8000; check `http://localhost:8000/health` |
| Backend crashes with `ModuleNotFoundError` | Activate the virtual environment and run `pip install -r requirements.txt` |
| Emoji display issues on Windows | `start.py` auto-fixes console encoding; use it instead of manual commands |
| `uvicorn` reloading on output file changes | Use `start.py` or pass `--reload-dir backend/app` to limit reload watching |

---

## 🗺️ Roadmap

| Phase       | Status          | Goal |
|-------------|-----------------|------|
| **Phase 1** | ✅ Complete      | STT pipeline + file CRUD tools |
| **Phase 2** | ✅ Complete      | LangGraph multi-intent detection + routing |
| **Phase 3** | ✅ Complete      | FastAPI routes + human-in-the-loop confirmation |
| **Phase 4** | ✅ Complete      | Streamlit UI + glassmorphic design |
| **Phase 5** | ✅ Complete      | History tracking system (lightweight metadata) |
| **Phase 6** | 🔄 In Progress  | Mem0 persistent memory integration |
| **Phase 7** | 📋 Planned      | Advanced features (branching conversations, file templates) |

---

## 📞 Support & Resources

- **Groq API** — [console.groq.com](https://console.groq.com) (API keys, usage, quotas)
- **LangGraph** — [langchain-ai.github.io/langgraph](https://langchain-ai.github.io/langgraph/)
- **FastAPI** — [fastapi.tiangolo.com](https://fastapi.tiangolo.com)
- **Streamlit** — [docs.streamlit.io](https://docs.streamlit.io)

---

## 📄 License

MIT License — Feel free to fork, modify, and distribute.

---

## 🙏 Acknowledgments

- **[Groq](https://groq.com/)** — Ultra-fast LLM inference and Whisper STT
- **[LangChain / LangGraph](https://www.langchain.com/)** — Agent orchestration framework
- **[FastAPI](https://fastapi.tiangolo.com/)** — Modern Python web framework
- **[Streamlit](https://streamlit.io/)** — Rapid UI development for data/ML apps

---

**Happy coding! 🚀**
