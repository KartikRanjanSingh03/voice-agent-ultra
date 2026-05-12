# History System

A lightweight history tracking system that logs brief summaries of files created and chat interactions without storing full content.

## Overview

- **No full file content storage** — Only metadata (filename, summary)
- **No verbose chat logs** — Only brief summaries of each turn
- **Efficient storage** — JSON file with auto-truncation (last 50 files, 100 chats)
- **Fast retrieval** — Simple GET endpoints for UI to load history

## Backend Structure

```
backend/
├── app/
│   ├── history_manager.py      # History logging functions
│   ├── agent.py                # Auto-logs on each agent run
│   └── ...
└── history/
    └── history.json            # Persistent history storage
```

## History Data Format

### history.json structure:
```json
{
  "files": [
    {
      "filename": "retry_logic.py",
      "summary": "Exponential backoff retry mechanism",
      "type": "code",
      "created_at": "2026-04-11T10:30:45.123456"
    }
  ],
  "chats": [
    {
      "session_id": "default",
      "user_input": "Write a retry function",
      "summary": "Here's a Python function implementing exponential backoff",
      "timestamp": "2026-04-11T10:30:45.123456"
    }
  ]
}
```

## API Endpoints

### Get File History
```
GET /history/files?limit=10
```
Returns brief metadata for last 10 created files (default limit).

**Response:**
```json
{
  "files": [
    {
      "filename": "sum_array.py",
      "summary": "Calculates sum of array elements",
      "type": "code",
      "created_at": "2026-04-11T10:25:00.000000"
    }
  ]
}
```

### Get Chat History
```
GET /history/chats?session_id=default&limit=10
```
Returns brief summaries of last 10 chat interactions (optional session filter).

**Response:**
```json
{
  "chats": [
    {
      "session_id": "default",
      "user_input": "sum an array",
      "summary": "Here's a Python function that sums array elements",
      "timestamp": "2026-04-11T10:25:00.000000"
    }
  ]
}
```

## Frontend Usage Example

Load brief history instead of full files:

```python
# Old approach (loads full content)
response = requests.get("http://localhost:8000/files")
# Returns full file content — memory intensive

# New approach (brief summaries)
history = requests.get("http://localhost:8000/history/files?limit=10")
# Returns lightweight metadata only
for item in history["files"]:
    print(f"{item['filename']}: {item['summary']}")
```

## Auto-Cleanup

- **Files**: Last 50 are kept; older ones removed from history.json
- **Chats**: Last 100 are kept; older ones removed from history.json
- Files are never deleted from disk — only from history tracker

## Functions (history_manager.py)

- `add_file_to_history(filename, summary, file_type)` — Log a created file
- `add_chat_to_history(session_id, user_input, summary)` — Log a chat turn
- `get_file_history(limit)` — Retrieve file history
- `get_chat_history(session_id, limit)` — Retrieve chat history
- `clear_history()` — Clear all history (for testing)
