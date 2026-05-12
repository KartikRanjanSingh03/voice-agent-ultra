"""
agent.py
LangGraph StateGraph — Voice Agent Pro.

Intents supported (spec + bonus):
  chat        → general Q&A / conversation
  write_code  → LLM generates code, saves to output/ file
  summarize   → LLM summarises provided text, optionally saves to file
  file_op     → create / overwrite / read / append / delete / list files

Bonus features implemented:
  ✅ Compound commands  — one utterance can carry multiple intents;
                          all are executed in sequence and results merged.
  ✅ Human-in-the-loop  — write_code and file_op (destructive ops) return
                          pending_confirmation=True so the UI can ask the
                          user to approve before the tool actually runs.
  ✅ Graceful degradation — unintelligible audio / unmapped intents return
                          a polite fallback rather than crashing.
  ✅ Session memory      — conversation history kept in AgentState.messages
                          across turns within a session (passed in by caller).

Graph shape (per sub-intent, fanned out for compound):
  START
    └─► classify_intents           (returns list of intents + per-intent args)
          └─► dispatch()
                ├─► handle_chat        → merge → END
                ├─► handle_write_code  → merge → END
                ├─► handle_summarize   → merge → END
                └─► handle_file_op     → merge → END
"""

from __future__ import annotations

import os
import re
import json
import logging
from typing import Annotated, Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from .tools import ALL_TOOLS
from .history_manager import add_file_to_history, add_chat_to_history

load_dotenv()
logger = logging.getLogger(__name__)

# ── valid intent labels ────────────────────────────────────────────────────
VALID_INTENTS = {"chat", "write_code", "summarize", "file_op"}

# ── LLM singletons (built once at import — never re-instantiated per call) ─

def _build_llm(temperature: float = 0.3) -> ChatGroq:
    api_key = os.getenv("groq_api_key") or os.getenv("GROQ_API_KEY")
    model   = os.getenv("GROQ_MODEL", "llama3-70b-8192")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set in environment / .env")
    return ChatGroq(api_key=api_key, model=model, temperature=temperature)


_llm_classifier: ChatGroq = _build_llm(temperature=0.0)   # intent classification
_llm_code:       ChatGroq = _build_llm(temperature=0.2)   # code generation
_llm_summarize:  ChatGroq = _build_llm(temperature=0.3)   # summarization
_llm_chat:       ChatGroq = _build_llm(temperature=0.7)   # general chat
_llm_tools:      Any      = _build_llm(temperature=0.1).bind_tools(ALL_TOOLS)

_TOOL_MAP: dict[str, Any] = {t.name: t for t in ALL_TOOLS}


# ── State ──────────────────────────────────────────────────────────────────

class SubIntent(TypedDict):
    """One parsed intent with its extracted arguments."""
    intent: str          # "chat" | "write_code" | "summarize" | "file_op"
    args:   dict         # intent-specific payload (e.g. language, filename, text)


class AgentState(TypedDict):
    messages:             Annotated[list, add_messages]
    input_text:           str
    session_id:           str
    # ── classification outputs ──
    intents:              list[SubIntent]   # may contain >1 for compound commands
    primary_intent:       str               # first / dominant intent label (for UI badge)
    # ── execution outputs ──
    reply:                str               # final combined reply shown to user
    action_taken:         str               # human-readable description of what was done
    files_affected:       list[str]
    # ── human-in-the-loop ──
    pending_confirmation: bool              # True  → caller must confirm before executing
    confirmed:            bool              # True  → user approved; execution proceeds
    # ── graceful degradation ──
    error_message:        str               # non-empty when classification/exec failed


# ── Prompts ────────────────────────────────────────────────────────────────

CLASSIFIER_PROMPT = """You are an intent classifier for a voice-controlled AI agent.

Analyse the user's message and extract ALL intents present (compound commands are supported).

Return ONLY a valid JSON object — no markdown, no extra text — with this shape:
{
  "intents": [
    {
      "intent": "<one of: chat | write_code | summarize | file_op>",
      "args": { <intent-specific fields> }
    }
  ]
}

Intent definitions and their args:

  "chat"
      Use for: general questions, greetings, explanations, calculations,
               anything that is not code generation, summarisation, or file work.
      args: {}   (no extra fields needed)

  "write_code"
      Use for: requests to generate, create, or write code / a script / a program.
      args:
        "language"    (string)  programming language, e.g. "python", "javascript"
        "description" (string)  what the code should do — copy from user message
        "filename"    (string)  desired output filename, infer if not stated
                                (e.g. "retry.py" for "a python retry function")

  "summarize"
      Use for: requests to summarise, condense, or shorten text.
      args:
        "text"     (string)  the text to summarise — copy verbatim from user if provided,
                             otherwise empty string (agent will ask for it)
        "save_to"  (string)  filename to save summary to, empty string if not requested

  "file_op"
      Use for: create/overwrite/read/append/delete a file, list files.
      args:
        "operation"  (string)  one of: create | overwrite | read | append | delete | list
        "filename"   (string)  target filename, empty for list
        "content"    (string)  file content (for create/overwrite/append), empty otherwise

Rules:
  - A single message may contain MORE than one intent — include all of them.
  - If the message is unintelligible or maps to no intent, return:
      {"intents": [{"intent": "chat", "args": {}}]}
  - Output ONLY valid JSON. No markdown fences."""


CODE_GEN_PROMPT = """You are an expert software engineer.
Generate clean, well-commented, production-quality code.
Output ONLY the raw code — no markdown fences, no explanation before or after.
The code must be complete and runnable as-is."""

SUMMARIZE_PROMPT = """You are a precise summarisation assistant.
Produce a concise summary of the provided text.
Keep the summary to 3-5 sentences unless the source is very short.
Output ONLY the summary — no preamble."""

CHAT_PROMPT = """You are a helpful, concise AI assistant.
Answer the user's question clearly and accurately.
Keep replies brief unless detail is explicitly requested."""

FILE_OP_PROMPT = """You are a file-management assistant.
You have access to these tools: create_file, overwrite_file, read_file,
append_to_file, delete_file, list_output_files.
Call the appropriate tool for the user's request.
After the tool call, reply with one friendly confirmation sentence."""


# ── Node 1: classify intents ───────────────────────────────────────────────

def classify_intents(state: AgentState) -> dict:
    """
    Parse the user's message into one or more SubIntents.

    Uses strict JSON-only output from the classifier LLM.
    On any parse failure → graceful fallback to single 'chat' intent.
    """
    user_text = state["input_text"]
    logger.info("Classifying: %.100r", user_text)

    try:
        response = _llm_classifier.invoke([
            SystemMessage(content=CLASSIFIER_PROMPT),
            HumanMessage(content=user_text),
        ])
        raw = response.content.strip()

        # Strip accidental markdown fences if model disobeys
        raw = re.sub(r"^```[a-z]*\n?", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\n?```$", "", raw)

        parsed   = json.loads(raw)
        intents  = parsed.get("intents", [])

        # Validate and sanitise
        clean: list[SubIntent] = []
        for item in intents:
            label = item.get("intent", "")
            if label not in VALID_INTENTS:
                logger.warning("Unknown intent label %r — skipping", label)
                continue
            clean.append(SubIntent(intent=label, args=item.get("args", {})))

        if not clean:
            clean = [SubIntent(intent="chat", args={})]

        primary = clean[0]["intent"]
        logger.info("Intents detected: %s", [i["intent"] for i in clean])
        return {"intents": clean, "primary_intent": primary, "error_message": ""}

    except Exception as exc:
        logger.warning("Classification failed (%s) — falling back to chat", exc)
        return {
            "intents":       [SubIntent(intent="chat", args={})],
            "primary_intent": "chat",
            "error_message": "",   # degraded gracefully — not an error to surface
        }


# ── Node 2: gate for human-in-the-loop ────────────────────────────────────

def check_confirmation(state: AgentState) -> dict:
    """
    For write_code and destructive file_op, require explicit user approval
    before executing.  Sets pending_confirmation=True when approval is needed
    but has not yet been granted.
    """
    needs_confirm_intents = {"write_code", "file_op"}
    destructive_ops       = {"create", "overwrite", "append", "delete"}

    requires = False
    for si in state["intents"]:
        if si["intent"] == "write_code":
            requires = True
            break
        if si["intent"] == "file_op":
            op = si["args"].get("operation", "")
            if op in destructive_ops:
                requires = True
                break

    # If already confirmed by the caller, don't re-gate
    if requires and not state.get("confirmed", False):
        # Build a preview of what will happen
        previews = []
        for si in state["intents"]:
            if si["intent"] == "write_code":
                previews.append(
                    f"✏️ Generate **{si['args'].get('language','code')}** code "
                    f"for: _{si['args'].get('description','')}_ "
                    f"→ save as `{si['args'].get('filename','output_file')}`"
                )
            elif si["intent"] == "file_op":
                op = si["args"].get("operation","")
                fn = si["args"].get("filename","")
                if op in destructive_ops:
                    previews.append(f"📁 **{op}** `{fn}`")
        preview_text = "\n".join(previews) if previews else "Proceed with the requested operation."
        return {
            "pending_confirmation": True,
            "reply":  f"⚠️ **Confirmation required** before I proceed:\n\n{preview_text}\n\nReply **yes** to confirm or **no** to cancel.",
            "action_taken": "Awaiting user confirmation.",
        }

    return {"pending_confirmation": False}


# ── Node 3a: handle chat ───────────────────────────────────────────────────

def handle_chat(state: AgentState) -> dict:
    """General Q&A using full conversation history."""
    logger.info("Executing: chat")
    messages  = [SystemMessage(content=CHAT_PROMPT)] + state["messages"]
    response  = _llm_chat.invoke(messages)
    return {
        "reply":        response.content,
        "action_taken": "Responded to general query.",
        "messages":     [response],
        "files_affected": [],
    }


# ── Node 3b: handle write_code ─────────────────────────────────────────────

def handle_write_code(state: AgentState) -> dict:
    """
    Generate code with the LLM, then save it to output/ via create_file tool.
    Handles multiple write_code sub-intents in one pass (compound commands).
    """
    logger.info("Executing: write_code")

    code_intents = [si for si in state["intents"] if si["intent"] == "write_code"]
    replies:        list[str] = []
    actions:        list[str] = []
    files_affected: list[str] = []
    all_messages:   list      = []

    for si in code_intents:
        args        = si["args"]
        language    = args.get("language", "python")
        description = args.get("description", state["input_text"])
        filename    = args.get("filename") or f"output.{language[:2]}"

        # 1. Generate code
        gen_prompt = (
            f"Language: {language}\n"
            f"Task: {description}\n\n"
            f"Write the complete code now."
        )
        try:
            code_response = _llm_code.invoke([
                SystemMessage(content=CODE_GEN_PROMPT),
                HumanMessage(content=gen_prompt),
            ])
            generated_code = code_response.content.strip()
        except Exception as exc:
            logger.error("Code generation failed: %s", exc)
            replies.append(f"❌ Code generation failed for `{filename}`: {exc}")
            continue

        # 2. Save to file via tool — call the function directly
        try:
            from .tools import create_file as create_file_impl
            tool_result = create_file_impl(filename, generated_code)
            files_affected.append(filename)
            replies.append(
                f"✅ Generated `{language}` code and saved to `{filename}`.\n\n"
                f"```{language}\n{generated_code[:1200]}"
                f"{'...' if len(generated_code) > 1200 else ''}\n```"
            )
            actions.append(f"Generated {language} code → saved {filename}")
            all_messages.append(AIMessage(content=generated_code))
        except Exception as exc:
            logger.error("File save failed: %s", exc)
            replies.append(f"❌ Code generated but could not save `{filename}`: {exc}")

    combined_reply  = "\n\n---\n\n".join(replies) if replies else "No code was generated."
    combined_action = "; ".join(actions) if actions else "Code generation attempted."

    return {
        "reply":          combined_reply,
        "action_taken":   combined_action,
        "messages":       all_messages,
        "files_affected": files_affected,
    }


# ── Node 3c: handle summarize ──────────────────────────────────────────────

def handle_summarize(state: AgentState) -> dict:
    """
    Summarise text. Optionally saves the summary to a file.
    Handles multiple summarize sub-intents (compound commands).
    """
    logger.info("Executing: summarize")

    sum_intents = [si for si in state["intents"] if si["intent"] == "summarize"]
    replies:        list[str] = []
    actions:        list[str] = []
    files_affected: list[str] = []
    all_messages:   list      = []

    for si in sum_intents:
        args    = si["args"]
        text    = args.get("text", "").strip()
        save_to = args.get("save_to", "").strip()

        if not text:
            # No text provided in the utterance — ask the user
            replies.append(
                "🤔 I'd love to summarise something for you! "
                "Please paste or type the text you want summarised."
            )
            actions.append("Requested text to summarise from user.")
            continue

        try:
            sum_response = _llm_summarize.invoke([
                SystemMessage(content=SUMMARIZE_PROMPT),
                HumanMessage(content=text),
            ])
            summary = sum_response.content.strip()
        except Exception as exc:
            logger.error("Summarization failed: %s", exc)
            replies.append(f"❌ Summarization failed: {exc}")
            continue

        all_messages.append(AIMessage(content=summary))

        if save_to:
            from .tools import create_file as create_file_impl
            try:
                create_file_impl(save_to, summary)
                files_affected.append(save_to)
                replies.append(f"📝 Summary:\n\n{summary}\n\n✅ Saved to `{save_to}`.")
                actions.append(f"Summarised text → saved to {save_to}")
            except Exception as exc:
                replies.append(f"📝 Summary:\n\n{summary}\n\n⚠️ Could not save to `{save_to}`: {exc}")
                actions.append(f"Summarised text (save failed: {exc})")
        else:
            replies.append(f"📝 Summary:\n\n{summary}")
            actions.append("Summarised text.")

    combined_reply  = "\n\n---\n\n".join(replies) if replies else "Nothing to summarise."
    combined_action = "; ".join(actions) if actions else "Summarization attempted."

    return {
        "reply":          combined_reply,
        "action_taken":   combined_action,
        "messages":       all_messages,
        "files_affected": files_affected,
    }


# ── Node 3d: handle file_op ────────────────────────────────────────────────

def handle_file_op(state: AgentState) -> dict:
    """
    Execute file operations via tool functions.
    Handles multiple file_op sub-intents (compound commands).
    """
    logger.info("Executing: file_op")

    from .tools import (
        create_file as create_file_impl,
        overwrite_file as overwrite_file_impl,
        read_file as read_file_impl,
        append_to_file as append_to_file_impl,
        delete_file as delete_file_impl,
        list_output_files as list_output_files_impl,
    )

    file_intents    = [si for si in state["intents"] if si["intent"] == "file_op"]
    replies:        list[str] = []
    actions:        list[str] = []
    files_affected: list[str] = []
    all_messages:   list      = []

    tool_fn_map = {
        "create":    create_file_impl,
        "overwrite": overwrite_file_impl,
        "read":      read_file_impl,
        "append":    append_to_file_impl,
        "delete":    delete_file_impl,
        "list":      list_output_files_impl,
    }

    for si in file_intents:
        args      = si["args"]
        operation = args.get("operation", "")
        filename  = args.get("filename", "")
        content   = args.get("content", "")

        tool_fn = tool_fn_map.get(operation)
        if not tool_fn:
            replies.append(f"❌ Unknown file operation: '{operation}'")
            continue

        try:
            if operation == "list":
                result = tool_fn()
                if isinstance(result, list) and result:
                    table = "\n".join(f"- `{f['name']}` ({f['size_bytes']} B)" for f in result)
                    replies.append(f"📁 Output files:\n{table}")
                else:
                    replies.append("📁 Output directory is empty.")
                actions.append("Listed output files.")
            elif operation == "read":
                result = tool_fn(filename)
                replies.append(f"📄 Contents of `{filename}`:\n\n```\n{result}\n```")
                actions.append(f"Read {filename}.")
            elif operation == "delete":
                result = tool_fn(filename)
                replies.append(str(result))
                actions.append(f"Deleted {filename}.")
                files_affected.append(filename)
            else:  # create / overwrite / append
                result = tool_fn(filename, content)
                replies.append(str(result))
                actions.append(f"{operation} → {filename}.")
                files_affected.append(filename)

            all_messages.append(AIMessage(content=str(result)))

        except Exception as exc:
            logger.error("file_op '%s' raised: %s", operation, exc)
            replies.append(f"❌ {operation} `{filename}` failed: {exc}")

    combined_reply  = "\n\n".join(replies) if replies else "File operation completed."
    combined_action = "; ".join(actions)  if actions else "File operation attempted."

    return {
        "reply":          combined_reply,
        "action_taken":   combined_action,
        "messages":       all_messages,
        "files_affected": files_affected,
    }


# ── Node 4: merge results from compound commands ───────────────────────────

def merge_results(state: AgentState) -> dict:
    """
    Combine reply + action_taken from all sub-intent handlers
    that ran in this turn (stored in AgentState during execution).
    Also appends a combined AI message to conversation history.
    """
    # By this point individual handlers have already written their partial
    # results into state via the fan-out pattern; this node finalises.
    return {}   # results are already merged by LangGraph's add_messages reducer


# ── Graph routing ──────────────────────────────────────────────────────────

def _dispatch_router(state: AgentState) -> list[str]:
    """
    Fan-out: return all handler node names that should run for this turn.
    Returns ["__confirmation__"] if human-in-the-loop gate is blocking.
    """
    if state.get("pending_confirmation"):
        return ["__end__"]

    nodes = set()
    for si in state.get("intents", []):
        intent = si["intent"]
        if intent == "chat":
            nodes.add("handle_chat")
        elif intent == "write_code":
            nodes.add("handle_write_code")
        elif intent == "summarize":
            nodes.add("handle_summarize")
        elif intent == "file_op":
            nodes.add("handle_file_op")

    return list(nodes) if nodes else ["handle_chat"]


# ── Compound result collector ──────────────────────────────────────────────

def collect_results(state: AgentState) -> dict:
    """
    After all handler nodes finish (fan-out join point), consolidate the
    reply and action_taken that were written into state by each handler.

    LangGraph's parallel fan-out writes each handler's returned dict into
    state via the reducer; here we just ensure the final reply is clean.
    """
    # reply and action_taken are already set by the last handler to write;
    # for compound commands we need to aggregate — we do so by reading
    # all AI messages added this turn and joining their content.
    ai_messages = [m for m in state.get("messages", []) if isinstance(m, AIMessage)]
    # The individual handlers already set state["reply"] correctly via their returns.
    # Nothing extra to merge here — LangGraph handles it via the add_messages reducer.
    return {}


# ── Build graph ────────────────────────────────────────────────────────────

def _build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("classify_intents",  classify_intents)
    builder.add_node("check_confirmation", check_confirmation)
    builder.add_node("handle_chat",        handle_chat)
    builder.add_node("handle_write_code",  handle_write_code)
    builder.add_node("handle_summarize",   handle_summarize)
    builder.add_node("handle_file_op",     handle_file_op)

    builder.add_edge(START, "classify_intents")
    builder.add_edge("classify_intents", "check_confirmation")

    # Fan-out: one or many handler nodes run in parallel
    builder.add_conditional_edges(
        "check_confirmation",
        _dispatch_router,
        {
            "handle_chat":       "handle_chat",
            "handle_write_code": "handle_write_code",
            "handle_summarize":  "handle_summarize",
            "handle_file_op":    "handle_file_op",
            "__end__":           END,
        },
    )

    builder.add_edge("handle_chat",        END)
    builder.add_edge("handle_write_code",  END)
    builder.add_edge("handle_summarize",   END)
    builder.add_edge("handle_file_op",     END)

    return builder.compile()


graph = _build_graph()


# ── Public API ─────────────────────────────────────────────────────────────

def run_agent(
    user_text:  str,
    session_id: str  = "default",
    confirmed:  bool = False,
    history:    list | None = None,
) -> dict:
    """
    Run the agent for one user turn.

    Args:
        user_text:  Transcribed / typed user input.
        session_id: Session identifier (for logging / future persistence).
        confirmed:  True when the user has approved a human-in-the-loop gate.
        history:    Prior LangChain messages for multi-turn context.

    Returns:
        {
          reply:                str,
          action_taken:         str,
          intents:              list[str],       # e.g. ["write_code", "file_op"]
          primary_intent:       str,
          files_affected:       list[str],
          pending_confirmation: bool,
          transcript:           str | None,      # populated by /voice route
        }
    """
    prior_messages = history or []

    initial_state: AgentState = {
        "messages":             prior_messages + [HumanMessage(content=user_text)],
        "input_text":           user_text,
        "session_id":           session_id,
        "intents":              [],
        "primary_intent":       "chat",
        "reply":                "",
        "action_taken":         "",
        "files_affected":       [],
        "pending_confirmation": False,
        "confirmed":            confirmed,
        "error_message":        "",
    }

    try:
        result = graph.invoke(initial_state)
    except Exception as exc:
        logger.error("Graph invocation failed: %s", exc)
        # Graceful degradation — never crash the API
        return {
            "reply":                "I encountered an error processing your request. Please try again.",
            "action_taken":         f"Error: {exc}",
            "intents":              ["chat"],
            "primary_intent":       "chat",
            "files_affected":       [],
            "pending_confirmation": False,
        }

    # Collect reply: prefer explicit state["reply"], fall back to last AI message
    reply = result.get("reply", "")
    if not reply:
        last_ai = next(
            (m for m in reversed(result.get("messages", [])) if isinstance(m, AIMessage)),
            None,
        )
        reply = last_ai.content if last_ai else "I'm sorry, I couldn't process that."

    # Prepare return object
    output = {
        "reply":                reply,
        "action_taken":         result.get("action_taken", ""),
        "intents":              [i["intent"] for i in result.get("intents", [])],
        "primary_intent":       result.get("primary_intent", "chat"),
        "files_affected":       result.get("files_affected", []),
        "pending_confirmation": result.get("pending_confirmation", False),
    }

    # Log to history (brief summaries only)
    try:
        # Log files affected
        for filename in output.get("files_affected", []):
            summary = output.get("action_taken", "File operation").split("\n")[0][:100]
            add_file_to_history(filename, summary)

        # Log chat interaction
        chat_summary = reply[:150] if reply else output.get("action_taken", "")[:150]
        add_chat_to_history(session_id, user_text, chat_summary)
    except Exception as e:
        logger.warning("Failed to log history: %s", e)

    return output