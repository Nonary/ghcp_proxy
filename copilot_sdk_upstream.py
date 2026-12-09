"""OpenAI Responses compatibility layer backed by the official Copilot SDK.

The SDK still runs an agent loop, but declaration-only tools deliberately
suspend that loop and expose ``external_tool.requested``.  Encoding the SDK
session/request identity in the OpenAI ``call_id`` lets Codex execute the tool
and resume the same Copilot turn in a later HTTP request.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable
from uuid import uuid4

from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import certifi
import httpx

import auth
import copilot_fusion
import excel_upstream
import excel_model_catalog
import format_translation
import sdk_reasoning_ledger
from codex_sdk_adapter import (
    AdapterValidationError,
    CATALOG_ITEM_TYPES,
    CodexSdkAdapter,
    PendingToolResult,
    ToolCall,
    ToolMetadata,
    decode_call_id as _decode_call_id,
    encode_call_id as _encode_call_id,
)
import util
from constants import TOKEN_DIR

try:
    from copilot import CopilotClient, Tool
    from copilot.generated.rpc import ModelsListRequest
    from copilot.copilot_request_handler import CopilotRequestHandler, CopilotWebSocketForwarder
    from copilot.rpc import ExternalToolTextResultForLlm, HandlePendingToolCallRequest
    from copilot.session import PermissionHandler
    from copilot.session_events import (
        AssistantIntentData,
        AssistantMessageData,
        AssistantMessageDeltaData,
        AssistantReasoningData,
        AssistantReasoningDeltaData,
        AssistantUsageData,
        ExternalToolRequestedData,
        SessionCompactionCompleteData,
        SessionCompactionStartData,
        SessionErrorData,
        SessionIdleData,
        SessionShutdownData,
        SubagentCompletedData,
        SubagentFailedData,
        SubagentSelectedData,
        SubagentStartedData,
    )
except ImportError as exc:  # pragma: no cover - exercised only on broken installs
    CopilotClient = None  # type: ignore[assignment,misc]
    CopilotRequestHandler = object  # type: ignore[assignment,misc]
    CopilotWebSocketForwarder = object  # type: ignore[assignment,misc]
    Tool = None  # type: ignore[assignment,misc]
    ExternalToolTextResultForLlm = None  # type: ignore[assignment,misc]
    _SDK_IMPORT_ERROR: Exception | None = exc
    AssistantIntentData = AssistantMessageData = None  # type: ignore[assignment,misc]
    AssistantReasoningData = AssistantReasoningDeltaData = None  # type: ignore[assignment,misc]
    AssistantUsageData = ExternalToolRequestedData = None  # type: ignore[assignment,misc]
    SessionCompactionCompleteData = SessionCompactionStartData = None  # type: ignore[assignment,misc]
    SessionErrorData = SessionIdleData = SessionShutdownData = None  # type: ignore[assignment,misc]
    SubagentCompletedData = SubagentFailedData = None  # type: ignore[assignment,misc]
    SubagentSelectedData = SubagentStartedData = None  # type: ignore[assignment,misc]
else:
    _SDK_IMPORT_ERROR = None


RESPONSES_UPSTREAM_ENV = "GHCP_RESPONSES_UPSTREAM"
SDK_UPSTREAM = "sdk"
REST_UPSTREAM = "rest"
_TURN_TIMEOUT_SECONDS = float(os.environ.get("GHCP_UPSTREAM_TIMEOUT_SECONDS", "1800") or 1800)
_SDK_STREAM_PROGRESS_TIMEOUT_SECONDS = float(
    os.environ.get("GHCP_SDK_STREAM_PROGRESS_TIMEOUT_SECONDS", "300") or 300
)
_STREAM_FAILURE_CLEANUP_TIMEOUT_SECONDS = 1.0
_KEEPALIVE_INTERVAL_SECONDS = 15.0
_PARALLEL_TOOL_SETTLE_SECONDS = 0.5
# A reasoning summary paragraph still open after this long without SDK
# reasoning events is treated as finished (see _stream_turn).
_REASONING_PART_IDLE_SECONDS = 0.5
# Codex renders completed sequential summary parts, rather than their raw
# delta events. Bound a continuous SDK paragraph so it still becomes visible
# as small live thinking updates when Copilot does not insert blank lines.
_REASONING_PART_MAX_CHARS = 160
_ENVIRONMENT_CONTEXT_RE = re.compile(
    r"<environment_context\b[^>]*>.*?<cwd>\s*(?P<cwd>[^<\r\n]+?)\s*</cwd>.*?</environment_context>",
    re.IGNORECASE | re.DOTALL,
)
_SDK_STATE_DIR = os.path.join(TOKEN_DIR, "copilot-sdk")
_fusion_model_caps: dict[str, dict] = {}
_RUNTIME_CA_BUNDLE_NAME = "runtime-ca-bundle.pem"
_RUNTIME_CA_ENV_VARS = ("SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS", "CURL_CA_BUNDLE")
_SESSION_LEDGER_NAME = "proxy-sessions.json"
_SESSION_ALIASES_NAME = "proxy-session-aliases.json"
_SESSION_USAGE_NAME = "proxy-session-usage.json"
_SESSION_INPUTS_NAME = "proxy-session-inputs.json"
_retired_session_ids: set[str] = set()
_SESSION_LEDGER_LOCK = threading.Lock()
_ABANDONED_SESSION_SECONDS = 24 * 60 * 60

_client: Any = None
_client_token: str | None = None
_client_lock: asyncio.Lock | None = None
_client_pruned = False
_sdk_http_client: httpx.AsyncClient | None = None
_sdk_http_client_lock = threading.Lock()


def _read_session_ledger_unlocked() -> dict[str, float]:
    try:
        with open(_state_path(_SESSION_LEDGER_NAME), encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {
        key: float(value)
        for key, value in payload.items()
        if isinstance(key, str) and isinstance(value, (int, float))
    }


def _write_session_ledger_unlocked(ledger: dict[str, float]) -> None:
    _write_json_state(_state_path(_SESSION_LEDGER_NAME), ledger, "proxy-sessions-")


def _remember_session(session_id: str) -> None:
    with _SESSION_LEDGER_LOCK:
        ledger = _read_session_ledger_unlocked()
        ledger[session_id] = time.time()
        _write_session_ledger_unlocked(ledger)


def _forget_session(session_id: str) -> None:
    with _SESSION_LEDGER_LOCK:
        ledger = _read_session_ledger_unlocked()
        if ledger.pop(session_id, None) is not None:
            _write_session_ledger_unlocked(ledger)
        inputs = _read_json_state(_state_path(_SESSION_INPUTS_NAME))
        if isinstance(inputs, dict) and inputs.pop(session_id, None) is not None:
            _write_json_state(_state_path(_SESSION_INPUTS_NAME), inputs, "proxy-session-inputs-")


def _owns_session(session_id: str) -> bool:
    with _SESSION_LEDGER_LOCK:
        return (
            session_id not in _retired_session_ids
            and session_id in _read_session_ledger_unlocked()
        )


def _state_path(name: str) -> str:
    """Resolve a state file under the current state dir.

    Deliberately computed per call rather than at import: tests redirect
    _SDK_STATE_DIR, and a module-level constant would keep writing to the
    real one.
    """
    return os.path.join(_SDK_STATE_DIR, name)


def _read_json_state(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _write_json_state(path: str, payload: Any, prefix: str) -> None:
    os.makedirs(_SDK_STATE_DIR, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=_SDK_STATE_DIR)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"), sort_keys=True)
        os.replace(temporary_path, path)
    except Exception:
        try:
            os.unlink(temporary_path)
        except OSError:
            pass
        raise


def _read_session_aliases_unlocked() -> dict[str, dict]:
    """Map each caller conversation id to its SDK session and consumed prefix.

    Older files stored a bare session id string; those load with an empty
    watermark, which simply forces one full replay before resuming kicks in.
    """
    payload = _read_json_state(_state_path(_SESSION_ALIASES_NAME))
    if not isinstance(payload, dict):
        return {}
    aliases: dict[str, dict] = {}
    for key, value in payload.items():
        if not isinstance(key, str) or not key:
            continue
        if isinstance(value, str) and value:
            aliases[key] = {"session_id": value, "segments": []}
            continue
        if not isinstance(value, dict):
            continue
        session_id = value.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            continue
        segments = value.get("segments")
        aliases[key] = {
            "session_id": session_id,
            "segments": [s for s in segments if isinstance(s, str)] if isinstance(segments, list) else [],
        }
    return aliases


def _write_session_aliases_unlocked(aliases: dict[str, dict]) -> None:
    _write_json_state(_state_path(_SESSION_ALIASES_NAME), aliases, "proxy-session-aliases-")


def _session_alias(body: dict) -> str | None:
    """Return the caller's stable conversation id, if one was supplied.

    This keys the SDK session a follow-up turn resumes, so it has to be
    per-thread rather than per-conversation: Codex hands the same
    ``session_id`` to a root thread and to every subagent it spawns, and
    resuming a subagent into its parent's session would splice the two
    histories together.  ``thread_id`` distinguishes them.
    """
    value = body.get("session_id") or body.get("sessionId")
    if isinstance(value, str) and value.strip():
        return value.strip()
    # Codex keeps this in client metadata.  Importing lazily avoids making the
    # SDK adapter depend on the rest of the request routing path at import time.
    try:
        import codex_agent_compat
        value = codex_agent_compat.codex_thread_id(body) or codex_agent_compat.codex_session_id(body)
    except Exception:
        value = None
    return value.strip() if isinstance(value, str) and value.strip() else None


def _remember_session_alias(alias: str, session_id: str, fingerprints: list[str]) -> None:
    with _SESSION_LEDGER_LOCK:
        aliases = _read_session_aliases_unlocked()
        aliases[alias] = {"session_id": session_id, "segments": list(fingerprints)}
        _write_session_aliases_unlocked(aliases)


def _session_for_alias(alias: str) -> tuple[str, list[str]] | None:
    """Return the live SDK session for a caller conversation and its watermark."""
    with _SESSION_LEDGER_LOCK:
        entry = _read_session_aliases_unlocked().get(alias)
        if not entry:
            return None
        session_id = entry["session_id"]
        if session_id in _retired_session_ids or session_id not in _read_session_ledger_unlocked():
            return None
        return session_id, entry["segments"]


def _forget_session_aliases(session_ids: set[str]) -> None:
    """Drop alias entries pointing at sessions that no longer exist."""
    if not session_ids:
        return
    with _SESSION_LEDGER_LOCK:
        aliases = _read_session_aliases_unlocked()
        remaining = {
            alias: entry
            for alias, entry in aliases.items()
            if entry["session_id"] not in session_ids
        }
        if len(remaining) != len(aliases):
            _write_session_aliases_unlocked(remaining)


# Caller watermarks become durable once their input is settled by a successful
# turn or a confirmed abort; until then they sit here keyed by SDK session id.
_pending_alias_watermark: dict[str, tuple[str | None, list[str]]] = {}


def _commit_alias_watermark(session_id: str, *, success: bool) -> None:
    pending = _pending_alias_watermark.pop(session_id, None)
    if pending is None or not success:
        return
    alias, fingerprints = pending
    try:
        # Freehand supplies tool IDs even without a caller session alias. Keep
        # its watermark too, so disk resume cannot silently undo context edits.
        with _SESSION_LEDGER_LOCK:
            inputs = _read_json_state(_state_path(_SESSION_INPUTS_NAME))
            if not isinstance(inputs, dict):
                inputs = {}
            inputs[session_id] = fingerprints
            _write_json_state(_state_path(_SESSION_INPUTS_NAME), inputs, "proxy-session-inputs-")
        if alias:
            _remember_session_alias(alias, session_id, fingerprints)
    except OSError:
        pass


def _forget_session_tracking(session_id: str) -> list[str]:
    """Remove proxy metadata so a failed SDK session cannot be resumed."""
    _invalidate_fusion_routes(session_id)
    with _SESSION_LEDGER_LOCK:
        _retired_session_ids.add(session_id)
    _pending_alias_watermark.pop(session_id, None)
    errors: list[str] = []
    for label, forget in (
        ("session ledger", lambda: _forget_session(session_id)),
        ("session aliases", lambda: _forget_session_aliases({session_id})),
        ("usage baselines", lambda: _forget_shutdown_baselines({session_id})),
        ("reasoning ledger", lambda: _reasoning_ledger.forget({session_id})),
    ):
        try:
            forget()
        except OSError as exc:
            errors.append(f"{label}: {exc}")
    return errors


async def _prune_abandoned_sessions(client: Any) -> None:
    cutoff = time.time() - _ABANDONED_SESSION_SECONDS
    with _SESSION_LEDGER_LOCK:
        ledger = _read_session_ledger_unlocked()
    pruned: set[str] = set()
    for session_id, updated_at in ledger.items():
        if updated_at >= cutoff:
            continue
        try:
            await client.delete_session(session_id)
        except Exception:
            pass
        _forget_session(session_id)
        pruned.add(session_id)
    _forget_session_aliases(pruned)
    _forget_shutdown_baselines(pruned)
    _reasoning_ledger.forget(pruned)
    _reasoning_ledger.prune_older_than(cutoff)


async def _delete_owned_session(session_id: str) -> None:
    client = _client
    if client is None or not _owns_session(session_id):
        return
    try:
        await client.delete_session(session_id)
    except Exception:
        return
    tracking_errors = _forget_session_tracking(session_id)
    if tracking_errors:
        print(
            f"copilot_sdk_upstream: failed to clear deleted SDK session metadata: "
            f"{'; '.join(tracking_errors)}",
            flush=True,
        )


def responses_upstream() -> str:
    """Return the selected Codex Responses upstream (SDK by default in v2)."""
    value = os.getenv(RESPONSES_UPSTREAM_ENV, SDK_UPSTREAM).strip().lower()
    return REST_UPSTREAM if value == REST_UPSTREAM else SDK_UPSTREAM


def enabled() -> bool:
    return responses_upstream() == SDK_UPSTREAM


def is_compaction_request(body: dict | None) -> bool:
    """Recognize Codex's in-band manual compaction turn.

    Recent Codex clients post this to /responses rather than
    /responses/compact and terminate the input with a compaction_trigger item.
    """
    if not isinstance(body, dict):
        return False
    input_items = body.get("input")
    return bool(
        isinstance(input_items, list)
        and input_items
        and isinstance(input_items[-1], dict)
        and input_items[-1].get("type") == "compaction_trigger"
    )


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


@dataclass
class ToolRegistration:
    tools: list[Any] = field(default_factory=list)
    adapter: CodexSdkAdapter = field(default_factory=CodexSdkAdapter)

    @property
    def names(self) -> dict[str, ToolMetadata]:
        return self.adapter.names


def build_tool_registration(body: dict) -> ToolRegistration:
    if Tool is None:
        return ToolRegistration()
    adapter = CodexSdkAdapter.from_request(body)
    return ToolRegistration(
        tools=[Tool(**options) for options in adapter.tool_options],
        adapter=adapter,
    )


def _text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else json.dumps(content, ensure_ascii=False)
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict):
            text = part.get("text")
            if isinstance(text, str):
                parts.append(text)
            elif part.get("type") in {"input_image", "image_url"}:
                parts.append("[image supplied by client]")
    return "\n".join(part for part in parts if part)


def _image_attachment_from_part(part: dict, index: int) -> dict | None:
    """Convert one Responses input_image block into an SDK blob attachment."""
    image_url = part.get("image_url")
    if isinstance(image_url, dict):
        image_url = image_url.get("url")

    data = None
    media_type = part.get("media_type") or part.get("mime_type")
    if isinstance(image_url, str) and image_url.lower().startswith("data:"):
        header, separator, encoded = image_url.partition(",")
        if separator:
            media_type = header[5:].split(";", 1)[0] or media_type or "image/png"
            try:
                data = base64.b64encode(
                    base64.b64decode(encoded, validate=False)
                ).decode("ascii")
            except (ValueError, binascii.Error):
                data = None
    elif isinstance(part.get("image_base64"), str):
        data = part["image_base64"]

    if not isinstance(data, str) or not data or not isinstance(media_type, str) or not media_type:
        return None

    extension = media_type.partition("/")[2] or "bin"
    return {
        "type": "blob",
        "data": data,
        "mimeType": media_type,
        "displayName": f"image-{index}.{extension}",
    }


def _image_attachments_from_content(content: Any, *, start_index: int = 1) -> list[dict]:
    """Collect inline image attachments from nested Responses content."""
    attachments: list[dict] = []

    def visit(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                visit(item)
            return
        if not isinstance(value, dict):
            return
        if str(value.get("type", "")).lower() in {"input_image", "image_url"}:
            attachment = _image_attachment_from_part(
                value, start_index + len(attachments)
            )
            if attachment is not None:
                attachments.append(attachment)
        for nested in value.values():
            if isinstance(nested, (dict, list)):
                visit(nested)

    visit(content)
    return attachments


def _attachments_for_prompt(value: Any, prompt_segments: list[str]) -> list[dict]:
    """Return image blobs belonging to the user segments sent in this turn."""
    if not isinstance(value, list) or not prompt_segments:
        return []

    remaining = list(prompt_segments)
    attachments: list[dict] = []
    for item in format_translation._latest_compaction_window(value):
        if (
            not isinstance(item, dict)
            or item.get("role") not in {"user", "developer", "system"}
        ):
            continue
        item_user_segments = [
            text
            for kind, text in _render_input_segments([item])
            if kind == _SEGMENT_USER
        ]
        if not item_user_segments:
            continue
        matched = False
        for text in item_user_segments:
            match_index = next(
                (
                    index
                    for index, candidate in enumerate(remaining)
                    if candidate == text
                    or (len(prompt_segments) == 1 and text in candidate)
                ),
                None,
            )
            if match_index is not None:
                remaining.pop(match_index)
                matched = True
        if matched:
            attachments.extend(_image_attachments_from_content(item.get("content")))
    return attachments


# Segment kinds.  ``_SEGMENT_USER`` marks content that originates with the
# caller; ``_SEGMENT_ECHO`` marks a transcript echo of work the SDK session
# performed itself, which a resumed session already holds and must not be
# re-sent; ``_SEGMENT_SUMMARY`` is the client-side compaction summary, which
# the session wrote itself; ``_SEGMENT_SYNTHETIC`` is text the proxy adds to
# a single turn (the post-compaction nudge).  The caller's next transcript
# never contains synthetic text, so it stays out of the resume watermark --
# fingerprinting it used to force a fresh session, and a replay of the whole
# post-compaction window, on the first real user message after a compaction.
_SEGMENT_USER = "user"
_SEGMENT_ECHO = "echo"
_SEGMENT_SUMMARY = "summary"
_SEGMENT_SYNTHETIC = "synthetic"

_CONTINUE_AFTER_COMPACTION_PROMPT = (
    "User: Please continue and complete your response to the user's request based on "
    "the work already completed in the summary above. Do not repeat investigations or "
    "tool calls already documented in the summary."
)


def _render_input_segments(value: Any) -> list[tuple[str, str]]:
    """Render a Responses transcript into ordered ``(kind, text)`` segments."""
    if isinstance(value, str):
        return [(_SEGMENT_USER, value)] if value else []
    if not isinstance(value, list):
        text = _text_from_content(value)
        return [(_SEGMENT_USER, text)] if text else []
    rendered: list[tuple[str, str]] = []
    # Truncate to the latest compaction window so pre-compaction history is not replayed.
    window_items = format_translation._latest_compaction_window(value)
    saw_compaction = False
    saw_user_after_compaction = False
    for item in window_items:
        if isinstance(item, str):
            rendered.append((_SEGMENT_USER, f"User: {item}"))
            if saw_compaction:
                saw_user_after_compaction = True
            continue
        if not isinstance(item, dict):
            continue
        if format_translation._is_subagent_notification_message(item):
            continue
        item_type = item.get("type")
        if item_type == "reasoning":
            continue
        if item_type == "compaction":
            saw_compaction = True
            saw_user_after_compaction = False
            encrypted_content = item.get("encrypted_content")
            summary_text = None
            if isinstance(encrypted_content, str):
                summary_text = format_translation.decode_fake_compaction(encrypted_content)
            if not summary_text:
                summary_text = item.get("output_text") or item.get("summary") or item.get("text")
            if summary_text:
                rendered.append((
                    _SEGMENT_SUMMARY,
                    f"Assistant: {format_translation.FAKE_COMPACTION_SUMMARY_LABEL}\n{summary_text}",
                ))
            continue
        if item_type in {"function_call", "custom_tool_call"}:
            rendered.append((_SEGMENT_ECHO, CodexSdkAdapter.render_tool_call(item)))
            continue
        if item_type in {"function_call_output", "custom_tool_call_output"}:
            rendered.append((_SEGMENT_ECHO, f"Tool result: {_text_from_content(item.get('output'))}"))
            continue
        role = item.get("role") or ("assistant" if item_type == "message" else "user")
        text = _text_from_content(item.get("content"))
        if text:
            if text.startswith(format_translation.FAKE_COMPACTION_SUMMARY_LABEL):
                saw_compaction = True
                saw_user_after_compaction = False
                rendered.append((
                    _SEGMENT_SUMMARY,
                    f"Assistant: {text}",
                ))
            else:
                is_assistant = str(role).lower() == "assistant"
                kind = _SEGMENT_ECHO if is_assistant else _SEGMENT_USER
                if not is_assistant and saw_compaction:
                    if not any(marker in text for marker in (
                        "<environment_context>",
                        "<permissions instructions>",
                        "<skills_instructions>",
                        "<instructions>",
                        "# AGENTS.md",
                    )):
                        saw_user_after_compaction = True
                rendered.append((kind, f"{str(role).capitalize()}: {text}"))

    if saw_compaction and not saw_user_after_compaction:
        rendered.append((_SEGMENT_SYNTHETIC, _CONTINUE_AFTER_COMPACTION_PROMPT))

    return rendered


def input_to_prompt(value: Any) -> str:
    """Render a full Responses transcript into one SDK user message."""
    return "\n\n".join(text for _, text in _render_input_segments(value))


def _durable_segments(segments: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The segments the caller's later transcripts will replay verbatim."""
    return [segment for segment in segments if segment[0] != _SEGMENT_SYNTHETIC]


def _segment_fingerprint(kind: str, text: str) -> str:
    return hashlib.sha1(f"{kind}\x00{text}".encode("utf-8")).hexdigest()


def _segment_fingerprints(segments: list[tuple[str, str]]) -> list[str]:
    return [_segment_fingerprint(kind, text) for kind, text in _durable_segments(segments)]


# The last thing a session consumes before the caller compacts is the proxy's
# summary request, so this fingerprint at the end of a watermark identifies a
# session that wrote the compaction summary now sitting in the transcript.
_SUMMARY_REQUEST_FINGERPRINT = _segment_fingerprint(
    _SEGMENT_USER, f"User: {format_translation.COMPACTION_SUMMARY_PROMPT}"
)


def _resume_delta(
    segments: list[tuple[str, str]],
    fingerprints: list[str],
    seen: list[str],
) -> list[str]:
    """Return the caller-authored text a resumed session has not consumed yet.

    An empty result means the session cannot be resumed against this
    transcript -- either nothing new arrived, or the history diverged from
    what the session consumed -- and the caller should try
    ``_compaction_resume_delta`` before falling back to a fresh session
    carrying the full transcript.
    """
    if not seen or len(seen) >= len(fingerprints):
        return []
    if fingerprints[: len(seen)] != seen:
        return []
    durable = _durable_segments(segments)
    new_text = [text for kind, text in durable[len(seen):] if kind == _SEGMENT_USER]
    if not new_text:
        return []
    new_text.extend(text for kind, text in segments if kind == _SEGMENT_SYNTHETIC)
    return new_text


def _compaction_resume_delta(
    segments: list[tuple[str, str]],
    fingerprints: list[str],
    seen: list[str],
) -> list[str]:
    """Return what to send a session whose caller just compacted its transcript.

    A client-side compaction rewrites the transcript to preamble + summary, so
    the prefix check in ``_resume_delta`` fails even though the SDK session
    that wrote that summary is the right home for the thread: it still holds
    the working context (the SDK manages its own window), and the summary is
    its own last turn.  Replaying the summary into a fresh session instead
    hands the model a second-hand account of its own work, which it then
    re-verifies from scratch.  Recognize the handoff -- the session's last
    consumed segment was the proxy's summary request and the caller's
    preamble is unchanged -- and send only what follows the summary.
    """
    if not seen or seen[-1] != _SUMMARY_REQUEST_FINGERPRINT:
        return []
    durable = _durable_segments(segments)
    summary_index = next(
        (index for index, (kind, _) in enumerate(durable) if kind == _SEGMENT_SUMMARY),
        None,
    )
    if summary_index is None:
        return []
    if fingerprints[:summary_index] != seen[:summary_index]:
        return []
    new_text = [text for kind, text in durable[summary_index + 1:] if kind == _SEGMENT_USER]
    new_text.extend(text for kind, text in segments if kind == _SEGMENT_SYNTHETIC)
    return new_text


def _is_caller_message(item: Any) -> bool:
    return CodexSdkAdapter.is_caller_message(item)


def resolve_tool_continuation(value: Any) -> tuple[str, list[PendingToolResult]] | None:
    return CodexSdkAdapter.continuation(value)


async def _get_client():
    global _client, _client_lock, _client_pruned, _client_token, _fusion_model_caps
    if _SDK_IMPORT_ERROR is not None or CopilotClient is None:
        raise RuntimeError(
            "The official Copilot SDK is not installed. Run: pip install github-copilot-sdk"
        ) from _SDK_IMPORT_ERROR
    if _client_lock is None:
        _client_lock = asyncio.Lock()
    token = auth.load_access_token()
    async with _client_lock:
        if _client is not None and token == _client_token:
            return _client
        if _client is not None:
            # Retained idle sessions belong to this runtime connection. Never
            # reuse their Python wrappers after replacing the authenticated client.
            await _evict_all_live_sessions()
            await _close_websocket_pool()
            await _client.stop()
        _configure_runtime_ca_bundle()
        _fusion_model_caps = {}
        _fusion_routes.clear()
        os.makedirs(_SDK_STATE_DIR, exist_ok=True)
        _client = CopilotClient(
            github_token=token,
            use_logged_in_user=token is None,
            working_directory=os.getcwd(),
            base_directory=_SDK_STATE_DIR,
            log_level=os.getenv("GHCP_SDK_LOG_LEVEL", "error"),
            mode="empty",
            **_request_handler_options(),
        )
        await _client.start()
        _client_token = token
        if not _client_pruned:
            await _prune_abandoned_sessions(_client)
            _client_pruned = True
        return _client


async def refresh_fusion_model_capabilities(client: Any = None) -> dict[str, dict]:
    """Discover native Fusion tiers, which list_models() does not preserve."""
    global _fusion_model_caps
    try:
        if client is None:
            client = await _get_client()
        catalog = await asyncio.wait_for(
            client.rpc.models.list(ModelsListRequest(), timeout=10), timeout=10,
        )
        payload = catalog.to_dict()
        discovered = (
            copilot_fusion.model_capabilities(payload) if isinstance(payload, dict) else {}
        )
    except Exception:
        # Missing metadata or failed discovery must not advertise a selectable
        # tier or reuse stale account-specific eligibility.
        discovered = {}
    _fusion_model_caps = discovered
    return get_fusion_model_capabilities()


def get_fusion_model_capabilities() -> dict[str, dict]:
    """Snapshot for the synchronous client-picker capability provider."""
    return copy.deepcopy(_fusion_model_caps)


def _write_runtime_ca_bundle(parts: list[str]) -> str | None:
    content = "\n".join(part.strip() for part in parts if part.strip())
    if not content:
        return None
    try:
        os.makedirs(_SDK_STATE_DIR, exist_ok=True)
        descriptor, temporary_path = tempfile.mkstemp(
            prefix="runtime-ca-",
            suffix=".tmp",
            dir=_SDK_STATE_DIR,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="ascii") as handle:
                handle.write(content)
                handle.write("\n")
            path = _state_path(_RUNTIME_CA_BUNDLE_NAME)
            os.replace(temporary_path, path)
            return path
        except OSError:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass
            return None
    except OSError:
        return None


def _macos_keychain_ca_bundle() -> str | None:
    if sys.platform != "darwin":
        return None

    keychain_parts: list[str] = []
    keychains = (
        "/Library/Keychains/System.keychain",
        os.path.expanduser("~/Library/Keychains/login.keychain-db"),
    )
    for keychain in keychains:
        try:
            result = subprocess.run(
                ["security", "find-certificate", "-a", "-p", keychain],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            continue
        if result.returncode == 0 and "BEGIN CERTIFICATE" in result.stdout:
            keychain_parts.append(result.stdout)
    if not keychain_parts:
        return None

    try:
        with open(certifi.where(), encoding="ascii") as handle:
            certifi_bundle = handle.read()
    except OSError:
        certifi_bundle = ""
    return _write_runtime_ca_bundle([*keychain_parts, certifi_bundle])


def _runtime_ca_bundle_path() -> str:
    for variable in _RUNTIME_CA_ENV_VARS:
        value = os.environ.get(variable, "").strip()
        if value:
            return value

    keychain_bundle = _macos_keychain_ca_bundle()
    if keychain_bundle:
        return keychain_bundle
    if sys.platform == "darwin":
        print(
            "Warning: could not export macOS Keychain certificates; using the default CA bundle.",
            file=sys.stderr,
            flush=True,
        )

    default_cafile = ssl.get_default_verify_paths().cafile
    if default_cafile and os.path.isfile(default_cafile):
        return default_cafile
    return certifi.where()


def _configure_runtime_ca_bundle() -> str:
    """Give the native SDK runtime the same trusted roots as the host."""
    bundle_path = _runtime_ca_bundle_path()
    if not any(os.environ.get(variable, "").strip() for variable in _RUNTIME_CA_ENV_VARS):
        for variable in _RUNTIME_CA_ENV_VARS:
            os.environ[variable] = bundle_path
    return bundle_path


def _runtime_ssl_context() -> ssl.SSLContext:
    context = ssl.create_default_context(cafile=_configure_runtime_ca_bundle())
    if sys.platform == "darwin" and hasattr(ssl, "VERIFY_X509_STRICT"):
        context.verify_flags &= ~ssl.VERIFY_X509_STRICT
    return context


def _get_sdk_http_client() -> httpx.AsyncClient:
    global _sdk_http_client
    if _sdk_http_client is not None:
        return _sdk_http_client
    with _sdk_http_client_lock:
        if _sdk_http_client is None:
            _sdk_http_client = httpx.AsyncClient(
                timeout=None,
                follow_redirects=False,
                verify=_runtime_ssl_context(),
                trust_env=True,
            )
    return _sdk_http_client


def _reasoning_effort(body: dict) -> str | None:
    top_level_effort = body.get("reasoning_effort")
    if top_level_effort in {"low", "medium", "high", "xhigh", "max"}:
        return top_level_effort
    reasoning = body.get("reasoning")
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    return effort if effort in {"low", "medium", "high", "xhigh", "max"} else None


def _model_id_for_lookup(model: Any) -> str | None:
    if not isinstance(model, str) or not model.strip():
        return None
    value = model.strip().lower()
    # The Responses API may use provider-qualified ids while the SDK's model
    # registry stores the Copilot id without the provider prefix.
    if "/" in value:
        value = value.rsplit("/", 1)[1]
    return value


def _model_supports_reasoning_effort(
    model: Any,
    requested_effort: str,
    models: Any,
) -> bool | None:
    """Return the SDK registry's reasoning-effort capability for ``model``.

    ``None`` means that the registry could not answer (for example, an older
    SDK does not expose model metadata).  It is important to distinguish that
    from ``False``: the Copilot RPC rejects *any* reasoning-effort field for
    models such as Gemini Flash, rather than simply ignoring it.
    """
    requested_id = _model_id_for_lookup(model)
    if requested_id is None or not isinstance(models, (list, tuple)):
        return None

    for info in models:
        info_id = _model_id_for_lookup(getattr(info, "id", None))
        if info_id != requested_id:
            continue

        supported_efforts = getattr(info, "supported_reasoning_efforts", None)
        if isinstance(supported_efforts, (list, tuple)):
            return any(
                isinstance(effort, str) and effort.lower() == requested_effort.lower()
                for effort in supported_efforts
            )

        capabilities = getattr(info, "capabilities", None)
        supports = getattr(capabilities, "supports", None)
        supported = getattr(supports, "reasoning_effort", None)
        if isinstance(supported, bool):
            return supported
        return None
    return None


async def _validate_requested_model(body: dict, client: Any) -> None:
    """Do not let the SDK silently replace an unknown explicit model."""
    if copilot_fusion.is_fusion_model(body.get("model")):
        try:
            tier = copilot_fusion.tier_for_request(body)
        except ValueError as exc:
            raise AdapterValidationError(str(exc)) from exc
        capabilities = await refresh_fusion_model_capabilities(client)
        available = capabilities.get(copilot_fusion.MODEL_ID, {}).get("fusion_tiers", [])
        if tier not in available:
            raise AdapterValidationError(
                f"Copilot Fusion {tier!r} tier is not available in the current "
                "SDK catalog for this account. Choose a model from /v1/models."
            )
        return
    requested_id = _model_id_for_lookup(body.get("model"))
    if requested_id is None or requested_id == "auto":
        return
    try:
        models = await client.list_models()
    except Exception:
        # Discovery can fail independently of inference. Retain compatibility
        # with older SDKs, but report the actual model from response events.
        return
    if not isinstance(models, (list, tuple)):
        return
    available_ids = {
        model_id
        for info in models
        if (model_id := _model_id_for_lookup(getattr(info, "id", None)))
    }
    if available_ids and requested_id not in available_ids:
        raise AdapterValidationError(
            f"Model {body.get('model')!r} is not available in the current Copilot "
            "catalog. Choose a model from /v1/models; refusing to silently "
            "substitute the SDK's default model."
        )


async def _reasoning_effort_for_client(body: dict, client: Any) -> str | None:
    """Filter the requested effort using the SDK's cached ``models.list``."""
    if copilot_fusion.is_fusion_model(body.get("model")):
        # Fusion selects an ensemble/routing tier, not the chosen model's
        # token-level reasoning effort. Sending both changes the semantics.
        return None
    requested = _reasoning_effort(body)
    if requested is None:
        return None

    try:
        models = await client.list_models()
    except Exception:
        models = None

    # Keep the legacy behavior for model registries unavailable to this SDK,
    # except for Gemini/Grok where sending the field is known to be invalid.
    requested_model = body.get("model")
    supported = _model_supports_reasoning_effort(requested_model, requested, models)
    if supported is False:
        return None
    if supported is True:
        return requested
    model_id = _model_id_for_lookup(requested_model) or ""
    if model_id.startswith(("gemini-", "grok-")):
        return None
    return requested


# Codex sends Luna a one-line system prompt and relies on the model to write
# its own commentary-phase progress updates, which the app shows between tool
# calls (the Excel upstream's models do this natively).  Through the SDK, Luna
# writes none unless asked, so the app shows only "Thinking" until the final
# answer.  With this instruction it sends a commentary message beside its tool
# calls, which the output translator already forwards as a separate item.
_PROGRESS_UPDATE_INSTRUCTIONS = (
    "Intermediary updates: while you work, keep the user informed with short "
    "commentary messages. Before a tool call or group of related tool calls, and "
    "whenever you learn something that changes your plan, write one or two plain "
    "sentences saying what you found and what you will do next. Send these "
    "alongside the tool call; do not wait for the final answer. Do not repeat an "
    "update you already gave."
)


def _reasoning_summary(body: dict) -> str:
    """Map Responses reasoning settings to the SDK's summary modes."""
    reasoning = body.get("reasoning")
    summary = reasoning.get("summary") if isinstance(reasoning, dict) else None
    if summary in {"none", "concise", "detailed"}:
        return summary
    return "detailed"


def _input_text_fragments(value: Any):
    """Yield text fields from Responses input items without flattening tool data.

    Codex sends the active workspace in a user ``<environment_context>`` item.
    Keeping this traversal limited to message content avoids treating an
    arbitrary ``<cwd>`` string in a tool result or function argument as the
    workspace for host Git context.
    """
    if isinstance(value, str):
        yield value
        return
    if isinstance(value, list):
        for item in value:
            yield from _input_text_fragments(item)
        return
    if not isinstance(value, dict):
        return

    if value.get("type") == "message" or value.get("role") in {
        "user",
        "developer",
        "system",
    }:
        yield from _input_text_fragments(value.get("content"))
        return
    if value.get("type") in {"input_text", "output_text", "text"}:
        text = value.get("text")
        if isinstance(text, str):
            yield text


def _workspace_from_request(body: dict) -> str | None:
    """Return the existing workspace advertised by Codex, if present.

    The proxy process is normally started from the proxy checkout, while the
    desktop client can use the same proxy for any open workspace.  The SDK's
    host Git setting is session-scoped, so using ``os.getcwd()`` here would
    make Git context resolve against the wrong repository.  Only accept an
    absolute, existing directory from Codex's structured environment context;
    otherwise leave host Git operations disabled rather than guessing.
    """
    if not isinstance(body, dict):
        return None

    matches: list[str] = []
    for fragment in _input_text_fragments(body.get("input")):
        matches.extend(
            match.group("cwd").strip()
            for match in _ENVIRONMENT_CONTEXT_RE.finditer(fragment)
        )
    for candidate in reversed(matches):
        if not os.path.isabs(candidate) or not os.path.isdir(candidate):
            continue
        return os.path.realpath(candidate)
    return None


def _session_options(
    body: dict,
    registration: ToolRegistration,
    *,
    reasoning_effort: str | None | object = ...,
) -> dict[str, Any]:
    instructions = body.get("instructions")
    if reasoning_effort is ...:
        reasoning_effort = (
            None if copilot_fusion.is_fusion_model(body.get("model"))
            else _reasoning_effort(body)
        )
    working_directory = _workspace_from_request(body)
    if registration.tools:
        available_tools: list[str] | None = [
            f"custom:{tool.name}" for tool in registration.tools
        ]
    else:
        # Codex's null/omitted or explicitly empty tools declaration means no
        # caller-owned tools. The SDK still requires an explicit allowlist in
        # mode="empty"; [] is its representation of that declaration.
        available_tools = []
    options: dict[str, Any] = {
        "model": body.get("model") if isinstance(body.get("model"), str) else None,
        "reasoning_effort": reasoning_effort,
        # The SDK's CAPI WebSocket Responses transport coalesces/withholds
        # reasoning summary updates before it emits session events.  The HTTP
        # transport delivers the same summaries as small
        # ``assistant.reasoning_delta`` events, which is what Codex's live
        # thinking UI consumes.  Keep the SDK's session/tool mechanics while
        # explicitly selecting that proven transport.
        "capi": {"enable_web_socket_responses": False},
        # The SDK does not emit Copilot's reasoning/intent timeline events
        # unless a reasoning summary mode is selected.  Without this, Codex
        # receives only the final answer and tool calls.
        "reasoning_summary": _reasoning_summary(body),
        "streaming": bool(body.get("stream")),
        "tools": registration.tools,
        # Resume may retain previously registered tools when the new list is
        # empty. An explicit allowlist also enforces removals/tool_choice=none.
        "available_tools": available_tools,
        # The runtime owns tool_search; it must not become a client tool call.
        # No declared tools (including tool_choice=none) means no search either.
        "tool_search": {
            "enabled": any(tool.defer == "auto" for tool in registration.tools),
            "defer_threshold": 20,
        },
        "include_sub_agent_streaming_events": True,
        "on_permission_request": PermissionHandler.approve_all,
        # Resumed SDK sessions own their conversation history, so they also
        # need the SDK's context-window management.  Disabling this makes a
        # long-lived Codex thread fail before the caller gets a chance to
        # consume the proxy's /responses/compact handoff.
        "infinite_sessions": {"enabled": True},
        "enable_managed_settings": False,
        "enable_config_discovery": False,
        "skip_custom_instructions": True,
        "enable_skills": False,
        "enable_file_hooks": False,
        # ChatGPT's commit UI performs the actual commit through the local
        # Codex app-server.  The SDK still needs workspace-scoped Git context
        # for model turns such as commit-message generation.  Do not enable it
        # without an explicit workspace: this proxy is itself a Git checkout,
        # and falling back to os.getcwd() would leak the proxy repo's context
        # into an unrelated desktop workspace.
        "enable_host_git_operations": working_directory is not None,
    }
    if copilot_fusion.is_fusion_model(body.get("model")):
        try:
            options["capi"]["fusion_tier"] = copilot_fusion.tier_for_request(body)
        except ValueError as exc:
            raise AdapterValidationError(str(exc)) from exc
        options["model"] = copilot_fusion.MODEL_ID
        options.pop("reasoning_effort", None)
    if working_directory is not None:
        options["working_directory"] = working_directory
    if isinstance(instructions, str) and instructions:
        options["system_message"] = {
            "mode": "replace",
            "content": f"{instructions}\n\n{_PROGRESS_UPDATE_INSTRUCTIONS}",
        }
    return {key: value for key, value in options.items() if value is not None}


# ---------------------------------------------------------------------------
# Live session pool
# ---------------------------------------------------------------------------
#
# Each Codex tool call used to end with ``session.disconnect`` (a
# ``session.destroy`` RPC) and the tool result arrived a moment later on a
# fresh ``resume_session``.  The SDK's own context management could not
# survive that cycle: its background compaction starts at the turn's first
# model call and takes ~25s, so every destroy killed it mid-flight, the
# resumed session rebuilt the full context from disk, and the next turn
# started the same compaction again -- 24 wasted summary calls in twelve
# minutes on one session, with the context never shrinking.  Keeping the
# session connected across the tool round-trip lets the turn run the way the
# SDK expects (result -> model -> ... -> turn end), so a compaction that
# starts during a turn can finish and take effect. Completed user turns must
# stay connected too: SDK session persistence omits encrypted reasoning. A
# destroy/resume cycle removes historical reasoning from the next model input
# even when the caller replays an unchanged Responses prefix.

_LIVE_SESSION_IDLE_SECONDS = float(os.environ.get("GHCP_SDK_SESSION_IDLE_SECONDS", "1800") or 1800)
_MAX_IDLE_SESSIONS = 32
_LIVE_COMPACTION_WAIT_SECONDS = 600.0


@dataclass
class _LiveSession:
    session: Any
    options: dict[str, Any] | None = None
    input_fingerprints: list[str] = field(default_factory=list)
    in_use: bool = True
    pending_calls: bool = False
    compaction_in_flight: bool = False
    compaction_settled: asyncio.Event = field(default_factory=asyncio.Event)
    unsubscribe: Callable[[], None] | None = None
    reaper: asyncio.Task | None = None
    released_at: float = 0.0
    # The current caller's reasoning summary delivery, for model calls the
    # SDK issues on this session (see _UpstreamRequestHandler).
    summary_delivery: str | None = None
    # tool_choice for the current turn's model calls; "none" while compacting.
    tool_choice: str | None = None
    # The current request's trace diagnostics; model calls are added to it.
    diagnostics: dict | None = None
    # Model calls made while no request was attached, for the next trace.
    background_calls: list = field(default_factory=list)
    # Aborts an interrupted turn and releases the session (_stream_turn).
    settling: asyncio.Task | None = None
    fusion_route_generation: int = 0


_live_sessions: dict[str, _LiveSession] = {}


@dataclass(frozen=True)
class _FusionRoute:
    expires_at: float
    config: str
    content: bytes = field(repr=False)
    headers: list[tuple[str, str]] = field(repr=False)


_FUSION_ROUTE_REFRESH_SECONDS = 300.0
_MAX_FUSION_ROUTES = 128
_fusion_routes: OrderedDict[tuple[str, str], _FusionRoute] = OrderedDict()


def _invalidate_fusion_routes(session_id: str) -> None:
    entry = _live_sessions.get(session_id)
    if entry is not None:
        entry.fusion_route_generation += 1
    for key in [key for key in _fusion_routes if key[0] == session_id]:
        del _fusion_routes[key]


def _set_compaction_state(entry: _LiveSession, in_flight: bool) -> None:
    entry.compaction_in_flight = in_flight
    if in_flight:
        entry.compaction_settled.clear()
    else:
        entry.compaction_settled.set()
        _invalidate_fusion_routes(entry.session.session_id)


def _is_compaction_event(event: Any, *, started: bool) -> bool:
    data = getattr(event, "data", None)
    if started:
        return (
            (SessionCompactionStartData is not None and isinstance(data, SessionCompactionStartData))
            or _event_name(event) == "session.compaction_start"
        )
    return (
        (SessionCompactionCompleteData is not None and isinstance(data, SessionCompactionCompleteData))
        or _event_name(event) == "session.compaction_complete"
    )


async def _track_live_session(
    session: Any,
    *,
    options: dict[str, Any] | None = None,
    fingerprints: list[str] | None = None,
) -> _LiveSession:
    """Register a session object the current request is about to drive."""
    entry = _live_sessions.get(session.session_id)
    if entry is not None:
        if entry.session is session:
            if options is not None:
                entry.options = copy.deepcopy(options)
            if fingerprints is not None:
                entry.input_fingerprints = list(fingerprints)
            entry.in_use = True
            if entry.reaper is not None:
                entry.reaper.cancel()
                entry.reaper = None
            return entry
        # A different object for the same id: the old one was superseded by
        # a resume, so it no longer represents the runtime session.
        await _evict_live_session(session.session_id)

    entry = _LiveSession(
        session=session,
        options=copy.deepcopy(options),
        input_fingerprints=list(fingerprints or []),
    )
    loop = asyncio.get_running_loop()

    def handler(event: Any) -> None:
        if _is_compaction_event(event, started=True):
            loop.call_soon_threadsafe(_set_compaction_state, entry, True)
        elif _is_compaction_event(event, started=False):
            loop.call_soon_threadsafe(_set_compaction_state, entry, False)
        elif _event_name(event) == "session.model_change":
            loop.call_soon_threadsafe(_invalidate_fusion_routes, session.session_id)

    try:
        entry.unsubscribe = session.on(handler)
    except Exception:
        entry.unsubscribe = None
    _live_sessions[session.session_id] = entry
    return entry


async def _reuse_live_session(
    session_id: str, *, allow_pending: bool, options: dict[str, Any],
    diagnostics: dict | None = None,
) -> Any | None:
    """Hand back a connected session for ``session_id`` if one is idle.

    A new user message cancels pending tool work in place and waits for idle.
    Disconnecting just to set ``continue_pending_work=False`` on a disk resume
    loses the live reasoning prefix. Changed configuration still needs a
    resume: the SDK's live options API cannot
    replace tool declarations or the system message. Unchanged configurations
    stay connected so ordinary tool round-trips preserve background compaction.
    """
    entry = _live_sessions.get(session_id)
    if entry is not None and entry.settling is not None and not entry.settling.done():
        # The previous request was interrupted and is still waiting for the
        # runtime to go idle; it then parks or retires this session.
        try:
            await asyncio.wait_for(
                asyncio.shield(entry.settling),
                _ABORT_REQUEST_TIMEOUT_SECONDS + _ABORT_SETTLE_SECONDS + 1.0,
            )
        except Exception:
            pass
        entry = _live_sessions.get(session_id)
    if diagnostics is not None:
        diagnostics["reuse_miss"] = "not_connected" if entry is None else "in_use" if entry.in_use else None
    if entry is None or entry.in_use:
        return None
    if entry.options != options:
        previous = entry.options or {}
        if (
            previous.get("model") != options.get("model")
            or previous.get("capi") != options.get("capi")
        ):
            _invalidate_fusion_routes(session_id)
        if diagnostics is not None:
            diagnostics["reuse_miss"] = "configuration_changed"
            diagnostics["changed_options"] = sorted(
                key for key in set(entry.options or {}) | set(options)
                if (entry.options or {}).get(key) != options.get(key)
            )
        await _evict_live_session(session_id)
        return None
    aborted_pending = entry.pending_calls and not allow_pending
    if aborted_pending:
        # Claim the session before awaiting: another request/reaper must not
        # take it while the old turn's final events are still arriving. The
        # settle task owns cleanup even if this request is cancelled.
        entry.in_use = True
        if entry.reaper is not None:
            entry.reaper.cancel()
            entry.reaper = None
        queue, unsubscribe = _event_queue(entry.session)
        task = _settle_interrupted_turn(entry.session, queue, unsubscribe, parkable=True)
        await asyncio.shield(task)
        settled_entry = _live_sessions.get(session_id)
        if settled_entry is not entry or entry.in_use or entry.pending_calls:
            if diagnostics is not None:
                diagnostics["reuse_miss"] = "pending_abort_failed"
            return None
    if diagnostics is not None:
        diagnostics["operation"] = "reuse_live_after_abort" if aborted_pending else "reuse_live"
    entry.in_use = True
    if entry.reaper is not None:
        entry.reaper.cancel()
        entry.reaper = None
    return entry.session


def _session_input_fingerprints(body: dict, session_id: str) -> list[str]:
    """Find the caller history already consumed by a live or persisted session."""
    entry = _live_sessions.get(session_id)
    seen = entry.input_fingerprints if entry is not None else []
    if not seen:
        alias = _session_alias(body)
        known = _session_for_alias(alias) if alias else None
        if known is not None and known[0] == session_id:
            seen = known[1]
    if not seen and _owns_session(session_id):
        with _SESSION_LEDGER_LOCK:
            inputs = _read_json_state(_state_path(_SESSION_INPUTS_NAME))
        saved = inputs.get(session_id) if isinstance(inputs, dict) else None
        if isinstance(saved, list) and all(isinstance(value, str) for value in saved):
            seen = saved
    return seen


def _continuation_prompt(
    body: dict,
    session_id: str,
    segments: list[tuple[str, str]],
    fingerprints: list[str],
) -> str:
    """Find new caller instructions without replaying the session's history."""
    seen = _session_input_fingerprints(body, session_id)
    if seen and fingerprints[:len(seen)] == seen:
        return "\n\n".join(
            text for kind, text in _durable_segments(segments)[len(seen):]
            if kind == _SEGMENT_USER
        )

    # After a restart or with a partial transcript, the current tool-call /
    # assistant item bounds the new messages. Never resend earlier user turns.
    tail = []
    for item in reversed(body.get("input") or []):
        if _is_caller_message(item):
            tail.append(item)
        elif isinstance(item, dict) and item.get("type") in {
            "function_call_output", "custom_tool_call_output", *CATALOG_ITEM_TYPES,
        }:
            continue
        else:
            break
    return "\n\n".join(
        text for kind, text in _render_input_segments(list(reversed(tail)))
        if kind == _SEGMENT_USER
    )


async def _evict_live_session(session_id: str) -> None:
    entry = _live_sessions.pop(session_id, None)
    if entry is None:
        return
    if entry.unsubscribe is not None:
        try:
            entry.unsubscribe()
        except Exception:
            pass
    if entry.reaper is not None and entry.reaper is not asyncio.current_task():
        entry.reaper.cancel()
    try:
        await entry.session.disconnect()
    except Exception:
        pass


async def _reap_live_session(session_id: str, entry: _LiveSession) -> None:
    try:
        if entry.compaction_in_flight:
            try:
                await asyncio.wait_for(entry.compaction_settled.wait(), _LIVE_COMPACTION_WAIT_SECONDS)
            except TimeoutError:
                pass
        await asyncio.sleep(_LIVE_SESSION_IDLE_SECONDS)
    except asyncio.CancelledError:
        return
    if entry.in_use or _live_sessions.get(session_id) is not entry:
        return
    await _evict_live_session(session_id)


async def _release_session(
    session: Any, outcome: "TurnOutcome | None", *, completed: bool, park: bool = False,
) -> None:
    """Finish a request's use of ``session``.

    Keep successful turns, including final answers, connected for the next
    request. Disk resume is not a lossless substitute for the live reasoning
    history. ``park`` keeps an incomplete turn's session too: the caller
    interrupted it and the runtime confirmed the abort, so the session is idle
    and intact. Failed turns still disconnect; idle sessions have a time limit
    and completed idle sessions also have an LRU capacity limit.
    """
    entry = _live_sessions.get(session.session_id)
    if entry is None or entry.session is not session:
        try:
            await session.disconnect()
        except Exception:
            pass
        return
    pending = bool(completed and outcome is not None and outcome.calls)
    if (completed and entry.tool_choice == "none") or (not completed and not park):
        _invalidate_fusion_routes(session.session_id)
    if not completed and not park:
        await _evict_live_session(session.session_id)
        return
    entry.diagnostics = None
    entry.tool_choice = None
    entry.settling = None
    entry.in_use = False
    entry.pending_calls = pending
    entry.released_at = time.monotonic()
    entry.reaper = asyncio.create_task(_reap_live_session(session.session_id, entry))
    idle = sorted(
        ((key, value) for key, value in _live_sessions.items()
         if not value.in_use and not value.pending_calls and not value.compaction_in_flight),
        key=lambda pair: pair[1].released_at,
    )
    for key, candidate in idle[:max(0, len(idle) - _MAX_IDLE_SESSIONS)]:
        # An awaited disconnect can let another request claim a candidate.
        if _live_sessions.get(key) is candidate and not candidate.in_use:
            await _evict_live_session(key)


async def _evict_all_live_sessions() -> None:
    for session_id in list(_live_sessions):
        await _evict_live_session(session_id)


_SEQUENTIAL_CUTOFF = "sequential_cutoff"


def _requested_summary_delivery(body: dict) -> str | None:
    stream_options = body.get("stream_options")
    if (
        isinstance(stream_options, dict)
        and stream_options.get("reasoning_summary_delivery") == _SEQUENTIAL_CUTOFF
    ):
        return _SEQUENTIAL_CUTOFF
    return None


def _with_request_body(request: httpx.Request, content: bytes) -> httpx.Request:
    headers = [(k, v) for k, v in request.headers.multi_items() if k.lower() != "content-length"]
    return httpx.Request(
        request.method, request.url, headers=headers, content=content, extensions=request.extensions,
    )


# Copilot's runtime sends no prompt_cache_key, so every Codex conversation --
# all sharing the same instructions and tool prefix -- reaches the upstream
# cache with the same routing hint.  A per-session key keeps each
# conversation's requests on the replicas that hold its prefix.
_INJECT_PROMPT_CACHE_KEY = os.environ.get("GHCP_SDK_PROMPT_CACHE_KEY", "1") != "0"
_MAX_TRACED_MODEL_CALLS = 32

_reasoning_ledger = sdk_reasoning_ledger.ReasoningLedger(
    lambda: os.path.join(_SDK_STATE_DIR, "reasoning"),
)


def _note_model_call(session_id: str | None, record: dict) -> None:
    """Attach one runtime model call to the current request's trace.

    Calls the runtime makes between requests (background compaction, for
    one) are kept for the next request's trace.
    """
    entry = _live_sessions.get(session_id) if session_id else None
    if entry is None:
        return
    diagnostics = entry.diagnostics
    calls = diagnostics.setdefault("model_calls", []) if isinstance(diagnostics, dict) else entry.background_calls
    if len(calls) < _MAX_TRACED_MODEL_CALLS:
        calls.append(record)


def _note_usage(record: dict, usage: Any) -> None:
    if not isinstance(usage, dict):
        return
    details = usage.get("input_tokens_details")
    record["input_tokens"] = usage.get("input_tokens")
    record["cached_tokens"] = details.get("cached_tokens") if isinstance(details, dict) else None


def _note_copilot_ids(record: dict, headers: Any) -> None:
    """Copilot's ids for one model call, to find it on GitHub's side."""
    if not headers or not hasattr(headers, "get"):
        return
    lowered = {str(key).lower(): value for key, value in headers.items()}
    service_request_id = lowered.get("x-copilot-service-request-id")
    websocket_session = lowered.get("x-copilot-websocket-session-id")
    if service_request_id:
        record["service_request_id"] = str(service_request_id)
    if websocket_session:
        record["copilot_websocket_session"] = str(websocket_session)[:8]


def _event_error(event: dict) -> dict:
    """The part of an upstream error event worth tracing."""
    error = event.get("error")
    response = event.get("response")
    if not isinstance(error, dict) and isinstance(response, dict):
        error = response.get("error") or response.get("incomplete_details")
    if not isinstance(error, dict):
        return {"event": event.get("type")}
    return {key: str(error[key])[:300] for key in ("type", "code", "message", "reason") if error.get(key)}


class _SseUsageTap(httpx.AsyncByteStream):
    """Pass SSE through unchanged, recording usage and final reasoning output."""

    def __init__(
        self, stream: httpx.AsyncByteStream, record: dict,
        session_id: str | None = None, model: Any = None, before: str | None = None,
    ) -> None:
        self._stream = stream
        self._record: dict | None = record
        self._pending = b""
        self._session_id = session_id
        self._model = model
        self._before = before

    async def __aiter__(self):
        async for chunk in self._stream:
            if self._record is not None:
                self._observe(chunk)
            yield chunk

    def _observe(self, chunk: bytes) -> None:
        lines = (self._pending + chunk).split(b"\n")
        self._pending = lines.pop()
        for line in lines:
            if not line.startswith(b"data:") or b'"response.completed"' not in line:
                continue
            event = _parse_event(line[5:].decode("utf-8", "replace"))
            response = event.get("response") if event else None
            if isinstance(response, dict):
                if isinstance(response.get("model"), str):
                    self._record["response_model"] = response["model"]
                _note_usage(self._record, response.get("usage"))
                _reasoning_ledger.record_output(
                    self._session_id, self._model, self._before, response.get("output"),
                )
            self._record = None
            self._pending = b""
            return

    async def aclose(self) -> None:
        await self._stream.aclose()


async def _observe_http_response(
    response: httpx.Response, record: dict,
    session_id: str | None = None, model: Any = None, before: str | None = None,
) -> httpx.Response:
    """Trace an HTTP model call's status, error body or usage."""
    _note_copilot_ids(record, response.headers)
    if response.status_code != 200:
        if session_id:
            _invalidate_fusion_routes(session_id)
        record["status"] = response.status_code
        try:
            content = await response.aread()
            for header in ("content-encoding", "content-length", "transfer-encoding"):
                response.headers.pop(header, None)
            record["error"] = content[:300].decode("utf-8", "replace")
        except Exception:
            pass
        return response
    if (
        response.headers.get("content-encoding", "identity").lower() in {"", "identity"}
        and isinstance(response.stream, httpx.AsyncByteStream)
    ):
        response.stream = _SseUsageTap(response.stream, record, session_id, model, before)
    return response


class _UpstreamRequestHandler(CopilotRequestHandler):
    """Adjust the runtime's Copilot model calls for cache continuity.

    Restores encrypted reasoning a disk-resumed session lost (see
    sdk_reasoning_ledger) and gives each session its own prompt_cache_key.

    Also passes the caller's reasoning summary delivery on.  Codex asks for
    ``stream_options.reasoning_summary_delivery=sequential_cutoff`` so reasoning
    summaries are written while the model is still thinking.  The SDK builds
    its own model request and drops the option.  Without it Copilot sent the
    first summary about 20s into a turn instead of about 3s.
    (tools/diagnose-sdk-reasoning-stream.py).  Like Codex, add it only to HTTP
    Responses calls that request a summary, and only for sessions whose current
    caller asked for it.

    A compaction turn keeps the session's tool declarations, which sit at the
    start of the prompt: without them the summary request missed the cache for
    the whole context.  Its model calls carry ``tool_choice: "none"`` instead,
    which Copilot serves from the cached prefix.

    An HTTP call rejected with any of these changes is retried once as the
    runtime sent it, and the changes are not applied to that model (or, for
    restored reasoning, that session) again.
    """

    def __init__(self) -> None:
        self._rejected_models: set[Any] = set()
        self._cache_key_rejected_models: set[Any] = set()
        self._tool_choice_rejected_models: set[Any] = set()

    def _prepare(
        self, session_id: str | None, body: dict, transport: str, interaction: str | None = None,
    ) -> tuple[bool, dict]:
        """Adjust one Responses model call in place; return (changed, trace record)."""
        model = body.get("model")
        continued = bool(body.get("previous_response_id"))
        items = body.get("input")
        record: dict[str, Any] = {
            "transport": transport,
            "requested_model": model,
            "continuation": continued,
            "input_items": len(items) if isinstance(items, list) else None,
        }
        if interaction:
            record["interaction"] = interaction
        changed = False
        if not continued:
            # A request without previous_response_id carries the whole history.
            restored_items, restored = _reasoning_ledger.restore(session_id, model, items)
            if restored:
                body["input"] = restored_items
                record["restored_reasoning"] = restored
                changed = True
            _reasoning_ledger.record_input(session_id, model, body.get("input"))
        if isinstance(body.get("input"), list):
            record["reasoning_items"] = sum(
                1 for item in body["input"] if isinstance(item, dict) and item.get("type") == "reasoning"
            )
        if (
            _INJECT_PROMPT_CACHE_KEY
            and session_id
            and not body.get("prompt_cache_key")
            and model not in self._cache_key_rejected_models
        ):
            body["prompt_cache_key"] = session_id
            record["prompt_cache_key"] = "session"
            changed = True
        entry = _live_sessions.get(session_id) if session_id else None
        delivery = entry.summary_delivery if entry is not None else None
        reasoning = body.get("reasoning")
        if (
            transport in {"http", "websocket"}
            and delivery is not None
            and isinstance(reasoning, dict)
            and reasoning.get("summary")
            and model not in self._rejected_models
        ):
            stream_options = body.get("stream_options")
            body["stream_options"] = {
                **(stream_options if isinstance(stream_options, dict) else {}),
                "reasoning_summary_delivery": delivery,
            }
            record["summary_delivery"] = delivery
            changed = True
        tool_choice = entry.tool_choice if entry is not None else None
        if (
            tool_choice is not None
            and body.get("tools")
            and body.get("tool_choice") != tool_choice
            and model not in self._tool_choice_rejected_models
        ):
            body["tool_choice"] = tool_choice
            record["tool_choice"] = tool_choice
            changed = True
        return changed, record

    def _reject(self, session_id: str | None, model: Any, record: dict | None) -> None:
        if not record:
            return
        record["rejected"] = True
        if record.get("summary_delivery"):
            self._rejected_models.add(model)
        if record.get("prompt_cache_key"):
            self._cache_key_rejected_models.add(model)
        if record.get("tool_choice"):
            self._tool_choice_rejected_models.add(model)
        if record.get("restored_reasoning"):
            _reasoning_ledger.disable(session_id, model)
            record["restoration_disabled"] = True

    async def _send_upstream(self, request: httpx.Request) -> httpx.Response:
        return await _get_sdk_http_client().send(request, stream=True)

    async def _route_fusion_request(
        self, request: httpx.Request, ctx: Any, body: dict | None,
    ) -> httpx.Response:
        session_id = ctx.session_id
        entry = _live_sessions.get(session_id) if session_id else None
        path = request.url.path
        if (
            path not in {"/auto", "/model/fusion"}
            or body is None
            or entry is None
            or not copilot_fusion.is_fusion_model((entry.options or {}).get("model"))
            or getattr(ctx, "parent_agent_id", None)
        ):
            return await self._send_upstream(request)

        # VS Code retains its routing decision until compaction, expiry, or a
        # configuration change. Keep the native decision and billing token,
        # rather than changing the SDK session to a concrete, non-Fusion model.
        config = {k: v for k, v in body.items() if k not in {
            "prompt", "multi_turn", "hydra_rl_multi_turn",
        }}
        key = (session_id, str(request.url))
        signature = json.dumps(config, sort_keys=True)
        record = {"path": path, "cache": "miss"}
        if entry.diagnostics is not None:
            routes = entry.diagnostics.setdefault("fusion_routes", [])
            if len(routes) < _MAX_TRACED_MODEL_CALLS:
                routes.append(record)
        cached = _fusion_routes.pop(key, None)
        if (
            cached is not None and cached.config == signature
            and cached.expires_at > time.time() + _FUSION_ROUTE_REFRESH_SECONDS
        ):
            _fusion_routes[key] = cached
            record["cache"] = "hit"
            return httpx.Response(200, headers=cached.headers, content=cached.content, request=request)

        generation = entry.fusion_route_generation
        response = await self._send_upstream(request)
        if response.status_code != 200:
            return response
        content = await response.aread()
        for header in ("content-encoding", "content-length", "transfer-encoding"):
            response.headers.pop(header, None)
        try:
            payload = response.json()
        except ValueError:
            record["cache"] = "invalid_json"
            return response
        if not isinstance(payload, dict):
            record["cache"] = "invalid_response"
            return response
        selected = payload.get("selected_model")
        if (
            path == "/auto"
            and (not isinstance(selected, dict) or not isinstance(selected.get("id"), str) or not selected["id"])
        ) or (path == "/model/fusion" and not (
            isinstance(payload.get("steps"), list) and payload["steps"]
        )):
            record["cache"] = "invalid_response"
            return response
        metadata = payload.get("session") if path == "/model/fusion" else payload
        token_key = "token" if path == "/model/fusion" else "session_token"
        expires_at = metadata.get("expires_at") if isinstance(metadata, dict) else None
        token = metadata.get(token_key) if isinstance(metadata, dict) else None
        if (
            not isinstance(token, str) or not token
            or isinstance(expires_at, bool)
            or not isinstance(expires_at, (int, float)) or not math.isfinite(expires_at)
            or expires_at <= time.time() + _FUSION_ROUTE_REFRESH_SECONDS
        ):
            record["cache"] = "uncacheable"
            return response
        if _live_sessions.get(session_id) is entry and entry.fusion_route_generation == generation:
            _fusion_routes[key] = _FusionRoute(
                expires_at, signature, content, list(response.headers.multi_items()),
            )
            while len(_fusion_routes) > _MAX_FUSION_ROUTES:
                _fusion_routes.popitem(last=False)
        return response

    async def send_request(self, request: httpx.Request, ctx: Any) -> httpx.Response:
        if request.method != "POST":
            return await self._send_upstream(request)
        original = await request.aread()
        try:
            body = json.loads(original)
        except ValueError:
            body = None
        if not isinstance(body, dict) or "input" not in body:
            return await self._route_fusion_request(
                request, ctx, body if isinstance(body, dict) else None,
            )
        changed, record = self._prepare(ctx.session_id, body, "http", getattr(ctx, "interaction_type", None))
        _note_model_call(ctx.session_id, record)
        items = body.get("input")
        before = sdk_reasoning_ledger.anchor_key(items[-1]) if isinstance(items, list) and items else None
        observe_options = {"session_id": ctx.session_id, "model": body.get("model"), "before": before}
        if not changed:
            return await _observe_http_response(await self._send_upstream(request), record, **observe_options)
        response = await self._send_upstream(_with_request_body(request, json.dumps(body).encode()))
        if response.status_code not in {400, 422}:
            return await _observe_http_response(response, record, **observe_options)
        # The original 400/422 used to be closed unread. The successful retry
        # then hid both the upstream error and the cache-destroying fallback.
        record["rejected_attempt"] = {}
        await _observe_http_response(response, record["rejected_attempt"])
        await response.aclose()
        record["fallback"] = "runtime_original"
        original_items = json.loads(original).get("input")
        record["fallback_reasoning_items"] = sum(
            1 for item in original_items if isinstance(item, dict) and item.get("type") == "reasoning"
        ) if isinstance(original_items, list) else 0
        retry = await self._send_upstream(_with_request_body(request, original))
        if 200 <= retry.status_code < 300:
            self._reject(ctx.session_id, body.get("model"), record)
        return await _observe_http_response(retry, record, **observe_options)

    async def open_websocket(self, ctx: Any) -> Any:
        return _UpstreamWebSocket(ctx, self)


def _history_keys(items: list) -> list[str | None]:
    return [
        sdk_reasoning_ledger.anchor_key(item)
        for item in items
        if not (isinstance(item, dict) and item.get("type") == "reasoning")
    ]


@dataclass
class _UpstreamChain:
    """The history an upstream WebSocket's latest response continues from.

    Copilot caches a WebSocket conversation along its ``previous_response_id``
    chain.  A full-history request -- even byte-identical, even on the same
    connection -- only reuses earlier full requests, which is the first user
    message of a chained conversation.  Tracking which items the chain covers
    lets a full resend become a continuation again.
    """

    model: Any = None
    covered: list[str | None] = field(default_factory=list)
    last_response_id: str | None = None
    in_flight: bool = False

    def continuation_items(self, body: dict) -> list | None:
        """Items of a full request after the chain's history, if it extends it."""
        items = body.get("input")
        if (
            not self.last_response_id
            or self.in_flight
            or body.get("model") != self.model
            or not isinstance(items, list)
            or not self.covered
            or None in self.covered
        ):
            return None
        matched = 0
        for index, item in enumerate(items):
            if isinstance(item, dict) and item.get("type") == "reasoning":
                continue
            if matched == len(self.covered):
                return items[index:]
            if sdk_reasoning_ledger.anchor_key(item) != self.covered[matched]:
                return None
            matched += 1
        return None

    def sent(self, body: dict) -> None:
        items = body.get("input") if isinstance(body.get("input"), list) else []
        if body.get("previous_response_id"):
            self.covered = self.covered + _history_keys(items)
        else:
            self.covered = _history_keys(items)
        self.model = body.get("model")
        self.in_flight = True

    def completed(self, response: dict) -> None:
        response_id = response.get("id")
        output = response.get("output")
        self.last_response_id = response_id if isinstance(response_id, str) and response_id else None
        self.covered = self.covered + _history_keys(output if isinstance(output, list) else [])
        self.in_flight = False

    def broken(self) -> None:
        self.last_response_id = None
        self.in_flight = False


# Idle upstream WebSockets kept for the session's next runtime connection.
# A disk resume (interrupt with a pending tool call, configuration change,
# failed turn, eviction) reconnects immediately, so entries are short-lived.
_WEBSOCKET_POOL_SECONDS = float(os.environ.get("GHCP_SDK_WEBSOCKET_POOL_SECONDS", "600") or 600)
_MAX_POOLED_WEBSOCKETS = 32
@dataclass
class _PooledWebSocket:
    upstream: Any
    chain: _UpstreamChain
    # The previous handler's receive loop, cancelled when the socket was kept.
    reader: asyncio.Task | None
    pooled_at: float = field(default_factory=time.monotonic)


_websocket_pool: "OrderedDict[str, _PooledWebSocket]" = OrderedDict()
_websocket_closers: set[asyncio.Task] = set()


def _websocket_open(upstream: Any) -> bool:
    return getattr(getattr(upstream, "state", None), "name", None) == "OPEN"


def _close_websocket_later(upstream: Any) -> None:
    try:
        task = asyncio.get_running_loop().create_task(upstream.close())
    except Exception:
        return
    _websocket_closers.add(task)
    task.add_done_callback(_websocket_closers.discard)


def _pool_websocket(session_id: str, entry: _PooledWebSocket) -> None:
    previous = _websocket_pool.pop(session_id, None)
    if previous is not None:
        _close_websocket_later(previous.upstream)
    _websocket_pool[session_id] = entry
    while len(_websocket_pool) > _MAX_POOLED_WEBSOCKETS:
        _, oldest = _websocket_pool.popitem(last=False)
        _close_websocket_later(oldest.upstream)


def _take_pooled_websocket(session_id: str | None) -> _PooledWebSocket | None:
    cutoff = time.monotonic() - _WEBSOCKET_POOL_SECONDS
    for key in [key for key, entry in _websocket_pool.items() if entry.pooled_at < cutoff]:
        _close_websocket_later(_websocket_pool.pop(key).upstream)
    entry = _websocket_pool.pop(session_id, None) if session_id else None
    if entry is None:
        return None
    if not _websocket_open(entry.upstream):
        _close_websocket_later(entry.upstream)
        return None
    return entry


async def _close_websocket_pool() -> None:
    while _websocket_pool:
        _, entry = _websocket_pool.popitem()
        try:
            await entry.upstream.close()
        except Exception:
            pass


def _parse_event(text: str) -> dict | None:
    """Parse only the WebSocket events this forwarder acts on."""
    if not any(marker in text for marker in (
        "response.created", "response.completed", "response.failed", "response.incomplete", '"error"',
    )):
        return None
    try:
        event = json.loads(text)
    except ValueError:
        return None
    return event if isinstance(event, dict) else None


def _is_invalid_request(event: dict) -> bool:
    """Whether a WebSocket error rejects the request itself (not rate limits etc.)."""
    error = event.get("error")
    if not isinstance(error, dict) and isinstance(event.get("response"), dict):
        error = event["response"].get("error")
    if not isinstance(error, dict):
        return False
    return any("invalid" in str(error.get(key) or "") for key in ("type", "code"))


class _UpstreamWebSocket(CopilotWebSocketForwarder):
    """One runtime model WebSocket (Sol) with cache continuity.

    Requests chain ``previous_response_id`` and carry only new items, so the
    session's reasoning is recorded from each completed response.  When the
    runtime drops the connection with no response in flight, the upstream
    connection is kept for the session's next runtime connection; the full
    history that connection opens with is sent as a continuation of the kept
    chain.  If the upstream rejects that continuation before starting a
    response, the full request goes out instead.
    """

    def __init__(self, context: Any, owner: _UpstreamRequestHandler) -> None:
        super().__init__(context)
        self._owner = owner
        self._chain = _UpstreamChain()
        self._last_input_key: str | None = None
        self._record: dict | None = None
        self._changed = False
        self._fallback: tuple[str, dict] | None = None
        self._pooled_socket = False

    async def open(self) -> None:
        pooled = _take_pooled_websocket(self.context.session_id)
        if pooled is None:
            await super().open()
            return
        if pooled.reader is not None and not pooled.reader.done():
            # A websocket allows one reader; let the old loop finish cancelling.
            await asyncio.wait({pooled.reader}, timeout=1.0)
        self._upstream, self._chain = pooled.upstream, pooled.chain
        self._pooled_socket = True
        self._receive_task = asyncio.create_task(self._receive_loop())

    def _keep_for_reuse(self) -> None:
        upstream = self._upstream
        session_id = self.context.session_id
        if (
            upstream is None
            or not session_id
            or self._chain.in_flight
            or not self._chain.last_response_id
            or not _websocket_open(upstream)
        ):
            return
        reader = self._receive_task
        if reader is asyncio.current_task():
            reader = None
        elif reader is not None:
            reader.cancel()
        self._upstream = None
        _pool_websocket(session_id, _PooledWebSocket(upstream, self._chain, reader))

    async def close(self, status: Any = None) -> None:
        self._keep_for_reuse()
        await super().close(status)

    async def aclose(self) -> None:
        self._keep_for_reuse()
        await super().aclose()

    async def send_request_message(self, data: str | bytes) -> None:
        try:
            message = json.loads(data)
        except (TypeError, ValueError):
            message = None
        body = None
        if isinstance(message, dict) and message.get("type") == "response.create":
            body = message["response"] if isinstance(message.get("response"), dict) else message
        if isinstance(body, dict) and isinstance(body.get("input"), list):
            session_id = self.context.session_id
            self._changed, self._record = self._owner._prepare(
                session_id, body, "websocket", getattr(self.context, "interaction_type", None),
            )
            # Which runtime connection carried the call, and whether its
            # upstream socket was kept from an earlier connection.
            self._record["connection"] = str(getattr(self.context, "request_id", "") or "")[:8] or None
            if self._pooled_socket:
                self._record["pooled_socket"] = True
            _note_model_call(session_id, self._record)
            items = body["input"]
            self._last_input_key = sdk_reasoning_ledger.anchor_key(items[-1]) if items else None
            self._fallback = None
            tail = None if body.get("previous_response_id") else self._chain.continuation_items(body)
            if tail:
                self._fallback = (json.dumps(message), copy.deepcopy(body))
                body["previous_response_id"] = self._chain.last_response_id
                body["input"] = tail
                self._record.update(continuation=True, resumed_chain_items=len(tail))
                self._changed = True
            self._chain.sent(body)
            if self._changed:
                data = json.dumps(message)
        await super().send_request_message(data)

    async def send_response_message(self, data: str | bytes) -> None:
        text = data.decode("utf-8", "replace") if isinstance(data, bytes) else data
        event = _parse_event(text) if isinstance(text, str) else None
        kind = event.get("type") if event is not None else None
        if kind == "response.created":
            self._fallback = None
        elif kind in {"error", "response.failed"} and self._fallback is not None and self._upstream is not None:
            # The kept chain was not continuable; the runtime never saw it.
            full, body = self._fallback
            self._fallback = None
            if self._record is not None:
                self._record["resumed_chain_rejected"] = True
                self._record["resumed_chain_error"] = _event_error(event)
            self._chain.broken()
            self._chain.sent(body)
            await self._upstream.send(full)
            return
        elif kind == "response.completed":
            self._observe_completed(event)
        elif kind in {"error", "response.failed", "response.incomplete"}:
            if self._record is not None:
                self._record["error"] = _event_error(event)
                _note_copilot_ids(self._record, event.get("headers"))
            self._chain.broken()
            if self._changed and _is_invalid_request(event):
                # A WebSocket rejection cannot be retried here; stop applying
                # the changes so the runtime's own retry goes out unmodified.
                self._owner._reject(self.context.session_id, self._chain.model, self._record)
        await super().send_response_message(data)

    def _observe_completed(self, event: dict) -> None:
        response = event.get("response")
        if not isinstance(response, dict):
            return
        self._chain.completed(response)
        _reasoning_ledger.record_output(
            self.context.session_id, self._chain.model, self._last_input_key, response.get("output"),
        )
        if self._record is not None:
            if isinstance(response.get("model"), str):
                self._record["response_model"] = response["model"]
            _note_usage(self._record, response.get("usage"))
            _note_copilot_ids(self._record, event.get("headers"))
        self._record = None


def _request_handler_options() -> dict[str, Any]:
    # A request handler routes every runtime model call through Python,
    # including WebSocket connections, which the SDK forwards with the optional
    # ``websockets`` package.  Without it, keep the runtime's own transport
    # rather than risk breaking WebSocket model calls.
    if os.environ.get("GHCP_SDK_REQUEST_HANDLER", "1") == "0":
        return {}
    if importlib.util.find_spec("websockets") is None:
        return {}
    return {"request_handler": _UpstreamRequestHandler()}


async def _open_session(body: dict, registration: ToolRegistration, *, diagnostics: dict | None = None):
    CodexSdkAdapter.validate_new_agent_message(body.get("input"))
    continuation = resolve_tool_continuation(body.get("input"))
    client = await _get_client()
    await _validate_requested_model(body, client)
    reasoning_effort = await _reasoning_effort_for_client(body, client)
    options = _session_options(body, registration, reasoning_effort=reasoning_effort)
    segments = _render_input_segments(body.get("input"))
    fingerprints = _segment_fingerprints(segments)
    context_edited = False
    edited_results: list[PendingToolResult] = []
    input_items = body.get("input")
    # Results-only deltas do not claim to replace history. Full transcripts
    # (including Freehand's mid-turn edits) also carry the assistant tool call.
    result_delta = (isinstance(input_items, list) and bool(input_items)
                    and isinstance(input_items[0], dict)
                    and input_items[0].get("type") in {"function_call_output", "custom_tool_call_output"})
    if continuation is not None and not result_delta and not body.get("previous_response_id"):
        session_id, _ = continuation
        seen = _session_input_fingerprints(body, session_id)
        if seen and fingerprints[:len(seen)] != seen:
            # Tool IDs identify pending work, not permission to ignore transcript edits.
            # The SDK cannot replace its history while delivering a pending result;
            # seed a new session from the edited transcript (including that result).
            context_edited = True
            edited_results = continuation[1]
            continuation = None
            await _evict_live_session(session_id)
    if diagnostics is not None:
        diagnostics.update({
            "operation": "create",
            "input_segments": len(fingerprints),
            "tool_continuation": continuation is not None,
        })
    if continuation is None:
        alias = _session_alias(body)

        # Resuming lets the SDK keep owning the history.  Replaying the whole
        # transcript into a fresh session instead costs the caller its entire
        # context window before the agent does any work, which is why long
        # conversations used to stall out early.
        session = None
        prompt = None
        prompt_attachments: list[dict] = []
        if alias and not context_edited:
            known = _session_for_alias(alias)
            if known is not None:
                known_session_id, seen = known
                new_text = _resume_delta(segments, fingerprints, seen)
                if not new_text:
                    new_text = _compaction_resume_delta(segments, fingerprints, seen)
                if new_text:
                    session = await _reuse_live_session(
                        known_session_id, allow_pending=False, options=options,
                        diagnostics=diagnostics,
                    )
                    if session is None and _owns_session(known_session_id):
                        try:
                            session = await client.resume_session(
                                known_session_id,
                                continue_pending_work=False,
                                **options,
                            )
                            if diagnostics is not None:
                                diagnostics["operation"] = "resume_disk"
                        except Exception:
                            # The SDK discarded the session; fall through to a
                            # fresh one carrying the full transcript.
                            session = None
                    if session is not None:
                        latest = _session_for_alias(alias)
                        if latest is None or latest[0] != known_session_id:
                            new_text = []
                        else:
                            new_text = _resume_delta(segments, fingerprints, latest[1])
                            if not new_text:
                                new_text = _compaction_resume_delta(segments, fingerprints, latest[1])
                        if not new_text:
                            try:
                                await asyncio.wait_for(
                                    _release_session(session, None, completed=False, park=True),
                                    timeout=_STREAM_FAILURE_CLEANUP_TIMEOUT_SECONDS,
                                )
                            except TimeoutError:
                                print(
                                    "copilot_sdk_upstream: timed out releasing an unused resumed session",
                                    flush=True,
                                )
                            session = None
                        else:
                            prompt = "\n\n".join(new_text)
                            prompt_attachments = _attachments_for_prompt(body.get("input"), new_text)
        if session is None:
            session = await client.create_session(**options)
            prompt = "\n\n".join(text for _, text in segments)
            prompt_attachments = _attachments_for_prompt(
                body.get("input"), [text for _, text in segments]
            )
            prompt_attachments.extend(
                attachment for result in edited_results for attachment in result.image_attachments()
            )
            if diagnostics is not None:
                diagnostics["operation"] = "create_after_context_edit" if context_edited else "create"

        await _track_live_session(session, options=options, fingerprints=fingerprints)
        _remember_session(session.session_id)
        _pending_alias_watermark[session.session_id] = (alias, fingerprints)

        async def dispatch() -> None:
            if not prompt:
                raise ValueError("input must contain at least one text message")
            if prompt_attachments:
                await session.send(prompt, attachments=prompt_attachments)
            else:
                await session.send(prompt)

        return session, dispatch

    session_id, results = continuation
    # Read the old watermark before reconfiguration can evict the live entry.
    steering_prompt = _continuation_prompt(body, session_id, segments, fingerprints)
    pending_work = True
    session = await _reuse_live_session(session_id, allow_pending=True, options=options, diagnostics=diagnostics)
    if session is None and _owns_session(session_id):
        try:
            session = await client.resume_session(
                session_id,
                continue_pending_work=True,
                **options,
            )
            if diagnostics is not None:
                diagnostics["operation"] = "resume_disk"
        except Exception:
            pending_work = False
            try:
                session = await client.resume_session(
                    session_id,
                    continue_pending_work=False,
                    **options,
                )
                if diagnostics is not None:
                    diagnostics["operation"] = "resume_disk_without_pending_work"
            except Exception:
                session = None

    if session is None:
        # If the SDK session could not be resumed (e.g. proxy was reset and session
        # was pruned or state file lost), fall back to creating a fresh session
        # carrying the transcript up to and including the tool output.
        session = await client.create_session(**options)
        if diagnostics is not None:
            diagnostics["operation"] = "create_after_lost_continuation"
        prompt = "\n\n".join(text for _, text in segments)
        prompt_attachments = _attachments_for_prompt(
            body.get("input"), [text for _, text in segments]
        )
        prompt_attachments.extend(
            attachment for result in results for attachment in result.image_attachments()
        )
        await _track_live_session(session, options=options, fingerprints=fingerprints)
        _remember_session(session.session_id)
        alias = _session_alias(body)
        _pending_alias_watermark[session.session_id] = (alias, fingerprints)

        async def dispatch_fresh() -> None:
            if not prompt:
                raise ValueError("input must contain at least one text message")
            if prompt_attachments:
                await session.send(prompt, attachments=prompt_attachments)
            else:
                await session.send(prompt)

        return session, dispatch_fresh

    watermark = fingerprints
    if result_delta or body.get("previous_response_id"):
        watermark = _session_input_fingerprints(body, session_id) or fingerprints
    await _track_live_session(session, options=options, fingerprints=watermark)
    _remember_session(session.session_id)
    alias = _session_alias(body)
    _pending_alias_watermark[session.session_id] = (alias, watermark)

    async def dispatch() -> None:
        if steering_prompt and pending_work:
            # Enqueue would wait for the agent to finish. Immediate steering
            # must precede the result that releases its next model call.
            steering_attachments = _attachments_for_prompt(
                body.get("input"), [steering_prompt]
            )
            if steering_attachments:
                await session.send(
                    steering_prompt,
                    mode="immediate",
                    attachments=steering_attachments,
                )
            else:
                await session.send(steering_prompt, mode="immediate")
        failed = not pending_work
        for result in results if pending_work else []:
            try:
                res = await session.rpc.tools.handle_pending_tool_call(
                    HandlePendingToolCallRequest(
                        request_id=result.request_id,
                        result=(
                            ExternalToolTextResultForLlm.from_dict(result.sdk_payload())
                            if ExternalToolTextResultForLlm is not None
                            else result.output
                        ),
                    )
                )
                if res is not None and getattr(res, "success", None) is False:
                    failed = True
                    break
            except Exception:
                failed = True
                break

        if failed:
            # The pending tool call was lost (e.g. proxy or Copilot SDK daemon was reset
            # while the tool was running). The CLI discarded the in-memory pending
            # work and will never emit turn events on its own. Deliver the tool
            # results as a prompt so the model continues rather than leaving Codex
            # stuck on "reconnecting".
            tool_texts = []
            for result in results:
                name = result.tool_name
                if result.namespace:
                    name = f"{result.namespace}.{name}"
                prefix = f"Tool result for {name}: " if name else "Tool result: "
                tool_texts.append(f"{prefix}{result.output}")
            fallback_prompt = "\n\n".join(tool_texts) or "Tool execution completed."
            if steering_prompt and not pending_work:
                fallback_prompt = f"{steering_prompt}\n\n{fallback_prompt}"
            attachments = [attachment for result in results for attachment in result.image_attachments()]
            if steering_prompt and not pending_work:
                attachments.extend(_attachments_for_prompt(body.get("input"), [steering_prompt]))
            if attachments:
                await session.send(fallback_prompt, attachments=attachments)
            else:
                await session.send(fallback_prompt)

    return session, dispatch


@dataclass
class TurnOutcome:
    text: str = ""
    reasoning: str = ""
    # ``assistant.intent`` is Copilot's short current-activity update.  It is
    # distinct from ``assistant.reasoning_delta`` and must remain in the
    # Responses reasoning summary instead of being appended to the live
    # reasoning-text channel.
    intent: str = ""
    reasoning_id: str = field(default_factory=lambda: _new_id("rs"))
    message_id: str = field(default_factory=lambda: _new_id("msg"))
    # Responses message phase.  Text sent beside tool calls is a commentary
    # progress update; the app shows it between tool calls instead of treating
    # it as the turn's final answer.
    phase: str | None = None
    calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    # Two independent usage sources; ``_finalize_usage`` picks between them.
    shutdown_usage: dict[str, int] = field(default_factory=dict)
    event_usage: dict[str, int] = field(default_factory=dict)
    # Context occupancy is one main-agent call, not the turn's billable sum.
    last_call_usage: dict[str, int] = field(default_factory=dict)
    # The SDK may choose a different model from the requested session model.
    # Use main-agent response metadata, never the request label, for billing.
    model: str | None = None


def _event_name(event: Any) -> str:
    value = getattr(event, "type", "")
    return getattr(value, "value", value) or ""


def _is_subagent_message_event(event: Any, data: Any) -> bool:
    """Return whether an assistant message belongs to a sub-agent.

    Older SDKs marked sub-agent message deltas with
    ``parent_tool_call_id`` on the payload.  Current SDKs mark the same
    streaming events on the ``SessionEvent.agent_id`` envelope instead.
    Treat either form as internal thought text rather than final output.
    """
    if getattr(data, "parent_tool_call_id", None):
        return True
    agent_id = getattr(event, "agent_id", None)
    return isinstance(agent_id, str) and bool(agent_id.strip())


def _assistant_message_reasoning_text(data: Any) -> str:
    """Extract terminal reasoning text carried on ``assistant.message``."""
    value = getattr(data, "reasoning_text", None)
    return value if isinstance(value, str) else ""


def _reasoning_snapshot_tail(snapshot: str, streamed: str) -> str:
    """Return the part of a complete SDK snapshot not already streamed."""
    if isinstance(snapshot, str) and snapshot.startswith(streamed):
        return snapshot[len(streamed):]
    return ""


def _usage_from_event(data: Any) -> dict[str, int]:
    # ``input_tokens`` from AssistantUsageData is the *total* input (fresh +
    # cached).  Keep that raw figure for the Responses API breakdown, but use
    # the fresh portion only for the displayed total, matching the REST path.
    input_tokens = int(getattr(data, "input_tokens", 0) or 0)
    output_tokens = int(getattr(data, "output_tokens", 0) or 0)
    cached_tokens = int(getattr(data, "cache_read_tokens", 0) or 0)
    cache_write_tokens = int(getattr(data, "cache_write_tokens", 0) or 0)
    reasoning_tokens = int(getattr(data, "reasoning_tokens", 0) or 0)
    # Cache creation is still fresh input.  Only a cache *read* was supplied
    # from prior context, so fresh input is total input minus cache reads.
    fresh = max(0, input_tokens - cached_tokens)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": fresh + output_tokens,
        "cached_input_tokens": cached_tokens,
        "cache_creation_input_tokens": cache_write_tokens,
        "fresh_input_tokens": fresh,
        "pricing_fresh_input_tokens": fresh,
        "pricing_cached_input_tokens": cached_tokens,
        "pricing_cache_creation_input_tokens": cache_write_tokens,
        "reasoning_output_tokens": reasoning_tokens,
    }


def _token_count(entry: Any) -> int:
    if entry is None:
        return 0
    value = getattr(entry, "token_count", None)
    if value is None and isinstance(entry, dict):
        value = entry.get("tokenCount")
    return int(value or 0)


def _extract_shutdown_usage(data: Any) -> dict[str, int]:
    """Extract cumulative token counts from SessionShutdownData or equivalent dict."""
    total_inp = 0
    cread = 0
    cwrite = 0
    out = 0
    reas = 0

    mm = getattr(data, "model_metrics", None) or (data.get("modelMetrics") if isinstance(data, dict) else None)
    if isinstance(mm, dict):
        for m_val in mm.values():
            u = getattr(m_val, "usage", None) or (m_val.get("usage") if isinstance(m_val, dict) else None)
            if u is None:
                continue
            inp_val = getattr(u, "input_tokens", None) if hasattr(u, "input_tokens") else (u.get("inputTokens") if isinstance(u, dict) else 0)
            read_val = getattr(u, "cache_read_tokens", None) if hasattr(u, "cache_read_tokens") else (u.get("cacheReadTokens") if isinstance(u, dict) else 0)
            write_val = getattr(u, "cache_write_tokens", None) if hasattr(u, "cache_write_tokens") else (u.get("cacheWriteTokens") if isinstance(u, dict) else 0)
            out_val = getattr(u, "output_tokens", None) if hasattr(u, "output_tokens") else (u.get("outputTokens") if isinstance(u, dict) else 0)
            reas_val = getattr(u, "reasoning_tokens", None) if hasattr(u, "reasoning_tokens") else (u.get("reasoningTokens") if isinstance(u, dict) else 0)
            total_inp += int(inp_val or 0)
            cread += int(read_val or 0)
            cwrite += int(write_val or 0)
            out += int(out_val or 0)
            reas += int(reas_val or 0)

    # ``tokenDetails`` is the session-wide superset: it also covers API calls
    # that never land in ``modelMetrics`` (observed ~11% higher on long
    # sessions), so it wins whenever it reports anything.  Reasoning tokens
    # only ever appear under ``modelMetrics``.
    td = getattr(data, "token_details", None) or (data.get("tokenDetails") if isinstance(data, dict) else None)
    if isinstance(td, dict):
        fresh_tok = _token_count(td.get("input"))
        read_tok = _token_count(td.get("cache_read"))
        write_tok = _token_count(td.get("cache_write"))
        out_tok = _token_count(td.get("output"))
        if fresh_tok or read_tok or write_tok or out_tok:
            # ``tokenDetails.input`` is the uncached remainder, so the total
            # input is the sum of all three buckets.  This matches
            # ``modelMetrics.inputTokens`` on the same event.
            total_inp = fresh_tok + read_tok + write_tok
            cread = read_tok
            cwrite = write_tok
            out = out_tok

    # ``cache_write`` is an independently billed subset of fresh input, not
    # previously cached context.  Do not subtract it from fresh input.
    fresh = max(0, total_inp - cread)

    return {
        "input_tokens": total_inp,
        "cached_input_tokens": cread,
        "cache_creation_input_tokens": cwrite,
        "fresh_input_tokens": fresh,
        "pricing_fresh_input_tokens": fresh,
        "pricing_cached_input_tokens": cread,
        "pricing_cache_creation_input_tokens": cwrite,
        "output_tokens": out,
        "reasoning_output_tokens": reas,
        "total_tokens": fresh + out,
    }


def _usage_delta(current: dict[str, int], previous: dict[str, int] | None) -> dict[str, int]:
    """Compute per-turn token usage delta from cumulative session totals."""
    if previous is None:
        return dict(current)
    inp = max(0, current["input_tokens"] - previous.get("input_tokens", 0))
    out = max(0, current["output_tokens"] - previous.get("output_tokens", 0))
    cread = max(0, current["cached_input_tokens"] - previous.get("cached_input_tokens", 0))
    cwrite = max(0, current["cache_creation_input_tokens"] - previous.get("cache_creation_input_tokens", 0))
    reas = max(0, current["reasoning_output_tokens"] - previous.get("reasoning_output_tokens", 0))
    fresh = max(0, inp - cread)
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "cached_input_tokens": cread,
        "cache_creation_input_tokens": cwrite,
        "fresh_input_tokens": fresh,
        "pricing_fresh_input_tokens": fresh,
        "pricing_cached_input_tokens": cread,
        "pricing_cache_creation_input_tokens": cwrite,
        "reasoning_output_tokens": reas,
        "total_tokens": fresh + out,
    }


def _add_usage(total: dict[str, int], usage: dict[str, int]) -> None:
    """Accumulate usage from one SDK API call into the current turn.

    A Copilot turn can contain several model calls (for example, a tool call
    followed by the final answer).  ``assistant.usage`` is emitted per call,
    so replacing the previous record loses all but the last call.
    """
    for key in _USAGE_KEYS:
        total[key] = total.get(key, 0) + max(0, int(usage.get(key, 0) or 0))
    total["total_tokens"] = total.get("fresh_input_tokens", 0) + total.get("output_tokens", 0)


def _record_event_usage(outcome: "TurnOutcome", event: Any) -> None:
    usage = _usage_from_event(event.data)
    _add_usage(outcome.event_usage, usage)
    if not _is_subagent_message_event(event, event.data):
        _record_response_model(outcome, event.data)
        outcome.last_call_usage = usage


_USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "cached_input_tokens",
    "cache_creation_input_tokens",
    "fresh_input_tokens",
    "pricing_fresh_input_tokens",
    "pricing_cached_input_tokens",
    "pricing_cache_creation_input_tokens",
    "reasoning_output_tokens",
)


def _read_shutdown_baselines_unlocked() -> dict[str, dict[str, int]]:
    payload = _read_json_state(_state_path(_SESSION_USAGE_NAME))
    if not isinstance(payload, dict):
        return {}
    baselines: dict[str, dict[str, int]] = {}
    for session_id, usage in payload.items():
        if not isinstance(session_id, str) or not isinstance(usage, dict):
            continue
        baselines[session_id] = {
            key: int(usage.get(key) or 0) for key in _USAGE_KEYS + ("total_tokens",)
        }
    return baselines


def _shutdown_baseline(session_id: str) -> dict[str, int] | None:
    """Cumulative session usage as of the previous turn, or None if unseen.

    This has to survive a proxy restart: SDK sessions outlive the process
    now, and ``session.shutdown`` reports session-cumulative totals.  Losing
    the baseline would bill an entire multi-million-token session against
    whichever single request happened to come first after the restart.
    """
    with _SESSION_LEDGER_LOCK:
        return _read_shutdown_baselines_unlocked().get(session_id)


def _store_shutdown_baseline(session_id: str, usage: dict[str, int]) -> None:
    with _SESSION_LEDGER_LOCK:
        baselines = _read_shutdown_baselines_unlocked()
        baselines[session_id] = dict(usage)
        try:
            _write_json_state(_state_path(_SESSION_USAGE_NAME), baselines, "proxy-session-usage-")
        except OSError:
            pass


def _forget_shutdown_baselines(session_ids: set[str]) -> None:
    if not session_ids:
        return
    with _SESSION_LEDGER_LOCK:
        baselines = _read_shutdown_baselines_unlocked()
        remaining = {k: v for k, v in baselines.items() if k not in session_ids}
        if len(remaining) != len(baselines):
            try:
                _write_json_state(_state_path(_SESSION_USAGE_NAME), remaining, "proxy-session-usage-")
            except OSError:
                pass


def _record_shutdown_usage(outcome: "TurnOutcome", session_id: str, data: Any) -> None:
    current = _extract_shutdown_usage(data)
    outcome.shutdown_usage = _usage_delta(current, _shutdown_baseline(session_id))
    _store_shutdown_baseline(session_id, current)


def _format_client_usage(usage: dict[str, int] | None) -> dict[str, Any]:
    """Format token usage for OpenAI Responses API clients such as Codex.

    Responses API requires nested ``input_tokens_details.cached_tokens`` and
    ``output_tokens_details.reasoning_tokens`` so clients correctly recognize
    cached input and reasoning token breakdowns.
    """
    if not isinstance(usage, dict) or not usage:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    cached_tokens = int(
        usage.get("cached_input_tokens")
        or (
            usage.get("input_tokens_details", {}).get("cached_tokens")
            if isinstance(usage.get("input_tokens_details"), dict)
            else 0
        )
        or 0
    )
    cache_creation_tokens = int(
        usage.get("cache_creation_input_tokens")
        or (
            usage.get("input_tokens_details", {}).get("cache_creation_input_tokens")
            if isinstance(usage.get("input_tokens_details"), dict)
            else 0
        )
        or 0
    )
    reasoning_tokens = int(
        usage.get("reasoning_output_tokens")
        or (
            usage.get("output_tokens_details", {}).get("reasoning_tokens")
            if isinstance(usage.get("output_tokens_details"), dict)
            else 0
        )
        or 0
    )
    # Responses API ``total_tokens`` is the gross request total.  Cached input
    # remains part of the model's context window even though it is priced at a
    # different rate.  Replacing it with fresh input made a 60k-token request
    # look like a ~1k-token request to clients such as Codex and Excel.
    total_tokens = max(0, input_tokens) + max(0, output_tokens)

    input_details: dict[str, int] = {"cached_tokens": cached_tokens}
    if cache_creation_tokens:
        input_details["cache_creation_input_tokens"] = cache_creation_tokens

    output_details: dict[str, int] = {"reasoning_tokens": reasoning_tokens}

    result = dict(usage)
    result.update({
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "input_tokens_details": input_details,
        "output_tokens_details": output_details,
    })
    return result


def _finalize_usage(outcome: "TurnOutcome") -> None:
    """Pick the authoritative billable totals, separate from client context usage.

    ``session.shutdown`` carries session-cumulative totals and lands at the
    end of a turn, while ``assistant.usage`` fires per model API call during
    it.  They describe the same tokens, so exactly one must win -- these used
    to be sibling ``elif`` branches assigning the same field, and whichever
    arrived last silently erased the other.
    """
    raw = outcome.shutdown_usage or outcome.event_usage
    outcome.usage = _format_client_usage(raw) if raw else {}



def _tool_call(data: Any, registration: ToolRegistration) -> ToolCall:
    return registration.adapter.tool_call(data)


def _event_queue(session: Any) -> tuple[asyncio.Queue, Callable[[], None]]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def handler(event: Any) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    return queue, session.on(handler)


_ABORT_SETTLE_SECONDS = 5.0
_ABORT_REQUEST_TIMEOUT_SECONDS = 5.0
_FAILED_SESSION_DELETE_TIMEOUT_SECONDS = 2.0


async def _abort_and_settle(session: Any, queue: asyncio.Queue) -> bool:
    """Abort the running turn; return True once the runtime reports idle.

    Only a settled session can be parked for the next request: a late
    ``session.idle`` from the aborted turn would end the next turn early.
    """
    await asyncio.wait_for(session.abort(), timeout=_ABORT_REQUEST_TIMEOUT_SECONDS)
    deadline = time.monotonic() + _ABORT_SETTLE_SECONDS
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            event = await asyncio.wait_for(queue.get(), remaining)
        except TimeoutError:
            return False
        data = getattr(event, "data", None)
        if (SessionIdleData is not None and isinstance(data, SessionIdleData)) or _event_name(event) == "session.idle":
            return True
    return False


# Interrupted or failed turns still settling; referenced so they are not collected.
_interrupted_turns: set[asyncio.Task] = set()


def _settle_interrupted_turn(
    session: Any,
    queue: asyncio.Queue,
    unsubscribe: Callable[[], None],
    *,
    parkable: bool,
    diagnostics: dict | None = None,
) -> asyncio.Task:
    """Abort a turn, reusing its session only after the runtime confirms idle.

    Starlette cancels a streaming response through an anyio cancel scope,
    which cancels every later await in the generator too: a settle awaited
    there never finished, so every interrupt evicted the live session and the
    next request resumed it from disk.  This task runs outside that scope.
    It owns ``queue`` and ``unsubscribe``; ``_reuse_live_session`` waits for it.
    """

    async def settle() -> None:
        settled = False
        recovery_error: Exception | None = None
        try:
            if parkable:
                settled = await _abort_and_settle(session, queue)
            else:
                await asyncio.wait_for(
                    session.abort(), timeout=_ABORT_REQUEST_TIMEOUT_SECONDS
                )
        except TimeoutError:
            recovery_error = TimeoutError(
                f"Timed out waiting for Copilot SDK session.abort after "
                f"{_ABORT_REQUEST_TIMEOUT_SECONDS}s"
            )
            settled = False
        except Exception as exc:
            recovery_error = exc
            settled = False
        finally:
            unsubscribe()

        if settled:
            try:
                _remember_session(session.session_id)
            except OSError as exc:
                recovery_error = exc
                settled = False

        if parkable and not settled and recovery_error is None:
            recovery_error = TimeoutError(
                f"Copilot SDK session did not become idle within {_ABORT_SETTLE_SECONDS}s after abort"
            )

        if settled:
            _commit_alias_watermark(session.session_id, success=True)
            try:
                await asyncio.wait_for(
                    _release_session(session, None, completed=False, park=True),
                    timeout=_STREAM_FAILURE_CLEANUP_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                entry = _live_sessions.get(session.session_id)
                settled = bool(
                    entry is not None
                    and entry.session is session
                    and not entry.in_use
                )
            except Exception as exc:
                recovery_error = exc
                settled = False

        if settled:
            if diagnostics is not None:
                diagnostics["session_recovery"] = "aborted_and_reused"
            return

        _commit_alias_watermark(session.session_id, success=False)
        tracking_errors = _forget_session_tracking(session.session_id)
        if diagnostics is not None:
            diagnostics["session_recovery"] = "session_retired"
            if recovery_error is not None:
                diagnostics["session_recovery_error"] = str(recovery_error)[:500]
            if tracking_errors:
                diagnostics["session_tracking_cleanup_errors"] = tracking_errors
        if recovery_error is not None:
            print(
                f"copilot_sdk_upstream: retiring SDK session after failed abort/settle "
                f"({type(recovery_error).__name__}: {recovery_error})",
                flush=True,
            )
        if tracking_errors:
            print(
                "copilot_sdk_upstream: failed to clear retired SDK session metadata: "
                + "; ".join(tracking_errors),
                flush=True,
            )

        try:
            await asyncio.wait_for(
                _release_session(session, None, completed=False),
                timeout=_STREAM_FAILURE_CLEANUP_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            print(
                "copilot_sdk_upstream: timed out disconnecting a retired SDK session",
                flush=True,
            )
        except Exception as exc:
            if diagnostics is not None:
                diagnostics["session_disconnect_error"] = str(exc)[:500]
            print(
                f"copilot_sdk_upstream: failed to disconnect retired SDK session: {exc}",
                flush=True,
            )

        client = _client
        if client is not None:
            try:
                await asyncio.wait_for(
                    client.delete_session(session.session_id),
                    timeout=_FAILED_SESSION_DELETE_TIMEOUT_SECONDS,
                )
            except TimeoutError as exc:
                if diagnostics is not None:
                    diagnostics["session_delete_error"] = str(exc)[:500]
                print(
                    "copilot_sdk_upstream: timed out deleting a retired SDK session",
                    flush=True,
                )
            except Exception as exc:
                if diagnostics is not None:
                    diagnostics["session_delete_error"] = str(exc)[:500]
                print(
                    f"copilot_sdk_upstream: failed to delete retired SDK session: {exc}",
                    flush=True,
                )

    task = asyncio.get_running_loop().create_task(settle())
    _interrupted_turns.add(task)
    task.add_done_callback(_interrupted_turns.discard)
    entry = _live_sessions.get(session.session_id)
    if entry is not None and entry.session is session:
        entry.settling = task
    return task


def _raise_dispatch_error_if_done(dispatch_task: asyncio.Task) -> None:
    if not dispatch_task.done():
        return
    if dispatch_task.cancelled():
        raise RuntimeError("Copilot SDK request dispatch was cancelled")
    error = dispatch_task.exception()
    if error is not None:
        raise error


async def _wait_for_outcome(
    session: Any,
    dispatch: Callable[[], Awaitable[None]],
    registration: ToolRegistration,
) -> TurnOutcome:
    queue, unsubscribe = _event_queue(session)
    outcome = TurnOutcome()
    saw_delta = False
    saw_reasoning_delta = False
    dispatch_task = asyncio.create_task(dispatch())
    try:
        # ``send`` is asynchronous and may fail before the SDK emits any
        # event.  Give it one scheduling turn so invalid input/auth failures
        # are surfaced immediately instead of waiting for the full turn
        # timeout.
        await asyncio.sleep(0)
        _raise_dispatch_error_if_done(dispatch_task)
        start_wait_time = time.time()
        while True:
            timeout = _PARALLEL_TOOL_SETTLE_SECONDS if outcome.calls else min(15.0, _TURN_TIMEOUT_SECONDS)
            try:
                event = await asyncio.wait_for(queue.get(), timeout=timeout)
                start_wait_time = time.time()
            except TimeoutError:
                _raise_dispatch_error_if_done(dispatch_task)
                if outcome.calls:
                    _finalize_usage(outcome)
                    return outcome
                if (time.time() - start_wait_time) >= _TURN_TIMEOUT_SECONDS:
                    raise TimeoutError(f"Timed out waiting for the Copilot SDK turn after {_TURN_TIMEOUT_SECONDS}s")
                continue
            data = getattr(event, "data", None)
            if isinstance(data, AssistantMessageDeltaData):
                if _is_subagent_message_event(event, data):
                    outcome.reasoning += data.delta_content
                    saw_reasoning_delta = True
                else:
                    outcome.text += data.delta_content
                    saw_delta = True
            elif isinstance(data, AssistantReasoningDeltaData):
                outcome.reasoning += data.delta_content
                saw_reasoning_delta = True
            elif isinstance(data, AssistantReasoningData):
                tail = _reasoning_snapshot_tail(data.content, outcome.reasoning)
                if tail:
                    outcome.reasoning += tail
            elif isinstance(data, AssistantIntentData):
                if data.intent:
                    intent = data.intent.strip()
                    if intent and intent not in outcome.intent.split("\n\n"):
                        outcome.intent += ("\n\n" if outcome.intent else "") + (
                            intent if intent.startswith(("**", "#")) else f"**{intent}**"
                        )
            elif isinstance(data, AssistantMessageData):
                message_reasoning = _assistant_message_reasoning_text(data)
                if not _is_subagent_message_event(event, data):
                    _record_message_metadata(outcome, data)
                if _is_subagent_message_event(event, data):
                    if not saw_reasoning_delta and (message_reasoning or data.content):
                        outcome.reasoning = message_reasoning or data.content
                else:
                    tail = _reasoning_snapshot_tail(message_reasoning, outcome.reasoning)
                    if tail:
                        outcome.reasoning += tail
                    if not saw_delta:
                        outcome.text = data.content or outcome.text
            elif (
                (SessionShutdownData is not None and isinstance(data, SessionShutdownData))
                or _event_name(event) == "session.shutdown"
            ):
                _record_shutdown_usage(outcome, session.session_id, data)
                if outcome.calls:
                    _finalize_usage(outcome)
                    return outcome
            elif isinstance(data, AssistantUsageData):
                _record_event_usage(outcome, event)
            elif isinstance(data, ExternalToolRequestedData):
                outcome.calls.append(_tool_call(data, registration))
            elif (SubagentStartedData is not None and isinstance(data, SubagentStartedData)) or _event_name(event) == "subagent.started":
                agent_name = getattr(data, "agent_display_name", None) or getattr(data, "agent_name", "subagent")
                outcome.reasoning += f"[Subagent '{agent_name}' started]\n"
                saw_reasoning_delta = True
            elif (SubagentCompletedData is not None and isinstance(data, SubagentCompletedData)) or _event_name(event) == "subagent.completed":
                agent_name = getattr(data, "agent_display_name", None) or getattr(data, "agent_name", "subagent")
                outcome.reasoning += f"[Subagent '{agent_name}' completed]\n"
                saw_reasoning_delta = True
            elif (SubagentFailedData is not None and isinstance(data, SubagentFailedData)) or _event_name(event) == "subagent.failed":
                agent_name = getattr(data, "agent_display_name", None) or getattr(data, "agent_name", "subagent")
                err_msg = getattr(data, "error", "error")
                outcome.reasoning += f"[Subagent '{agent_name}' failed: {err_msg}]\n"
                saw_reasoning_delta = True
            elif (
                (SessionCompactionCompleteData is not None and isinstance(data, SessionCompactionCompleteData))
                or _event_name(event) in {"session.compaction_start", "session.compaction_complete"}
            ):
                # Internal session maintenance, not assistant output.  The
                # model response to our compact prompt arrives through the
                # ordinary assistant message events.
                pass
            elif isinstance(data, SessionErrorData):
                raise RuntimeError(data.message)
            elif isinstance(data, SessionIdleData):
                _finalize_usage(outcome)
                return outcome
            elif _event_name(event) == "session.error":
                raise RuntimeError(str(getattr(data, "message", "Copilot session error")))
            _raise_dispatch_error_if_done(dispatch_task)
    finally:
        unsubscribe()
        if not dispatch_task.done():
            dispatch_task.cancel()


def _arguments_json(call: ToolCall) -> str:
    return CodexSdkAdapter.arguments_text(call)


def _tool_item(session_id: str, call: ToolCall, *, completed: bool = True) -> dict:
    return CodexSdkAdapter.tool_item(session_id, call, completed=completed)


def _message_item(
    text: str,
    *,
    item_id: str | None = None,
    completed: bool = True,
    phase: str | None = None,
) -> dict:
    item = {
        "type": "message",
        "id": item_id or _new_id("msg"),
        "role": "assistant",
        "status": "completed" if completed else "in_progress",
        "content": ([{"type": "output_text", "text": text, "annotations": []}] if completed else []),
    }
    if phase:
        item["phase"] = phase
    return item


def _message_phase(outcome: TurnOutcome) -> str | None:
    if outcome.phase in {"commentary", "final_answer"}:
        return outcome.phase
    return "commentary" if outcome.calls else None


def _record_response_model(outcome: TurnOutcome, data: Any) -> None:
    model = getattr(data, "model", None)
    if isinstance(model, str) and model.strip():
        outcome.model = model.strip()


def _record_message_metadata(outcome: TurnOutcome, data: Any) -> None:
    _record_response_model(outcome, data)
    phase = getattr(data, "phase", None)
    phase = getattr(phase, "value", phase)
    if phase in {"commentary", "final_answer"}:
        outcome.phase = phase


def _reasoning_item(
    summary_text: str,
    *,
    content_text: str | None = None,
    item_id: str | None = None,
    completed: bool = True,
) -> dict:
    """Build a reasoning item without conflating its summary and content.

    The Copilot SDK emits a short ``assistant.intent`` status separately from
    the live ``assistant.reasoning_delta`` stream.  ChatGPT/Codex consumes
    those through the summary and reasoning-text lifecycles respectively.
    """
    if content_text is None:
        content_text = summary_text
    formatted_summary = (
        format_translation.ensure_codex_reasoning_header(summary_text)
        if (completed and summary_text)
        else summary_text
    )
    formatted_content = (
        format_translation.ensure_codex_reasoning_header(content_text)
        if (completed and content_text)
        else content_text
    )
    return {
        "type": "reasoning",
        "id": item_id or _new_id("rs"),
        "status": "completed" if completed else "in_progress",
        "summary": ([{"type": "summary_text", "text": formatted_summary}] if (completed and formatted_summary) else []),
        "content": ([{"type": "reasoning_text", "text": formatted_content}] if (completed and formatted_content) else []),
        "encrypted_content": None,
    }


def _response_payload(body: dict, session_id: str, outcome: TurnOutcome, response_id: str) -> dict:
    output: list[dict] = []
    if outcome.reasoning or outcome.intent:
        output.append(
            _reasoning_item(
                outcome.intent or outcome.reasoning,
                content_text=outcome.reasoning,
                item_id=outcome.reasoning_id,
                completed=True,
            )
        )
    if outcome.text:
        output.append(_message_item(
            outcome.text,
            item_id=outcome.message_id,
            completed=True,
            phase=_message_phase(outcome),
        ))
    output.extend(_tool_item(session_id, call, completed=True) for call in outcome.calls)
    return {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": outcome.model or body.get("model"),
        "output": output,
        "parallel_tool_calls": len(outcome.calls) > 1,
        "usage": _format_client_usage(outcome.last_call_usage or outcome.usage),
    }


def to_compaction_payload(
    body: dict,
    session_id: str,
    outcome: TurnOutcome,
    response_id: str,
    *,
    fallback_model: str | None = None,
) -> dict:
    summary_text = outcome.text.strip() or "(no summary available)"
    return {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": outcome.model or fallback_model or body.get("model"),
        "output": [
            {
                "type": "compaction",
                "encrypted_content": format_translation.encode_fake_compaction(summary_text),
            }
        ],
        "output_text": summary_text,
        "parallel_tool_calls": False,
        "usage": _format_client_usage(outcome.last_call_usage or outcome.usage),
    }


def _sse(event_type: str, **payload: Any) -> bytes:
    data = {"type": event_type, **payload}
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


# A blank line, optionally padded, ends a reasoning summary paragraph.  The SDK
# also uses one to separate upstream summary parts it flattens into one stream.
_SUMMARY_PART_BREAK_RE = re.compile(r"[^\S\n]*\n[^\S\n]*\n\s*")
# Endings after which a paused summary paragraph is treated as finished; the
# closing ``**`` ends a bold section heading.
_SUMMARY_SENTENCE_ENDINGS = (".", "!", "?", ":", ";", "**", ")", "`", '"', "”", "…")


class _ReasoningSummaryParts:
    """Stream flat SDK reasoning text as Responses reasoning summary parts.

    Codex renders summaries in one of two ways.  Legacy clients append
    ``reasoning_summary_text.delta`` events.  Clients with concurrent reasoning
    summaries (``stream_options.reasoning_summary_delivery=sequential_cutoff``)
    ignore deltas entirely and render each ``reasoning_summary_text.done`` as
    one finished part.  Codex also ignores deltas when that feature is on but it
    omitted ``stream_options`` because the model lacks a summary parameter, so
    the request body cannot tell us which renderer is active.

    Emitting the complete standard part lifecycle serves both renderers.  A
    part closes at every blank line, so a bold heading or finished paragraph
    reaches sequential clients as soon as it is written, not when reasoning
    ends.  Both Codex renderers join parts with a blank line, so the displayed
    text matches the unsplit summary.
    """

    def __init__(self, item_id: str, output_index: int) -> None:
        self.item_id = item_id
        self.output_index = output_index
        self.summary_index = 0
        self.part_open = False
        self.part_text = ""
        # Trailing whitespace that may be the first half of a blank line.
        self.held = ""

    def feed(self, text: str) -> list[bytes]:
        chunks: list[bytes] = []
        pending = self.held + text
        self.held = ""
        while pending:
            match = _SUMMARY_PART_BREAK_RE.search(pending)
            if match is None:
                body = pending.rstrip()
                if "\n" in pending[len(body):]:
                    self.held = pending[len(body):]
                    pending = body
                chunks.extend(self._append(pending))
                break
            chunks.extend(self._append(pending[: match.start()]))
            chunks.extend(self.close())
            pending = pending[match.end():]
        return chunks

    def at_sentence_end(self) -> bool:
        """Whether the open part stops at a line or sentence boundary."""
        return self.part_open and (
            bool(self.held) or self.part_text.rstrip().endswith(_SUMMARY_SENTENCE_ENDINGS)
        )

    def close(self) -> list[bytes]:
        """Complete the open part, dropping any held trailing whitespace."""
        self.held = ""
        if not self.part_open:
            return []
        part = {"type": "summary_text", "text": self.part_text}
        chunks = [
            _sse(
                "response.reasoning_summary_text.done",
                item_id=self.item_id,
                output_index=self.output_index,
                summary_index=self.summary_index,
                text=self.part_text,
            ),
            _sse(
                "response.reasoning_summary_part.done",
                item_id=self.item_id,
                output_index=self.output_index,
                summary_index=self.summary_index,
                part=part,
            ),
        ]
        self.summary_index += 1
        self.part_open = False
        self.part_text = ""
        return chunks

    def _append(self, text: str) -> list[bytes]:
        if not self.part_open:
            text = text.lstrip()
        if not text:
            return []
        chunks: list[bytes] = []
        if not self.part_open:
            self.part_open = True
            chunks.append(
                _sse(
                    "response.reasoning_summary_part.added",
                    item_id=self.item_id,
                    output_index=self.output_index,
                    summary_index=self.summary_index,
                    part={"type": "summary_text", "text": ""},
                )
            )
        self.part_text += text
        chunks.append(
            _sse(
                "response.reasoning_summary_text.delta",
                item_id=self.item_id,
                output_index=self.output_index,
                summary_index=self.summary_index,
                delta=text,
            )
        )
        # ``sequential_cutoff`` clients render a completed summary part, not
        # its raw delta events. Copilot can stream a long, unbroken paragraph
        # token-by-token, so wait for a natural sentence boundary and then
        # complete a bounded chunk instead of holding the whole paragraph
        # until the model pauses or the turn ends.
        if (
            len(self.part_text) >= _REASONING_PART_MAX_CHARS
            and self.at_sentence_end()
        ):
            chunks.extend(self.close())
        return chunks


async def _stream_turn(
    request: Request,
    body: dict,
    session: Any,
    dispatch: Callable[[], Awaitable[None]],
    registration: ToolRegistration,
    *,
    plan: Any = None,
    is_compact: bool = False,
    finish_usage_callback: Any = None,
    mark_first_output_callback: Any = None,
    diagnostics: dict | None = None,
) -> AsyncIterator[bytes]:
    response_id = _new_id("resp")
    base = {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": "in_progress",
        "model": body.get("model"),
        "output": [],
    }
    yield _sse("response.created", response=base)
    yield _sse("response.in_progress", response=base)
    queue, unsubscribe = _event_queue(session)
    dispatch_task = asyncio.create_task(dispatch())
    outcome = TurnOutcome()
    output_index = 0
    final_payload: dict | None = None
    # Set when a turn is handed to background abort/recovery cleanup.
    settling: asyncio.Task | None = None
    usage_finished = False
    interrupted = False
    failure_terminal_emitted = False

    def hand_off_interrupted_turn() -> asyncio.Task:
        nonlocal interrupted
        if final_payload is None and not failure_terminal_emitted:
            interrupted = True
        if diagnostics is not None:
            diagnostics["interrupted"] = True
        return _settle_interrupted_turn(
            session,
            queue,
            unsubscribe,
            parkable=(
                dispatch_task.done()
                and not dispatch_task.cancelled()
                and dispatch_task.exception() is None
            ),
            diagnostics=diagnostics,
        )

    def hand_off_failed_turn() -> asyncio.Task:
        if diagnostics is not None:
            diagnostics["session_recovery"] = "aborting"
        parkable = (
            dispatch_task.done()
            and not dispatch_task.cancelled()
            and dispatch_task.exception() is None
        )
        if not dispatch_task.done():
            dispatch_task.cancel()
        return _settle_interrupted_turn(
            session,
            queue,
            unsubscribe,
            parkable=parkable,
            diagnostics=diagnostics,
        )

    reasoning_started = False
    reasoning_closed = False
    reasoning_output_index = 0
    saw_reasoning_delta = False
    reasoning_header_sent = False
    reasoning_parts: _ReasoningSummaryParts | None = None
    reasoning_content_started = False
    # ChatGPT desktop sends this metadata and consumes the full reasoning
    # content lifecycle.  Keep old Responses callers on the summary-only
    # fallback when they do not identify themselves this way.
    reasoning_content_streamed = bool(body.get("client_metadata"))
    saw_intent = False
    latest_intent = ""

    message_started = False
    message_closed = False
    message_output_index = 0
    saw_delta = False

    first_output_marked = False

    def finish_usage() -> None:
        nonlocal usage_finished
        if usage_finished or finish_usage_callback is None or plan is None:
            return
        usage_finished = True
        if final_payload is not None:
            status_code = 200
        elif interrupted:
            status_code = 499
        else:
            status_code = 500
        try:
            finish_usage_callback(
                plan,
                status_code,
                response_payload=final_payload,
                response_text=outcome.text,
                reasoning_text=outcome.reasoning,
                usage=outcome.usage,
            )
        except Exception:
            pass

    def mark_first() -> None:
        nonlocal first_output_marked
        if not first_output_marked:
            first_output_marked = True
            if mark_first_output_callback is not None:
                try:
                    mark_first_output_callback()
                except Exception:
                    pass

    def emit_reasoning_start() -> list[bytes]:
        nonlocal reasoning_started, reasoning_output_index, output_index, reasoning_parts
        if reasoning_started:
            return []
        mark_first()
        reasoning_started = True
        reasoning_output_index = output_index
        output_index += 1
        reasoning_parts = _ReasoningSummaryParts(outcome.reasoning_id, reasoning_output_index)
        return [
            _sse(
                "response.output_item.added",
                output_index=reasoning_output_index,
                item=_reasoning_item("", item_id=outcome.reasoning_id, completed=False),
            ),
        ]

    def emit_reasoning_content_start() -> list[bytes]:
        nonlocal reasoning_content_started
        if not reasoning_content_streamed or reasoning_content_started or reasoning_closed:
            return []
        reasoning_content_started = True
        return [
            _sse(
                "response.content_part.added",
                item_id=outcome.reasoning_id,
                output_index=reasoning_output_index,
                content_index=0,
                part={"type": "reasoning_text", "text": ""},
            )
        ]

    def emit_reasoning_done() -> list[bytes]:
        nonlocal reasoning_closed
        if not reasoning_started or reasoning_closed:
            return []
        reasoning_closed = True
        chunks: list[bytes] = []
        if reasoning_content_started:
            chunks.extend(
                [
                    _sse(
                        "response.reasoning_text.done",
                        item_id=outcome.reasoning_id,
                        output_index=reasoning_output_index,
                        content_index=0,
                        text=outcome.reasoning,
                    ),
                    _sse(
                        "response.content_part.done",
                        item_id=outcome.reasoning_id,
                        output_index=reasoning_output_index,
                        content_index=0,
                        part={"type": "reasoning_text", "text": outcome.reasoning},
                    ),
                ]
            )
        if reasoning_parts is not None:
            chunks.extend(reasoning_parts.close())
        chunks.append(
            _sse(
                "response.output_item.done",
                output_index=reasoning_output_index,
                item=_reasoning_item(
                    outcome.intent or outcome.reasoning,
                    content_text=outcome.reasoning,
                    item_id=outcome.reasoning_id,
                    completed=True,
                ),
            )
        )
        return chunks

    def emit_reasoning_summary_delta(delta: str) -> list[bytes]:
        """Emit a Responses reasoning-summary delta without touching raw content."""
        nonlocal reasoning_header_sent
        if not isinstance(delta, str) or not delta:
            return []

        text = delta
        if not reasoning_header_sent:
            reasoning_header_sent = True
            if not delta.lstrip().startswith("**") and not delta.lstrip().startswith("#"):
                text = format_translation._CODEX_THINKING_SUMMARY_HEADER + delta
        if reasoning_closed or reasoning_parts is None:
            # The reasoning item is already done; events for it now would be
            # attached by the client to whichever item is active instead.
            return []
        return reasoning_parts.feed(text)

    def emit_intent(intent: str) -> list[bytes]:
        """Send Copilot's short current-activity update as a completed summary part."""
        nonlocal saw_intent, latest_intent
        if not isinstance(intent, str):
            return []
        text = intent.strip()
        if not text or text == latest_intent:
            return []
        saw_intent = True
        latest_intent = text
        # Intent events are snapshots, not deltas. Give each update a
        # self-contained heading so Codex can render the most recent activity
        # immediately instead of concatenating it with model reasoning.
        summary = text if text.startswith(("**", "#")) else f"**{text}**"
        if outcome.intent:
            outcome.intent += "\n\n"
        outcome.intent += summary
        chunks = list(emit_reasoning_start())
        if reasoning_closed or reasoning_parts is None:
            return chunks
        chunks.extend(reasoning_parts.feed(summary))
        chunks.extend(reasoning_parts.close())
        return chunks

    def emit_live_reasoning_delta(delta: str) -> list[bytes]:
        """Route live reasoning apart from the current-activity summary."""
        if not isinstance(delta, str) or not delta:
            return []
        outcome.reasoning += delta
        if reasoning_closed:
            return []
        chunks: list[bytes] = []
        if reasoning_content_streamed:
            # ChatGPT's message envelope expects the content-part lifecycle
            # even before the SDK happens to publish an intent event.
            chunks.extend(emit_reasoning_content_start())
            chunks.append(
                _sse(
                    "response.reasoning_text.delta",
                    item_id=outcome.reasoning_id,
                    output_index=reasoning_output_index,
                    content_index=0,
                    delta=delta,
                )
            )
        # Once an intent is present, it exclusively owns the short summary
        # channel. Keep live model reasoning in reasoning_text so the two do
        # not overlap in the desktop UI.
        if saw_intent:
            return chunks
        # The SDK does not always emit intent. Preserve Excel-equivalent
        # visible reasoning summaries for those turns and for legacy callers.
        chunks.extend(emit_reasoning_summary_delta(delta))
        return chunks

    def emit_text_start() -> list[bytes]:
        nonlocal message_started, message_output_index, output_index
        if message_started:
            return []
        mark_first()
        chunks = list(emit_reasoning_done())
        message_started = True
        message_output_index = output_index
        output_index += 1
        chunks.extend([
            _sse(
                "response.output_item.added",
                output_index=message_output_index,
                item=_message_item(
                    "",
                    item_id=outcome.message_id,
                    completed=False,
                    phase=outcome.phase,
                ),
            ),
            _sse(
                "response.content_part.added",
                item_id=outcome.message_id,
                output_index=message_output_index,
                content_index=0,
                part={"type": "output_text", "text": "", "annotations": []},
            ),
        ])
        return chunks

    def emit_text_done() -> list[bytes]:
        nonlocal message_closed
        if not message_started or message_closed:
            return []
        message_closed = True
        completed_message = _message_item(
            outcome.text,
            item_id=outcome.message_id,
            completed=True,
            phase=_message_phase(outcome),
        )
        return [
            _sse(
                "response.output_text.done",
                item_id=outcome.message_id,
                output_index=message_output_index,
                content_index=0,
                text=outcome.text,
            ),
            _sse(
                "response.content_part.done",
                item_id=outcome.message_id,
                output_index=message_output_index,
                content_index=0,
                part=completed_message["content"][0],
            ),
            _sse(
                "response.output_item.done",
                output_index=message_output_index,
                item=completed_message,
            ),
        ]

    try:
        await asyncio.sleep(0)
        _raise_dispatch_error_if_done(dispatch_task)
        start_wait_time = time.time()
        while True:
            if await request.is_disconnected():
                settling = hand_off_interrupted_turn()
                return
            reasoning_part_open = (
                reasoning_parts is not None and reasoning_parts.part_open and not reasoning_closed
            )
            if outcome.calls:
                timeout = _PARALLEL_TOOL_SETTLE_SECONDS
            elif reasoning_part_open and reasoning_parts.at_sentence_end():
                timeout = _REASONING_PART_IDLE_SECONDS
            else:
                timeout = _KEEPALIVE_INTERVAL_SECONDS
            try:
                event = await asyncio.wait_for(queue.get(), timeout=timeout)
                start_wait_time = time.time()
            except TimeoutError:
                _raise_dispatch_error_if_done(dispatch_task)
                if outcome.calls:
                    break
                if reasoning_part_open:
                    # Copilot sends each summary section as a burst, then goes
                    # quiet while the model thinks.  The blank line that would
                    # close the section's last paragraph arrives only with the
                    # next section, so finish the paragraph now.  A paragraph
                    # paused mid-sentence gets the longer keepalive wait.
                    for chunk in reasoning_parts.close():
                        yield chunk
                    continue
                progress_timeout = min(
                    _TURN_TIMEOUT_SECONDS,
                    _SDK_STREAM_PROGRESS_TIMEOUT_SECONDS,
                )
                if progress_timeout > 0 and (time.time() - start_wait_time) >= progress_timeout:
                    raise TimeoutError(
                        f"Timed out waiting for Copilot SDK progress after {progress_timeout}s"
                    )
                yield b": keep-alive\n\n"
                continue
            data = getattr(event, "data", None)
            if _event_name(event) == "assistant.message_start" and not _is_subagent_message_event(event, data):
                # Known before the first text delta, so the added item carries it.
                _record_message_metadata(outcome, data)
            # A compact response is a different Responses item type.  Do not
            # leak the SDK's ordinary assistant/tool items into that stream:
            # remote compaction v2 validates the streamed output and requires
            # exactly one compaction item.  Still collect assistant text so it
            # can be placed in the encrypted compaction payload below.
            if is_compact and isinstance(data, AssistantReasoningDeltaData):
                outcome.reasoning += data.delta_content
                saw_reasoning_delta = True
                continue
            if is_compact and isinstance(data, AssistantReasoningData):
                if not saw_reasoning_delta and data.content:
                    outcome.reasoning = data.content
                continue
            if is_compact and isinstance(data, AssistantMessageDeltaData):
                if not _is_subagent_message_event(event, data):
                    outcome.text += data.delta_content
                    saw_delta = True
                continue
            if is_compact and isinstance(data, AssistantMessageData):
                message_reasoning = _assistant_message_reasoning_text(data)
                if not saw_reasoning_delta and message_reasoning:
                    outcome.reasoning = message_reasoning
                if not _is_subagent_message_event(event, data) and not saw_delta:
                    outcome.text = data.content or outcome.text
                continue
            if isinstance(data, AssistantReasoningDeltaData):
                for chunk in emit_reasoning_start():
                    yield chunk
                saw_reasoning_delta = True
                for chunk in emit_live_reasoning_delta(data.delta_content):
                    yield chunk
            elif isinstance(data, AssistantReasoningData):
                tail = _reasoning_snapshot_tail(data.content, outcome.reasoning)
                if tail:
                    for chunk in emit_reasoning_start():
                        yield chunk
                    for chunk in emit_live_reasoning_delta(tail):
                        yield chunk
            elif isinstance(data, AssistantIntentData):
                for chunk in emit_intent(data.intent):
                    yield chunk
            elif (SubagentStartedData is not None and isinstance(data, SubagentStartedData)) or _event_name(event) == "subagent.started":
                agent_name = getattr(data, "agent_display_name", None) or getattr(data, "agent_name", "subagent")
                notice = f"[Subagent '{agent_name}' started]\n"
                for chunk in emit_reasoning_start():
                    yield chunk
                saw_reasoning_delta = True
                for chunk in emit_live_reasoning_delta(notice):
                    yield chunk
            elif (SubagentCompletedData is not None and isinstance(data, SubagentCompletedData)) or _event_name(event) == "subagent.completed":
                agent_name = getattr(data, "agent_display_name", None) or getattr(data, "agent_name", "subagent")
                notice = f"[Subagent '{agent_name}' completed]\n"
                for chunk in emit_reasoning_start():
                    yield chunk
                saw_reasoning_delta = True
                for chunk in emit_live_reasoning_delta(notice):
                    yield chunk
            elif (SubagentFailedData is not None and isinstance(data, SubagentFailedData)) or _event_name(event) == "subagent.failed":
                agent_name = getattr(data, "agent_display_name", None) or getattr(data, "agent_name", "subagent")
                err_msg = getattr(data, "error", "error")
                notice = f"[Subagent '{agent_name}' failed: {err_msg}]\n"
                for chunk in emit_reasoning_start():
                    yield chunk
                saw_reasoning_delta = True
                for chunk in emit_live_reasoning_delta(notice):
                    yield chunk
            elif (
                (SessionCompactionCompleteData is not None and isinstance(data, SessionCompactionCompleteData))
                or _event_name(event) in {"session.compaction_start", "session.compaction_complete"}
            ):
                # Internal bookkeeping, not downstream response text.
                pass
            elif isinstance(data, AssistantMessageDeltaData):
                if _is_subagent_message_event(event, data):
                    for chunk in emit_reasoning_start():
                        yield chunk
                    saw_reasoning_delta = True
                    for chunk in emit_live_reasoning_delta(data.delta_content):
                        yield chunk
                else:
                    for chunk in emit_text_start():
                        yield chunk
                    outcome.text += data.delta_content
                    saw_delta = True
                    yield _sse(
                        "response.output_text.delta",
                        item_id=outcome.message_id,
                        output_index=message_output_index,
                        content_index=0,
                        delta=data.delta_content,
                    )
            elif isinstance(data, AssistantMessageData):
                message_reasoning = _assistant_message_reasoning_text(data)
                if not _is_subagent_message_event(event, data):
                    _record_message_metadata(outcome, data)
                if _is_subagent_message_event(event, data):
                    if not saw_reasoning_delta and (message_reasoning or data.content):
                        for chunk in emit_reasoning_start():
                            yield chunk
                        reasoning_text = message_reasoning or data.content
                        for chunk in emit_live_reasoning_delta(reasoning_text):
                            yield chunk
                else:
                    tail = _reasoning_snapshot_tail(message_reasoning, outcome.reasoning)
                    if tail:
                        for chunk in emit_reasoning_start():
                            yield chunk
                        for chunk in emit_live_reasoning_delta(tail):
                            yield chunk
                    if not saw_delta and data.content:
                        for chunk in emit_text_start():
                            yield chunk
                        outcome.text = data.content
                        yield _sse(
                            "response.output_text.delta",
                            item_id=outcome.message_id,
                            output_index=message_output_index,
                            content_index=0,
                            delta=data.content,
                        )
            elif (
                (SessionShutdownData is not None and isinstance(data, SessionShutdownData))
                or _event_name(event) == "session.shutdown"
            ):
                _record_shutdown_usage(outcome, session.session_id, data)
                if outcome.calls:
                    break
            elif isinstance(data, AssistantUsageData):
                _record_event_usage(outcome, event)
            elif isinstance(data, ExternalToolRequestedData):
                outcome.calls.append(_tool_call(data, registration))
            elif isinstance(data, SessionErrorData):
                raise RuntimeError(data.message)
            elif isinstance(data, SessionIdleData):
                break
            _raise_dispatch_error_if_done(dispatch_task)

        if not is_compact:
            for chunk in emit_reasoning_done():
                yield chunk
            for chunk in emit_text_done():
                yield chunk

        for call in outcome.calls if not is_compact else []:
            call_output_index = output_index
            output_index += 1
            completed_item = _tool_item(session.session_id, call, completed=True)
            started_item = dict(completed_item)
            started_item["status"] = "in_progress"
            field = "input" if call.tool_type == "custom" else "arguments"
            value = completed_item[field]
            started_item[field] = ""
            delta_event = (
                "response.custom_tool_call_input.delta"
                if call.tool_type == "custom"
                else "response.function_call_arguments.delta"
            )
            done_event = (
                "response.custom_tool_call_input.done"
                if call.tool_type == "custom"
                else "response.function_call_arguments.done"
            )
            yield _sse("response.output_item.added", output_index=call_output_index, item=started_item)
            yield _sse(delta_event, item_id=completed_item["id"], output_index=call_output_index, delta=value)
            yield _sse(done_event, item_id=completed_item["id"], output_index=call_output_index, **{field: value})
            yield _sse("response.output_item.done", output_index=call_output_index, item=completed_item)

        _finalize_usage(outcome)
        if is_compact:
            final_payload = to_compaction_payload(body, session.session_id, outcome, response_id)
        else:
            final_payload = _response_payload(body, session.session_id, outcome, response_id)
        # Persist before yielding the terminal event.  A downstream can close
        # the connection as soon as it consumes response.completed, without
        # asking the async generator for another item.
        finish_usage()
        if is_compact:
            compact_item = final_payload["output"][0]
            compact_index = output_index
            yield _sse(
                "response.output_item.added",
                output_index=compact_index,
                item={"type": "compaction", "encrypted_content": None},
            )
            yield _sse(
                "response.output_item.done",
                output_index=compact_index,
                item=compact_item,
            )
        yield _sse(
            "response.completed",
            response=final_payload,
        )
    except (asyncio.CancelledError, GeneratorExit):
        # The caller went away mid-turn.  Awaiting here does not work (see
        # _settle_interrupted_turn), so the abort and release happen there.
        if final_payload is None:
            settling = hand_off_interrupted_turn()
        raise
    except Exception as exc:
        if diagnostics is not None:
            diagnostics["error"] = str(exc)[:500]
        failure_terminal_emitted = True
        settling = hand_off_failed_turn()
        error_code = "upstream_timeout" if isinstance(exc, TimeoutError) else "sdk_upstream_error"
        yield _sse(
            "response.failed",
            response={
                **base,
                "status": "failed",
                "error": {"code": error_code, "message": str(exc)},
            },
        )
    finally:
        if settling is None:
            unsubscribe()
        if not dispatch_task.done():
            dispatch_task.cancel()
        # Record the HTTP turn before any awaited cleanup.  Starlette cancels
        # streaming generators when the caller closes the response (normally
        # after receiving a tool call); cancellation used to interrupt
        # ``disconnect`` and skip this entire lifecycle update.  Those turns
        # consequently appeared in neither Requests nor Sessions.
        if settling is None:
            _remember_session(session.session_id)
            _commit_alias_watermark(session.session_id, success=final_payload is not None)
        finish_usage()
        if settling is None:
            try:
                release_session = _release_session(
                    session,
                    outcome,
                    completed=final_payload is not None,
                )
                if failure_terminal_emitted:
                    await asyncio.wait_for(
                        release_session,
                        timeout=_STREAM_FAILURE_CLEANUP_TIMEOUT_SECONDS,
                    )
                else:
                    await asyncio.shield(release_session)
            except asyncio.CancelledError:
                # Keep disconnect cancellation from masking the stream outcome.
                pass
            except TimeoutError:
                print(
                    "copilot_sdk_upstream: timed out disconnecting a failed stream session",
                    flush=True,
                )
            except Exception:
                pass


async def handle_responses(
    request: Request,
    body: dict,
    *,
    plan: Any = None,
    is_compact: bool = False,
    finish_usage_callback: Any = None,
    mark_first_output_callback: Any = None,
) -> Response:
    if body.get("input") is None:
        return format_translation.openai_error_response(400, "input is required")
    registration = build_tool_registration(body)
    session_diagnostics: dict = {}
    if plan is not None and isinstance(getattr(plan, "trace_context", None), dict):
        plan.trace_context["copilot_sdk_session"] = session_diagnostics
    try:
        session, dispatch = await _open_session(body, registration, diagnostics=session_diagnostics)
    except Exception as exc:
        status_code = 400 if isinstance(exc, AdapterValidationError) else 502
        if finish_usage_callback is not None and plan is not None:
            try:
                finish_usage_callback(plan, status_code, response_text=str(exc))
            except Exception:
                pass
        return format_translation.openai_error_response(status_code, f"Copilot SDK: {exc}")

    if plan is not None and getattr(plan, "usage_event", None) is not None:
        if not plan.usage_event.get("session_id"):
            plan.usage_event["session_id"] = session.session_id
            plan.usage_event["session_id_origin"] = "copilot_sdk"

    entry = _live_sessions.get(session.session_id)
    if entry is not None and entry.session is session:
        entry.summary_delivery = (
            _requested_summary_delivery(body) if body.get("stream") and not is_compact else None
        )
        # A summary turn must not call tools, but keeps them declared so its
        # prompt matches the session's cached prefix (_UpstreamRequestHandler).
        entry.tool_choice = "none" if is_compact else None
        if entry.background_calls:
            session_diagnostics["background_model_calls"] = entry.background_calls
            entry.background_calls = []
        entry.diagnostics = session_diagnostics

    if bool(body.get("stream")):
        return StreamingResponse(
            _stream_turn(
                request,
                body,
                session,
                dispatch,
                registration,
                plan=plan,
                is_compact=is_compact,
                finish_usage_callback=finish_usage_callback,
                mark_first_output_callback=mark_first_output_callback,
                diagnostics=session_diagnostics,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    response_id = _new_id("resp")
    succeeded = False
    outcome = None
    try:
        outcome = await _wait_for_outcome(session, dispatch, registration)
        succeeded = True
        if is_compact:
            payload = to_compaction_payload(body, session.session_id, outcome, response_id)
        else:
            payload = _response_payload(body, session.session_id, outcome, response_id)
        if finish_usage_callback is not None and plan is not None:
            try:
                finish_usage_callback(
                    plan,
                    200,
                    response_payload=payload,
                    response_text=outcome.text,
                    reasoning_text=outcome.reasoning,
                    usage=outcome.usage,
                )
            except Exception:
                pass
        return JSONResponse(payload)
    except ValueError as exc:
        if finish_usage_callback is not None and plan is not None:
            try:
                finish_usage_callback(plan, 400, response_text=str(exc))
            except Exception:
                pass
        return format_translation.openai_error_response(400, str(exc))
    except Exception as exc:
        session_diagnostics["error"] = str(exc)[:500]
        if finish_usage_callback is not None and plan is not None:
            try:
                finish_usage_callback(plan, 502, response_text=str(exc))
            except Exception:
                pass
        return format_translation.openai_error_response(502, f"Copilot SDK: {exc}")
    finally:
        await _release_session(session, outcome, completed=succeeded)
        _remember_session(session.session_id)
        _commit_alias_watermark(session.session_id, success=succeeded)


async def models_response(*, model_capabilities: dict[str, dict] | None = None) -> Response:
    excel_models = await asyncio.to_thread(
        excel_model_catalog.fetch_model_capabilities, verify=_runtime_ssl_context(),
    )
    try:
        client = await _get_client()
        models = await client.list_models()
    except Exception as exc:
        excel_only = excel_upstream.merge_local_models_payload({}, excel_models=excel_models)
        if excel_only["data"]:
            return JSONResponse(content=excel_only)
        return format_translation.openai_error_response(502, f"Copilot SDK: {exc}")
    data = []
    for model in models:
        entry = {
            "id": model.id,
            "object": "model",
            "created": 0,
            "owned_by": "github-copilot",
        }
        picker_enabled = getattr(model, "model_picker_enabled", None)
        capabilities = getattr(model, "capabilities", None)
        limits = getattr(capabilities, "limits", None)
        # Clients such as FreeHand read flat limits, not SDK capability objects.
        # Prefer the input budget so they do not fill the output reservation.
        prompt_limit = getattr(limits, "max_prompt_tokens", None)
        context_limit = getattr(limits, "max_context_window_tokens", None)
        output_limit = getattr(limits, "max_output_tokens", None)
        valid_prompt = type(prompt_limit) is int and prompt_limit > 0
        valid_context = type(context_limit) is int and context_limit > 0
        if valid_prompt:
            entry["context_window"] = prompt_limit
        elif valid_context:
            entry["context_window"] = context_limit
        if valid_context:
            entry["max_context_window"] = context_limit
        if type(output_limit) is int and output_limit > 0:
            entry["max_output_tokens"] = output_limit
        # The SDK's built-in catalog can exceed the account's actual limits.
        authoritative = (model_capabilities or {}).get(model.id, {})
        for field in ("context_window", "max_context_window", "max_output_tokens"):
            value = authoritative.get(field)
            if type(value) is int and value > 0:
                entry[field] = value
        if isinstance(picker_enabled, bool):
            entry["model_picker_enabled"] = picker_enabled
        policy = getattr(model, "policy", None)
        policy_state = policy.get("state") if isinstance(policy, dict) else getattr(policy, "state", None)
        if isinstance(policy_state, str):
            entry["policy"] = {"state": policy_state}
        data.append(entry)
    fusion_caps = await refresh_fusion_model_capabilities(client)
    if fusion_caps and not any(entry["id"] == copilot_fusion.MODEL_ID for entry in data):
        data.append({
            "id": copilot_fusion.MODEL_ID,
            "object": "model",
            "created": 0,
            "owned_by": "github-copilot",
            "name": "Copilot Fusion",
            "model_picker_enabled": True,
        })
    return JSONResponse(
        excel_upstream.merge_local_models_payload({"object": "list", "data": data}, excel_models=excel_models)
    )


async def shutdown() -> None:
    """Stop the managed Copilot runtime during application shutdown."""
    global _client, _client_pruned, _client_token, _fusion_model_caps
    client = _client
    _client = None
    _client_token = None
    _client_pruned = False
    _fusion_model_caps = {}
    await _evict_all_live_sessions()
    _fusion_routes.clear()
    await _close_websocket_pool()
    if client is not None:
        await client.stop()


# ---------------------------------------------------------------------------
# Session Ingestion & Discovery
# ---------------------------------------------------------------------------

_INGEST_CURSOR_FILE = os.path.join(_SDK_STATE_DIR, "session-cursor.json")
_SESSION_STATE_DIR = os.path.join(_SDK_STATE_DIR, "session-state")


def _read_cursor() -> dict:
    if os.path.isfile(_INGEST_CURSOR_FILE):
        try:
            with open(_INGEST_CURSOR_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {}


def _write_cursor(cursor: dict) -> None:
    os.makedirs(_SDK_STATE_DIR, exist_ok=True)
    tmp = _INGEST_CURSOR_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cursor, f, indent=2)
    os.replace(tmp, _INGEST_CURSOR_FILE)


def _parse_session_state_file(session_id: str, events_path: str) -> list[dict]:
    """Parse session-state events.jsonl into individual per-turn usage events."""
    events: list[dict] = []
    try:
        with open(events_path, "r", encoding="utf-8", errors="replace") as f:
            lines = [l for l in f if l.strip()]
    except OSError:
        return []

    model = "copilot-sdk"
    cwd = None
    current_turn = None
    prev_shutdown_usage = None
    prev_api_dur = 0
    turn_index = 0

    for line in lines:
        try:
            ev = json.loads(line)
        except Exception:
            continue
        t = ev.get("type")
        d = ev.get("data") if isinstance(ev.get("data"), dict) else {}
        ts = ev.get("timestamp")

        if t == "session.start":
            model = d.get("selectedModel") or model
            cwd = d.get("context", {}).get("cwd") or cwd
        elif t == "assistant.turn_start":
            current_turn = {
                "turn_index": turn_index,
                "turn_id": d.get("turnId"),
                "interaction_id": d.get("interactionId"),
                "started_at": ts,
                "model": model,
                "last_seen_ts": ts,
            }
            turn_index += 1
        elif t == "assistant.message":
            if d.get("model"):
                model = d.get("model")
            if current_turn is None:
                current_turn = {
                    "turn_index": turn_index,
                    "turn_id": d.get("turnId") or "0",
                    "interaction_id": d.get("interactionId"),
                    "started_at": ts,
                    "model": model,
                    "last_seen_ts": ts,
                }
                turn_index += 1
            else:
                current_turn["model"] = model
                if ts:
                    current_turn["last_seen_ts"] = ts
            if d.get("outputTokens") and "fallback_output_tokens" not in current_turn:
                current_turn["fallback_output_tokens"] = int(d["outputTokens"])
        elif t in {"tool.execution_start", "external_tool.requested"}:
            if current_turn is not None and ts:
                current_turn["last_seen_ts"] = ts
        elif t == "session.shutdown":
            if current_turn is None:
                current_turn = {
                    "turn_index": turn_index,
                    "turn_id": "0",
                    "interaction_id": None,
                    "started_at": ts,
                    "model": model,
                    "last_seen_ts": ts,
                }
                turn_index += 1
            if current_turn is not None:
                finish_ts = ts or current_turn["last_seen_ts"]
                api_dur = int(d.get("totalApiDurationMs", 0) or 0)
                dur = max(0, api_dur - prev_api_dur)
                prev_api_dur = api_dur
                shutdown_usage = _extract_shutdown_usage(d)
                usage_delta = _usage_delta(shutdown_usage, prev_shutdown_usage)
                prev_shutdown_usage = shutdown_usage

                interaction_id = current_turn.get("interaction_id") or f"turn_{current_turn['turn_index']}"
                req_id = f"copilot-sdk:{session_id}:{interaction_id}"
                turn_model = current_turn.get("model") or model
                turn_event = {
                    "request_id": req_id,
                    "started_at": current_turn["started_at"] or finish_ts,
                    "finished_at": finish_ts,
                    "path": "/v1/responses",
                    "method": "POST",
                    "requested_model": turn_model,
                    "resolved_model": turn_model,
                    "response_model": turn_model,
                    "initiator": "user",
                    "session_id": session_id,
                    "session_id_origin": "copilot_sdk",
                    "project_path": cwd,
                    "client_request_id": None,
                    "subagent": None,
                    "server_request_id": session_id,
                    "status_code": 200,
                    "success": True,
                    "duration_ms": dur,
                    "time_to_first_token_ms": None,
                    "usage": usage_delta,
                    "native_source": "copilot_sdk",
                    "native_source_event_key": req_id,
                }
                turn_event["cost_usd"] = util._usage_event_estimated_cost(turn_event, model_name=turn_model, usage=usage_delta)
                events.append(turn_event)
                current_turn = None

    if current_turn is not None and current_turn.get("started_at"):
        finish_ts = current_turn["last_seen_ts"] or current_turn["started_at"]
        dur = 0
        out_tokens = current_turn.get("fallback_output_tokens", 0)
        usage = {
            "input_tokens": 0,
            "output_tokens": out_tokens,
            "total_tokens": out_tokens,
            "cached_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "reasoning_output_tokens": 0,
        }
        interaction_id = current_turn.get("interaction_id") or f"turn_{current_turn['turn_index']}"
        req_id = f"copilot-sdk:{session_id}:{interaction_id}"
        turn_model = current_turn.get("model") or model
        turn_event = {
            "request_id": req_id,
            "started_at": current_turn["started_at"],
            "finished_at": finish_ts,
            "path": "/v1/responses",
            "method": "POST",
            "requested_model": turn_model,
            "resolved_model": turn_model,
            "response_model": turn_model,
            "initiator": "user",
            "session_id": session_id,
            "session_id_origin": "copilot_sdk",
            "project_path": cwd,
            "client_request_id": None,
            "subagent": None,
            "server_request_id": session_id,
            "status_code": 200,
            "success": True,
            "duration_ms": dur,
            "time_to_first_token_ms": None,
            "usage": usage,
            "native_source": "copilot_sdk",
            "native_source_event_key": req_id,
        }
        turn_event["cost_usd"] = util._usage_event_estimated_cost(turn_event, model_name=turn_model, usage=usage)
        events.append(turn_event)

    return events


def scan_session_state(record_callback: Callable[[dict], None]) -> int:
    """Scan session-state directory and emit usage events for completed SDK session turns."""
    if not os.path.isdir(_SESSION_STATE_DIR):
        return 0
    cursor = _read_cursor()
    ingested_count = 0
    dirty = False

    try:
        entries = sorted(os.listdir(_SESSION_STATE_DIR))
    except OSError:
        return 0

    for session_id in entries:
        session_dir = os.path.join(_SESSION_STATE_DIR, session_id)
        if not os.path.isdir(session_dir):
            continue
        # Requests handled by this proxy already report their usage through
        # ``finish_usage_callback``.  The SDK also persists the same
        # session.shutdown record, so ingesting an owned session here would
        # count every turn twice (once under the HTTP request id and once
        # under copilot-sdk:<session>:<interaction>).  The scanner is for SDK
        # sessions created outside the request lifecycle, such as sessions
        # left behind by a crashed/older proxy process.
        if _owns_session(session_id):
            continue
        events_path = os.path.join(session_dir, "events.jsonl")
        if not os.path.isfile(events_path):
            continue

        try:
            mtime = os.path.getmtime(events_path)
            size = os.path.getsize(events_path)
        except OSError:
            continue

        prior = cursor.get(session_id)
        prior_turns = 0
        if isinstance(prior, dict):
            if prior.get("size") == size and prior.get("mtime") == mtime:
                continue
            prior_turns = int(prior.get("ingested_turns", 0) or 0)

        turn_events = _parse_session_state_file(session_id, events_path)
        if not turn_events:
            continue

        new_turns = turn_events[prior_turns:]
        for event in new_turns:
            try:
                record_callback(event)
                ingested_count += 1
            except Exception as exc:
                print(f"copilot_sdk_upstream: failed to record turn {event.get('request_id')}: {exc}", flush=True)

        cursor[session_id] = {
            "size": size,
            "mtime": mtime,
            "ingested_turns": len(turn_events),
            "updated_at": time.time(),
        }
        dirty = True

    if dirty:
        try:
            _write_cursor(cursor)
        except OSError:
            pass

    return ingested_count


def start_background_scanner(
    record_callback: Callable[[dict], None],
    *,
    interval_seconds: float = 10.0,
) -> threading.Thread:
    """Start background thread scanning Copilot SDK session state."""
    def _run():
        while True:
            try:
                scan_session_state(record_callback)
            except Exception as exc:
                print(f"copilot_sdk_upstream: background scanner error: {exc}", flush=True)
            time.sleep(interval_seconds)

    thread = threading.Thread(target=_run, name="CopilotSdkSessionScanner", daemon=True)
    thread.start()
    return thread


__all__ = [
    "REST_UPSTREAM",
    "SDK_UPSTREAM",
    "build_tool_registration",
    "enabled",
    "handle_responses",
    "input_to_prompt",
    "is_compaction_request",
    "models_response",
    "resolve_tool_continuation",
    "responses_upstream",
    "scan_session_state",
    "shutdown",
    "start_background_scanner",
    "to_compaction_payload",
]
