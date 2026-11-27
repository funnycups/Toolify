# SPDX-License-Identifier: GPL-3.0-or-later
#
# Toolify: Empower any LLM with function calling capabilities.
# Copyright (C) 2025 FunnyCups (https://github.com/funnycups)

"""Incremental XML-to-OpenAI streaming parser for Toolify function calls.

Parses `<function_calls><function_call><tool>...</tool><args_json>...</args_json></function_call></function_calls>`
incrementally and emits OpenAI-compatible `tool_start` / `tool_args_delta` events as
JSON argument bytes arrive, without waiting for `</function_calls>`.
"""

import json
import re
import uuid
from typing import Any, Dict, Iterable, List, Optional, Set

_XML_NAMED_ENTITIES: Dict[str, str] = {
    "lt": "<",
    "gt": ">",
    "amp": "&",
    "quot": '"',
    "apos": "'",
}

_XML_ENTITY_RE = re.compile(r"&(lt|gt|amp|quot|apos|#\d+|#x[0-9a-fA-F]+);")
_XML_NAMED_LITERALS = ("&lt;", "&gt;", "&amp;", "&quot;", "&apos;")
_NUMERIC_DEC_PREFIX_RE = re.compile(r"^&#[0-9]{0,7}$")
_NUMERIC_HEX_PREFIX_RE = re.compile(r"^&#[xX][0-9a-fA-F]{0,6}$")
_LEGACY_ARG_RE = re.compile(r"<([^\s>/]+)>([\s\S]*?)</\1>")


def _decode_xml_entities(text: str) -> str:
    """Decode only semicolon-terminated XML entities so URLs (e.g. &copy=1) stay intact."""
    if "&" not in text:
        return text

    def _replace(match: re.Match) -> str:
        token = match.group(1)
        if token in _XML_NAMED_ENTITIES:
            return _XML_NAMED_ENTITIES[token]
        try:
            codepoint = int(token[2:], 16) if token.startswith(("#x", "#X")) else int(token[1:], 10)
            if 0 <= codepoint <= 0x10FFFF and not (0xD800 <= codepoint <= 0xDFFF):
                return chr(codepoint)
        except ValueError:
            pass
        return match.group(0)

    return _XML_ENTITY_RE.sub(_replace, text)


def _trailing_prefix_len(text: str, marker: str) -> int:
    """Return longest suffix length k (1 <= k < len(marker)) matching marker[:k]."""
    max_k = min(len(text), len(marker) - 1)
    for k in range(max_k, 0, -1):
        if text.endswith(marker[:k]):
            return k
    return 0


def _trailing_incomplete_xml_entity_len(text: str) -> int:
    """Return suffix length to hold back if `text` ends mid-XML-entity."""
    amp = text.rfind("&")
    if amp == -1:
        return 0
    tail = text[amp:]
    if ";" in tail:
        return 0
    for lit in _XML_NAMED_LITERALS:
        if lit.startswith(tail):
            return len(tail)
    if tail == "&#" or _NUMERIC_DEC_PREFIX_RE.match(tail) or _NUMERIC_HEX_PREFIX_RE.match(tail):
        return len(tail)
    return 0


def _is_strict_prefix_of_any(text: str, markers: Iterable[str]) -> bool:
    return bool(text) and any(m.startswith(text) and len(text) < len(m) for m in markers)


def _coerce_legacy_arg_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except Exception:
        return raw


class _JsonObjectStreamTracker:
    """Track root JSON object boundaries and strip accidental markdown fences."""

    def __init__(self) -> None:
        self.started: bool = False
        self.completed: bool = False
        self.rejected: bool = False
        self._depth: int = 0
        self._in_string: bool = False
        self._escape: bool = False
        self._prefix_buf: str = ""

    def feed(self, text: str) -> str:
        if not text or self.completed or self.rejected:
            return ""

        if not self.started:
            self._prefix_buf += text
            while self._prefix_buf:
                stripped = self._prefix_buf.lstrip(" \t\r\n")
                self._prefix_buf = stripped
                if not stripped:
                    return ""

                if stripped.startswith("```"):
                    nl_idx = stripped.find("\n")
                    brace_idx = stripped.find("{")
                    if nl_idx != -1 and (brace_idx == -1 or nl_idx < brace_idx):
                        self._prefix_buf = stripped[nl_idx + 1 :]
                        continue
                    if brace_idx != -1:
                        fence_header = stripped[3:brace_idx]
                        if re.match(r"^[A-Za-z0-9_-]*[ \t\r]*$", fence_header):
                            self._prefix_buf = stripped[brace_idx:]
                            continue
                    # Incomplete opening fence header line — wait for more chars
                    return ""

                if len(stripped) < 3 and "```".startswith(stripped):
                    return ""

                if stripped[0] == "{":
                    self.started = True
                    remaining = stripped
                    self._prefix_buf = ""
                    return self._scan_object(remaining)

                self.rejected = True
                self._prefix_buf = ""
                return ""
            return ""

        return self._scan_object(text)

    def _scan_object(self, text: str) -> str:
        out: List[str] = []
        for ch in text:
            out.append(ch)
            if self._in_string:
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_string = False
            else:
                if ch == '"':
                    self._in_string = True
                elif ch == "{":
                    self._depth += 1
                elif ch == "}":
                    self._depth -= 1
                    if self._depth == 0:
                        self.completed = True
                        break
        return "".join(out)

    @property
    def is_empty_before_start(self) -> bool:
        if self.started or self.rejected:
            return False
        s = self._prefix_buf.strip()
        if not s:
            return True
        # Empty markdown fence such as ```json\n```
        if s.startswith("```"):
            s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
            s = re.sub(r"\s*```$", "", s)
            return not s.strip()
        return False


class IncrementalFunctionCallStreamParser:
    """Incrementally parse Toolify XML function calls into OpenAI tool-call delta events.

    Emitted event shapes:
      - {"type": "tool_start", "index": int, "id": str, "name": str}
      - {"type": "tool_args_delta", "index": int, "arguments": str}
    """

    _CALLS_OPEN = "<function_calls>"
    _CALLS_CLOSE = "</function_calls>"
    _CALL_OPEN = "<function_call>"
    _CALL_CLOSE = "</function_call>"
    _TOOL_OPEN = "<tool>"
    _TOOL_CLOSE = "</tool>"
    _ARGS_JSON_OPEN = "<args_json>"
    _ARGS_JSON_CLOSE = "</args_json>"
    _ARGS_OPEN = "<args>"
    _ARGS_CLOSE = "</args>"
    _CDATA_OPEN = "<![CDATA["
    _CDATA_CLOSE = "]]>"

    def __init__(
        self,
        trigger_signal: str,
        allowed_tool_names: Optional[Iterable[str]] = None,
    ) -> None:
        self.trigger_signal = trigger_signal
        self.allowed_tool_names: Optional[Set[str]] = (
            set(allowed_tool_names) if allowed_tool_names is not None else None
        )
        self.finished: bool = False
        self.emitted_tool_count: int = 0

        self._state: str = "awaiting_calls_open"
        self._buf: str = ""
        self._tag_buf: str = ""

        # Current <function_call> state
        self._call_tool_name: Optional[str] = None
        self._call_emitted: bool = False
        self._call_index: Optional[int] = None
        self._call_args_done: bool = False
        self._call_args_rejected: bool = False
        self._call_pending_args_json: Optional[str] = None
        self._args_mode: str = "detect"
        self._json_tracker: Optional[_JsonObjectStreamTracker] = None

    @property
    def has_unclosed_tool_call(self) -> bool:
        """True when a tool_start was emitted but its JSON arguments object never closed."""
        return bool(
            self._call_emitted
            and self._json_tracker is not None
            and self._json_tracker.started
            and not self._json_tracker.completed
        )

    def _reset_call_state(self) -> None:
        self._call_tool_name = None
        self._call_emitted = False
        self._call_index = None
        self._call_args_done = False
        self._call_args_rejected = False
        self._call_pending_args_json = None
        self._args_mode = "detect"
        self._json_tracker = None

    def _emit_tool_start(self, events: List[Dict[str, Any]]) -> int:
        idx = self.emitted_tool_count
        self.emitted_tool_count += 1
        self._call_emitted = True
        self._call_index = idx
        events.append({
            "type": "tool_start",
            "index": idx,
            "id": f"call_{uuid.uuid4().hex}",
            "name": self._call_tool_name,
        })
        return idx

    def _emit_args_chunk(self, events: List[Dict[str, Any]], chunk: str) -> None:
        if not chunk or self._call_args_rejected:
            return
        if self._call_tool_name is not None:
            if not self._call_emitted:
                self._emit_tool_start(events)
            events.append({
                "type": "tool_args_delta",
                "index": self._call_index,
                "arguments": chunk,
            })
        else:
            self._call_pending_args_json = (self._call_pending_args_json or "") + chunk

    def _feed_json_payload(self, text: str, events: List[Dict[str, Any]]) -> None:
        if not text or self._json_tracker is None or self._call_args_rejected:
            return
        emittable = self._json_tracker.feed(text)
        if self._json_tracker.rejected:
            self._call_args_rejected = True
            self._call_pending_args_json = None
            return
        if emittable:
            self._emit_args_chunk(events, emittable)

    def _finish_args_json(self, events: List[Dict[str, Any]]) -> None:
        if self._json_tracker is not None and not self._call_args_rejected:
            if self._json_tracker.rejected:
                self._call_args_rejected = True
                self._call_pending_args_json = None
            elif self._json_tracker.is_empty_before_start:
                self._emit_args_chunk(events, "{}")
        self._call_args_done = True

    def _finalize_current_call(self, events: List[Dict[str, Any]]) -> None:
        if self._call_tool_name is not None and not self._call_emitted and not self._call_args_rejected:
            if self._call_pending_args_json is not None:
                self._emit_args_chunk(events, self._call_pending_args_json)
                self._call_pending_args_json = None
            elif not self._call_args_done:
                # Zero-argument tool call with no <args_json> / <args> block
                self._emit_args_chunk(events, "{}")
        self._reset_call_state()

    def feed(self, text: str) -> List[Dict[str, Any]]:
        """Feed newly arrived content after trigger_signal and return emitted delta events."""
        if not text or self.finished:
            return []

        self._buf += text
        events: List[Dict[str, Any]] = []

        while self._buf and not self.finished:
            if self._state == "awaiting_calls_open":
                idx = self._buf.find(self._CALLS_OPEN)
                if idx != -1:
                    self._buf = self._buf[idx + len(self._CALLS_OPEN) :]
                    self._state = "in_calls"
                    continue
                hold = _trailing_prefix_len(self._buf, self._CALLS_OPEN)
                self._buf = self._buf[-hold:] if hold else ""
                break

            if self._state == "in_calls":
                self._buf = self._buf.lstrip(" \t\r\n")
                if not self._buf:
                    break
                if self._buf.startswith(self._CALLS_CLOSE):
                    self._buf = self._buf[len(self._CALLS_CLOSE) :]
                    self.finished = True
                    self._state = "finished"
                    break
                if self._buf.startswith(self._CALL_OPEN):
                    self._buf = self._buf[len(self._CALL_OPEN) :]
                    self._reset_call_state()
                    self._state = "in_call"
                    continue
                if _is_strict_prefix_of_any(self._buf, (self._CALL_OPEN, self._CALLS_CLOSE)):
                    break
                # Tolerate stray characters between <function_call> blocks
                self._buf = self._buf[1:]
                continue

            if self._state == "in_call":
                self._buf = self._buf.lstrip(" \t\r\n")
                if not self._buf:
                    break
                if self._buf.startswith(self._TOOL_OPEN):
                    self._buf = self._buf[len(self._TOOL_OPEN) :]
                    self._tag_buf = ""
                    self._state = "in_tool"
                    continue
                if self._buf.startswith(self._ARGS_JSON_OPEN):
                    self._buf = self._buf[len(self._ARGS_JSON_OPEN) :]
                    self._args_mode = "detect"
                    self._json_tracker = _JsonObjectStreamTracker()
                    self._state = "in_args_json"
                    continue
                if self._buf.startswith(self._ARGS_OPEN):
                    self._buf = self._buf[len(self._ARGS_OPEN) :]
                    self._tag_buf = ""
                    self._state = "in_legacy_args"
                    continue
                if self._buf.startswith(self._CALL_CLOSE):
                    self._buf = self._buf[len(self._CALL_CLOSE) :]
                    self._finalize_current_call(events)
                    self._state = "in_calls"
                    continue
                if self._buf.startswith(self._CALLS_CLOSE):
                    self._finalize_current_call(events)
                    self._state = "in_calls"
                    continue
                if _is_strict_prefix_of_any(
                    self._buf,
                    (self._TOOL_OPEN, self._ARGS_JSON_OPEN, self._ARGS_OPEN, self._CALL_CLOSE, self._CALLS_CLOSE),
                ):
                    break
                self._buf = self._buf[1:]
                continue

            if self._state == "in_tool":
                idx = self._buf.find(self._TOOL_CLOSE)
                if idx != -1:
                    raw_name = _decode_xml_entities((self._tag_buf + self._buf[:idx]).strip())
                    self._buf = self._buf[idx + len(self._TOOL_CLOSE) :]
                    self._tag_buf = ""
                    if raw_name and (self.allowed_tool_names is None or raw_name in self.allowed_tool_names):
                        self._call_tool_name = raw_name
                        if self._call_pending_args_json is not None and not self._call_args_rejected:
                            pending = self._call_pending_args_json
                            self._call_pending_args_json = None
                            self._emit_args_chunk(events, pending)
                    else:
                        self._call_tool_name = None
                        self._call_args_rejected = True
                        self._call_pending_args_json = None
                    self._state = "in_call"
                    continue
                hold = _trailing_prefix_len(self._buf, self._TOOL_CLOSE)
                if hold:
                    self._tag_buf += self._buf[:-hold]
                    self._buf = self._buf[-hold:]
                else:
                    self._tag_buf += self._buf
                    self._buf = ""
                break

            if self._state == "in_args_json":
                if self._args_mode == "detect":
                    self._buf = self._buf.lstrip(" \t\r\n")
                    if not self._buf:
                        break
                    if self._buf.startswith(self._ARGS_JSON_CLOSE):
                        self._buf = self._buf[len(self._ARGS_JSON_CLOSE) :]
                        self._finish_args_json(events)
                        self._state = "in_call"
                        continue
                    if self._buf.startswith(self._CDATA_OPEN):
                        self._buf = self._buf[len(self._CDATA_OPEN) :]
                        self._args_mode = "cdata"
                        continue
                    if _is_strict_prefix_of_any(self._buf, (self._CDATA_OPEN, self._ARGS_JSON_CLOSE)):
                        break
                    self._args_mode = "plain"
                    continue

                if self._args_mode == "cdata":
                    idx = self._buf.find(self._CDATA_CLOSE)
                    if idx != -1:
                        self._feed_json_payload(self._buf[:idx], events)
                        self._buf = self._buf[idx + len(self._CDATA_CLOSE) :]
                        self._args_mode = "after_cdata"
                        continue
                    hold = _trailing_prefix_len(self._buf, self._CDATA_CLOSE)
                    safe_len = len(self._buf) - hold
                    if safe_len > 0:
                        self._feed_json_payload(self._buf[:safe_len], events)
                        self._buf = self._buf[safe_len:]
                    break

                if self._args_mode == "after_cdata":
                    self._buf = self._buf.lstrip(" \t\r\n")
                    if not self._buf:
                        break
                    if self._buf.startswith(self._CDATA_OPEN):
                        self._buf = self._buf[len(self._CDATA_OPEN) :]
                        self._args_mode = "cdata"
                        continue
                    if self._buf.startswith(self._ARGS_JSON_CLOSE):
                        self._buf = self._buf[len(self._ARGS_JSON_CLOSE) :]
                        self._finish_args_json(events)
                        self._state = "in_call"
                        continue
                    if _is_strict_prefix_of_any(self._buf, (self._CDATA_OPEN, self._ARGS_JSON_CLOSE)):
                        break
                    # Non-CDATA trailing text inside <args_json>
                    self._args_mode = "plain"
                    continue

                # self._args_mode == "plain"
                idx = self._buf.find(self._ARGS_JSON_CLOSE)
                if idx != -1:
                    self._feed_json_payload(_decode_xml_entities(self._buf[:idx]), events)
                    self._buf = self._buf[idx + len(self._ARGS_JSON_CLOSE) :]
                    self._finish_args_json(events)
                    self._state = "in_call"
                    continue
                hold_tag = _trailing_prefix_len(self._buf, self._ARGS_JSON_CLOSE)
                candidate = self._buf[:-hold_tag] if hold_tag else self._buf
                hold_entity = _trailing_incomplete_xml_entity_len(candidate)
                safe_len = len(candidate) - hold_entity
                if safe_len > 0:
                    self._feed_json_payload(_decode_xml_entities(self._buf[:safe_len]), events)
                    self._buf = self._buf[safe_len:]
                break

            if self._state == "in_legacy_args":
                idx = self._buf.find(self._ARGS_CLOSE)
                if idx != -1:
                    raw_args = self._tag_buf + self._buf[:idx]
                    self._buf = self._buf[idx + len(self._ARGS_CLOSE) :]
                    self._tag_buf = ""
                    args_dict: Dict[str, Any] = {}
                    for k, v in _LEGACY_ARG_RE.findall(raw_args):
                        args_dict[k] = _coerce_legacy_arg_value(_decode_xml_entities(v))
                    serialized = json.dumps(args_dict, ensure_ascii=False)
                    self._emit_args_chunk(events, serialized)
                    self._call_args_done = True
                    self._state = "in_call"
                    continue
                hold = _trailing_prefix_len(self._buf, self._ARGS_CLOSE)
                if hold:
                    self._tag_buf += self._buf[:-hold]
                    self._buf = self._buf[-hold:]
                else:
                    self._tag_buf += self._buf
                    self._buf = ""
                break

            break

        return events

    def finalize(self) -> List[Dict[str, Any]]:
        """Flush any buffered safe tail when the upstream stream ends."""
        events: List[Dict[str, Any]] = []
        if self._state == "in_args_json" and self._buf and not self.finished:
            if self._args_mode == "cdata":
                # Flush held `]` / `]]` characters on truncated stream
                self._feed_json_payload(self._buf, events)
                self._buf = ""
            elif self._args_mode == "plain":
                self._feed_json_payload(_decode_xml_entities(self._buf), events)
                self._buf = ""
        return events
