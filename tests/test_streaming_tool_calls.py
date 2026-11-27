# SPDX-License-Identifier: GPL-3.0-or-later

import asyncio
import importlib
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config_loader import ConfigLoader, FeaturesConfig  # noqa: E402
from streaming_tool_parser import IncrementalFunctionCallStreamParser  # noqa: E402


def _collect_parsed_calls(events):
    """Reassemble tool calls from emitted IncrementalFunctionCallStreamParser events."""
    calls = {}
    for ev in events:
        idx = ev["index"]
        if ev["type"] == "tool_start":
            assert idx not in calls, f"Duplicate tool_start for index {idx}"
            calls[idx] = {"id": ev["id"], "name": ev["name"], "arguments": ""}
        elif ev["type"] == "tool_args_delta":
            assert idx in calls, f"tool_args_delta before tool_start for index {idx}"
            calls[idx]["arguments"] += ev["arguments"]
    return [calls[i] for i in sorted(calls)]


def _feed_in_chunks(payload: str, chunk_size: int, trigger_signal: str, allowed_tools):
    parser = IncrementalFunctionCallStreamParser(
        trigger_signal=trigger_signal,
        allowed_tool_names=allowed_tools,
    )
    events = []
    for i in range(0, len(payload), chunk_size):
        events.extend(parser.feed(payload[i : i + chunk_size]))
    events.extend(parser.finalize())
    return parser, events


class TestIncrementalFunctionCallStreamParser:
    TRIGGER = "<Function_Ab12_Start/>"

    def test_streams_arguments_incrementally_before_closing_tags(self):
        parser = IncrementalFunctionCallStreamParser(
            trigger_signal=self.TRIGGER,
            allowed_tool_names={"reply"},
        )
        e1 = parser.feed(f"{self.TRIGGER}\n<function_calls>\n<function_call>\n<tool>reply</tool>\n<args_json><![CDATA[")
        assert e1 == []
        assert parser.emitted_tool_count == 0

        e2 = parser.feed('{"body": "你好')
        assert [ev["type"] for ev in e2] == ["tool_start", "tool_args_delta"]
        assert e2[0]["index"] == 0
        assert e2[0]["name"] == "reply"
        assert e2[0]["id"].startswith("call_")
        assert e2[1]["arguments"] == '{"body": "你好'
        assert parser.emitted_tool_count == 1
        assert parser.has_unclosed_tool_call is True
        assert parser.finished is False

        e3 = parser.feed('世界"}')
        assert e3 == [{"type": "tool_args_delta", "index": 0, "arguments": '世界"}'}]
        assert parser.has_unclosed_tool_call is False
        assert parser.finished is False

        e4 = parser.feed("]]></args_json>\n</function_call>\n</function_calls>")
        assert e4 == []
        assert parser.finished is True
        assert parser.has_unclosed_tool_call is False

    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 1000])
    def test_cdata_split_concatenation_and_embedded_xml_tags(self, chunk_size):
        inner = '{"code": "a]]>b</args_json></function_calls>"}'
        cdata_escaped = inner.replace("]]>", "]]]]><![CDATA[>")
        payload = (
            f"{self.TRIGGER}\n"
            f"<function_calls>\n"
            f"  <function_call>\n"
            f"    <tool>write_file</tool>\n"
            f"    <args_json><![CDATA[{cdata_escaped}]]></args_json>\n"
            f"  </function_call>\n"
            f"</function_calls>"
        )
        parser, events = _feed_in_chunks(payload, chunk_size, self.TRIGGER, {"write_file"})
        assert parser.finished is True
        assert parser.has_unclosed_tool_call is False
        calls = _collect_parsed_calls(events)
        assert len(calls) == 1
        assert calls[0]["name"] == "write_file"
        assert json.loads(calls[0]["arguments"]) == {"code": "a]]>b</args_json></function_calls>"}

    @pytest.mark.parametrize("chunk_size", [1, 2, 5, 1000])
    def test_non_cdata_xml_entities_and_url_ampersands(self, chunk_size):
        payload = (
            f"{self.TRIGGER}\n"
            f"<function_calls>\n"
            f"  <function_call>\n"
            f"    <tool>fetch</tool>\n"
            f"    <args_json>{{&quot;html&quot;: &quot;&lt;b&gt;A &amp; B&lt;/b&gt;&quot;, "
            f"&quot;url&quot;: &quot;https://example.com?a=1&copy=2&para=3&quot;, "
            f"&quot;zh&quot;: &quot;&#x4e2d;&#25991;&apos;s&quot;}}</args_json>\n"
            f"  </function_call>\n"
            f"</function_calls>"
        )
        parser, events = _feed_in_chunks(payload, chunk_size, self.TRIGGER, {"fetch"})
        assert parser.finished is True
        calls = _collect_parsed_calls(events)
        assert len(calls) == 1
        assert json.loads(calls[0]["arguments"]) == {
            "html": "<b>A & B</b>",
            "url": "https://example.com?a=1&copy=2&para=3",
            "zh": "中文's",
        }

    @pytest.mark.parametrize("chunk_size", [1, 4, 1000])
    def test_multiple_parallel_calls_markdown_fences_and_zero_args(self, chunk_size):
        payload = (
            f"{self.TRIGGER}\n"
            f"<function_calls>\n"
            f"  <function_call>\n"
            f"    <tool>grep</tool>\n"
            f"    <args_json>```json\n{{\"-i\": true, \"path\": \".\"}}\n```</args_json>\n"
            f"  </function_call>\n"
            f"  <function_call>\n"
            f"    <tool>now</tool>\n"
            f"    <args_json>   </args_json>\n"
            f"  </function_call>\n"
            f"  <function_call>\n"
            f"    <tool>ping</tool>\n"
            f"  </function_call>\n"
            f"</function_calls>"
        )
        parser, events = _feed_in_chunks(payload, chunk_size, self.TRIGGER, {"grep", "now", "ping"})
        assert parser.finished is True
        calls = _collect_parsed_calls(events)
        assert [c["name"] for c in calls] == ["grep", "now", "ping"]
        assert json.loads(calls[0]["arguments"]) == {"-i": True, "path": "."}
        assert json.loads(calls[1]["arguments"]) == {}
        assert json.loads(calls[2]["arguments"]) == {}

    @pytest.mark.parametrize("chunk_size", [1, 3, 1000])
    def test_out_of_order_tags_and_legacy_args_block(self, chunk_size):
        payload = (
            f"{self.TRIGGER}\n"
            f"<function_calls>\n"
            f"  <function_call>\n"
            f"    <args_json><![CDATA[{{\"city\": \"Tokyo\"}}]]></args_json>\n"
            f"    <tool>weather</tool>\n"
            f"  </function_call>\n"
            f"  <function_call>\n"
            f"    <tool>legacy</tool>\n"
            f"    <args><count>3</count><label>ok</label></args>\n"
            f"  </function_call>\n"
            f"</function_calls>"
        )
        parser, events = _feed_in_chunks(payload, chunk_size, self.TRIGGER, {"weather", "legacy"})
        assert parser.finished is True
        calls = _collect_parsed_calls(events)
        assert [c["name"] for c in calls] == ["weather", "legacy"]
        assert json.loads(calls[0]["arguments"]) == {"city": "Tokyo"}
        assert json.loads(calls[1]["arguments"]) == {"count": 3, "label": "ok"}

    def test_rejects_unknown_tool_and_non_object_json_without_emitting(self):
        payload = (
            f"{self.TRIGGER}\n"
            f"<function_calls>\n"
            f"  <function_call>\n"
            f"    <tool>hallucinated</tool>\n"
            f"    <args_json>{{\"x\": 1}}</args_json>\n"
            f"  </function_call>\n"
            f"  <function_call>\n"
            f"    <tool>valid</tool>\n"
            f"    <args_json>[1, 2, 3]</args_json>\n"
            f"  </function_call>\n"
            f"</function_calls>"
        )
        parser, events = _feed_in_chunks(payload, 5, self.TRIGGER, {"valid"})
        assert parser.finished is True
        assert parser.emitted_tool_count == 0
        assert events == []

    def test_truncation_mid_json_preserves_streamed_prefix_and_marks_unclosed(self):
        payload = (
            f"{self.TRIGGER}\n"
            f"<function_calls>\n"
            f"  <function_call>\n"
            f"    <tool>reply</tool>\n"
            f"    <args_json><![CDATA[{{\"body\": \"半截回复"
        )
        parser, events = _feed_in_chunks(payload, 4, self.TRIGGER, {"reply"})
        assert parser.finished is False
        assert parser.emitted_tool_count == 1
        assert parser.has_unclosed_tool_call is True
        calls = _collect_parsed_calls(events)
        assert calls[0]["name"] == "reply"
        assert calls[0]["arguments"] == '{"body": "半截回复'

    def test_repeated_trigger_before_function_calls(self):
        payload = (
            f"{self.TRIGGER}\nOops let me format properly.\n"
            f"{self.TRIGGER}\n"
            f"<function_calls><function_call><tool>reply</tool>"
            f"<args_json>{{\"body\": \"ok\"}}</args_json></function_call></function_calls>"
        )
        parser, events = _feed_in_chunks(payload, 6, self.TRIGGER, {"reply"})
        assert parser.finished is True
        calls = _collect_parsed_calls(events)
        assert len(calls) == 1
        assert json.loads(calls[0]["arguments"]) == {"body": "ok"}


class TestFeaturesConfigStreamFlag:
    def test_stream_tool_calls_defaults_true_and_loads_from_example(self):
        assert FeaturesConfig().stream_tool_calls is True
        assert FeaturesConfig(stream_tool_calls=False).stream_tool_calls is False
        loader = ConfigLoader(str(REPO_ROOT / "config.example.yaml"))
        cfg = loader.load_config()
        assert cfg.features.stream_tool_calls is True


@pytest.fixture
def toolify_main(monkeypatch):
    """Import main.py pointing config_loader at config.example.yaml without writing config.yaml."""
    import config_loader as cl_mod

    example_path = str(REPO_ROOT / "config.example.yaml")
    monkeypatch.setattr(cl_mod.config_loader, "config_path", example_path)
    cl_mod.config_loader._config = None

    if "main" in sys.modules:
        mod = importlib.reload(sys.modules["main"])
    else:
        mod = importlib.import_module("main")
    yield mod


class _FakeUpstreamStreamResponse:
    def __init__(self, sse_lines, status_code=200):
        self._sse_lines = sse_lines
        self.status_code = status_code

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def aiter_lines(self):
        for line in self._sse_lines:
            yield line


def _sse_content_chunk(content: str, chunk_id="chatcmpl-upstream-1", finish_reason=None):
    payload = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "delta": {"content": content} if content else {},
            "finish_reason": finish_reason,
        }],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}"


def _parse_sse_bytes(raw_chunks):
    parsed = []
    saw_done = False
    for raw in raw_chunks:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                saw_done = True
            elif body:
                parsed.append(json.loads(body))
    return parsed, saw_done


class TestStreamProxyWithFcTransform:
    def test_live_streams_tool_calls_incrementally_and_preserves_stream_id(self, toolify_main, monkeypatch):
        trigger = "<Function_Live_Start/>"
        tool = toolify_main.Tool(
            type="function",
            function=toolify_main.ToolFunction(
                name="reply",
                description="Send reply",
                parameters={"type": "object", "properties": {"body": {"type": "string"}}, "required": ["body"]},
            ),
        )
        upstream_lines = [
            _sse_content_chunk("前导思考。"),
            _sse_content_chunk(f"{trigger}\n<function_calls>\n<function_call>\n<tool>reply</tool>\n<args_json><![CDATA[{{\"body\":\"第一"),
            _sse_content_chunk("段，第二段\"}"),
            _sse_content_chunk("]]></args_json>\n</function_call>\n</function_calls>"),
            "data: [DONE]",
        ]

        monkeypatch.setattr(toolify_main.app_config.features, "stream_tool_calls", True)
        monkeypatch.setattr(toolify_main.app_config.features, "enable_fc_error_retry", False)
        monkeypatch.setattr(
            toolify_main.http_client,
            "stream",
            lambda *a, **kw: _FakeUpstreamStreamResponse(upstream_lines),
        )

        async def _run():
            out = []
            async for chunk in toolify_main.stream_proxy_with_fc_transform(
                url="http://upstream.test/v1/chat/completions",
                body={"model": "gpt-4o", "messages": [], "stream": True},
                headers={},
                model="gpt-4o",
                has_fc=True,
                trigger_signal=trigger,
                original_messages=[{"role": "user", "content": "hi"}],
                tools=[tool],
            ):
                out.append(chunk)
            return out

        raw_chunks = asyncio.run(_run())
        frames, saw_done = _parse_sse_bytes(raw_chunks)
        assert saw_done is True

        # Filter out internal token-count metadata frame
        public_frames = [f for f in frames if f.get("object") != "chat.completion.chunk.internal"]
        internal_frames = [f for f in frames if f.get("object") == "chat.completion.chunk.internal"]
        assert len(internal_frames) == 1
        assert "<function_calls>" in internal_frames[0]["_internal_fc_raw_content"]

        # All public frames share upstream's stream id
        assert {f["id"] for f in public_frames} == {"chatcmpl-upstream-1"}

        # Pre-trigger prose came out first
        content_text = "".join(
            f["choices"][0]["delta"].get("content") or ""
            for f in public_frames
            if f.get("choices")
        )
        assert content_text == "前导思考。"

        # Tool call arguments arrived across MULTIPLE delta frames, not one monolithic dump
        tc_frames = [
            f["choices"][0]["delta"]["tool_calls"][0]
            for f in public_frames
            if f.get("choices") and f["choices"][0]["delta"].get("tool_calls")
        ]
        assert len(tc_frames) >= 3  # header + at least 2 incremental arg deltas
        assert tc_frames[0]["function"]["name"] == "reply"
        assert tc_frames[0]["function"]["arguments"] == ""
        assembled_args = "".join(tc["function"].get("arguments", "") for tc in tc_frames)
        assert json.loads(assembled_args) == {"body": "第一段，第二段"}

        # Final frame has finish_reason == "tool_calls"
        assert public_frames[-1]["choices"][0]["finish_reason"] == "tool_calls"

    def test_live_stream_truncation_emits_length_finish_reason_not_tool_calls(self, toolify_main, monkeypatch):
        trigger = "<Function_Cut_Start/>"
        tool = toolify_main.Tool(
            type="function",
            function=toolify_main.ToolFunction(
                name="reply",
                description="Send reply",
                parameters={"type": "object", "properties": {"body": {"type": "string"}}},
            ),
        )
        upstream_lines = [
            _sse_content_chunk(f"{trigger}\n<function_calls><function_call><tool>reply</tool><args_json><![CDATA[{{\"body\":\"截断", chunk_id="chatcmpl-cut"),
            _sse_content_chunk("", chunk_id="chatcmpl-cut", finish_reason="length"),
            "data: [DONE]",
        ]

        monkeypatch.setattr(toolify_main.app_config.features, "stream_tool_calls", True)
        monkeypatch.setattr(toolify_main.app_config.features, "enable_fc_error_retry", False)
        monkeypatch.setattr(
            toolify_main.http_client,
            "stream",
            lambda *a, **kw: _FakeUpstreamStreamResponse(upstream_lines),
        )

        async def _run():
            out = []
            async for chunk in toolify_main.stream_proxy_with_fc_transform(
                url="http://upstream.test/v1/chat/completions",
                body={"model": "gpt-4o", "messages": [], "stream": True},
                headers={},
                model="gpt-4o",
                has_fc=True,
                trigger_signal=trigger,
                original_messages=[{"role": "user", "content": "hi"}],
                tools=[tool],
            ):
                out.append(chunk)
            return out

        frames, saw_done = _parse_sse_bytes(asyncio.run(_run()))
        assert saw_done is True
        public_frames = [f for f in frames if f.get("object") != "chat.completion.chunk.internal"]
        tc_frames = [
            f["choices"][0]["delta"]["tool_calls"][0]
            for f in public_frames
            if f.get("choices") and f["choices"][0]["delta"].get("tool_calls")
        ]
        assert "".join(tc["function"].get("arguments", "") for tc in tc_frames) == '{"body":"截断'
        assert public_frames[-1]["choices"][0]["finish_reason"] == "length"

    def test_false_trigger_without_function_calls_falls_back_to_content(self, toolify_main, monkeypatch):
        trigger = "<Function_False_Start/>"
        tool = toolify_main.Tool(
            type="function",
            function=toolify_main.ToolFunction(
                name="reply",
                description="Send reply",
                parameters={"type": "object", "properties": {"body": {"type": "string"}}},
            ),
        )
        upstream_lines = [
            _sse_content_chunk(f"{trigger} just mentioning it in prose", chunk_id="chatcmpl-false"),
            _sse_content_chunk("", chunk_id="chatcmpl-false", finish_reason="stop"),
            "data: [DONE]",
        ]

        monkeypatch.setattr(toolify_main.app_config.features, "stream_tool_calls", True)
        monkeypatch.setattr(toolify_main.app_config.features, "enable_fc_error_retry", False)
        monkeypatch.setattr(
            toolify_main.http_client,
            "stream",
            lambda *a, **kw: _FakeUpstreamStreamResponse(upstream_lines),
        )

        async def _run():
            out = []
            async for chunk in toolify_main.stream_proxy_with_fc_transform(
                url="http://upstream.test/v1/chat/completions",
                body={"model": "gpt-4o", "messages": [], "stream": True},
                headers={},
                model="gpt-4o",
                has_fc=True,
                trigger_signal=trigger,
                original_messages=[{"role": "user", "content": "hi"}],
                tools=[tool],
            ):
                out.append(chunk)
            return out

        frames, saw_done = _parse_sse_bytes(asyncio.run(_run()))
        assert saw_done is True
        content = "".join(f["choices"][0]["delta"].get("content") or "" for f in frames if f.get("choices"))
        assert trigger in content
        assert frames[-1]["choices"][0]["finish_reason"] == "stop"

    def test_defers_to_buffered_retry_when_enable_fc_error_retry_is_true(self, toolify_main, monkeypatch):
        trigger = "<Function_Retry_Start/>"
        tool = toolify_main.Tool(
            type="function",
            function=toolify_main.ToolFunction(
                name="reply",
                description="Send reply",
                parameters={"type": "object", "properties": {"body": {"type": "string"}}, "required": ["body"]},
            ),
        )
        # First stream outputs valid opening `{` then breaks JSON schema (missing required `body`)
        upstream_lines = [
            _sse_content_chunk(f"{trigger}\n<function_calls><function_call><tool>reply</tool><args_json>{{\"wrong\": 1}}</args_json></function_call></function_calls>"),
            "data: [DONE]",
        ]

        retry_called = False

        async def _fake_retry(**kwargs):
            nonlocal retry_called
            retry_called = True
            return [{"name": "reply", "args": {"body": "corrected"}}]

        monkeypatch.setattr(toolify_main.app_config.features, "stream_tool_calls", True)
        monkeypatch.setattr(toolify_main.app_config.features, "enable_fc_error_retry", True)
        monkeypatch.setattr(
            toolify_main.http_client,
            "stream",
            lambda *a, **kw: _FakeUpstreamStreamResponse(upstream_lines),
        )
        monkeypatch.setattr(toolify_main, "_attempt_streaming_fc_retry", _fake_retry)

        async def _run():
            out = []
            async for chunk in toolify_main.stream_proxy_with_fc_transform(
                url="http://upstream.test/v1/chat/completions",
                body={"model": "gpt-4o", "messages": [], "stream": True},
                headers={},
                model="gpt-4o",
                has_fc=True,
                trigger_signal=trigger,
                original_messages=[{"role": "user", "content": "hi"}],
                tools=[tool],
            ):
                out.append(chunk)
            return out

        frames, saw_done = _parse_sse_bytes(asyncio.run(_run()))
        assert saw_done is True
        assert retry_called is True
        public_frames = [f for f in frames if f.get("object") != "chat.completion.chunk.internal"]
        tc_frames = [
            f["choices"][0]["delta"]["tool_calls"][0]
            for f in public_frames
            if f.get("choices") and f["choices"][0]["delta"].get("tool_calls")
        ]
        # No broken chunk was leaked; only the corrected call was emitted
        assert len(tc_frames) == 1
        assert json.loads(tc_frames[0]["function"]["arguments"]) == {"body": "corrected"}

    def test_explicit_stream_tool_calls_false_buffers_into_single_chunk(self, toolify_main, monkeypatch):
        trigger = "<Function_Buf_Start/>"
        tool = toolify_main.Tool(
            type="function",
            function=toolify_main.ToolFunction(
                name="reply",
                description="Send reply",
                parameters={"type": "object", "properties": {"body": {"type": "string"}}},
            ),
        )
        upstream_lines = [
            _sse_content_chunk(f"{trigger}\n<function_calls><function_call><tool>reply</tool><args_json>{{\"body\":\"a"),
            _sse_content_chunk("b\"}"),
            _sse_content_chunk("</args_json></function_call></function_calls>"),
            "data: [DONE]",
        ]

        monkeypatch.setattr(toolify_main.app_config.features, "stream_tool_calls", False)
        monkeypatch.setattr(toolify_main.app_config.features, "enable_fc_error_retry", False)
        monkeypatch.setattr(
            toolify_main.http_client,
            "stream",
            lambda *a, **kw: _FakeUpstreamStreamResponse(upstream_lines),
        )

        async def _run():
            out = []
            async for chunk in toolify_main.stream_proxy_with_fc_transform(
                url="http://upstream.test/v1/chat/completions",
                body={"model": "gpt-4o", "messages": [], "stream": True},
                headers={},
                model="gpt-4o",
                has_fc=True,
                trigger_signal=trigger,
                original_messages=[{"role": "user", "content": "hi"}],
                tools=[tool],
            ):
                out.append(chunk)
            return out

        frames, saw_done = _parse_sse_bytes(asyncio.run(_run()))
        assert saw_done is True
        public_frames = [f for f in frames if f.get("object") != "chat.completion.chunk.internal"]
        tc_frames = [
            f["choices"][0]["delta"]["tool_calls"][0]
            for f in public_frames
            if f.get("choices") and f["choices"][0]["delta"].get("tool_calls")
        ]
        assert len(tc_frames) == 1
        assert json.loads(tc_frames[0]["function"]["arguments"]) == {"body": "ab"}

    def test_chat_completions_endpoint_streams_live_tool_calls_with_usage(self, toolify_main, monkeypatch):
        from fastapi.testclient import TestClient

        trigger = toolify_main.GLOBAL_TRIGGER_SIGNAL
        upstream_lines = [
            _sse_content_chunk(f"{trigger}\n<function_calls><function_call><tool>reply</tool><args_json><![CDATA[{{\"body\":\"hello ", chunk_id="chatcmpl-ep-1"),
            _sse_content_chunk("world\"}]]></args_json></function_call></function_calls>", chunk_id="chatcmpl-ep-1"),
            "data: [DONE]",
        ]

        monkeypatch.setattr(toolify_main.app_config.features, "stream_tool_calls", True)
        monkeypatch.setattr(toolify_main.app_config.features, "enable_fc_error_retry", False)
        monkeypatch.setattr(
            toolify_main.http_client,
            "stream",
            lambda *a, **kw: _FakeUpstreamStreamResponse(upstream_lines),
        )

        client = TestClient(toolify_main.app)
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sk-my-secret-key-1"},
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "say hello"}],
                "stream": True,
                "stream_options": {"include_usage": True},
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "reply",
                        "description": "Reply to user",
                        "parameters": {"type": "object", "properties": {"body": {"type": "string"}}, "required": ["body"]},
                    },
                }],
            },
        )
        assert resp.status_code == 200
        frames, saw_done = _parse_sse_bytes([resp.text])
        assert saw_done is True
        # Internal chunk must NOT leak to HTTP client
        assert all(f.get("object") != "chat.completion.chunk.internal" for f in frames)
        tc_frames = [
            f["choices"][0]["delta"]["tool_calls"][0]
            for f in frames
            if f.get("choices") and f["choices"][0]["delta"].get("tool_calls")
        ]
        assert len(tc_frames) >= 3
        assert json.loads("".join(tc["function"].get("arguments", "") for tc in tc_frames)) == {"body": "hello world"}
        usage_frames = [f for f in frames if "usage" in f]
        assert len(usage_frames) == 1
        assert usage_frames[0]["usage"]["completion_tokens"] > 0
        assert usage_frames[0]["id"] == "chatcmpl-ep-1"

