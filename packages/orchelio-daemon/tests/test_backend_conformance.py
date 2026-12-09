"""What every `Backend` has to do, checked against each implementation.

The executor and the HTTP layer are tested against `FakeBackend`, so "the executor passes" does not
say that a real backend behaves like the others. The gaps this suite is for are all of one shape — a
field the executor reads that a backend does not fill, a failure classified differently in the
streaming path than in the non-streaming one.

Every case below runs against **all** implementations, so adding a backend means adding one entry to
`BACKENDS` and finding out immediately what it does not honour. Vendor-specific request shapes stay in
`test_commercial.py`; this file is only about the contract they share.
"""

from __future__ import annotations

import json

import httpx
import pytest

from orchelio_daemon.backend import Backend, BackendError, Chunk, Completion, FakeBackend, ModelInfo
from orchelio_daemon.commercial import (
    AnthropicMessagesBackend,
    OpenAICompatBackend,
    OpenAIResponsesBackend,
)

PROMPT = [{"role": "user", "content": "2+2?"}]

# ── one "answers 'ok' with 11 input and 7 output tokens" per implementation ───────────────────────────
# The shapes are each vendor's own (test_commercial.py checks them in detail); here they only have to
# produce a successful completion so that the shared promises can be checked.
OK_BODIES = {
    "ollama": {"message": {"content": "ok"}, "prompt_eval_count": 11, "eval_count": 7,
               "prompt_eval_duration": 100_000_000, "eval_duration": 400_000_000,
               "total_duration": 600_000_000, "done": True},
    "responses": {"status": "completed",
                  "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
                  "usage": {"input_tokens": 11, "output_tokens": 7}},
    "openai_compat": {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}},
    "messages": {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                 "usage": {"input_tokens": 11, "output_tokens": 7}},
}
SSE_BODIES = {
    "responses": ['data: {"type":"response.output_text.delta","delta":"ok"}',
                  'data: {"type":"response.completed","response":{"status":"completed",'
                  '"usage":{"input_tokens":11,"output_tokens":7}}}'],
    "openai_compat": ['data: {"choices":[{"delta":{"content":"ok"}}]}',
                      'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
                      '"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}',
                      "data: [DONE]"],
    "messages": ['data: {"type":"message_start","message":{"usage":{"input_tokens":11,'
                 '"output_tokens":1}}}',
                 'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"ok"}}',
                 'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
                 '"usage":{"output_tokens":7}}'],
}
ROWS = {
    "responses": {"name": "gpt-6.1-sol", "alias": "m", "provider": "openai", "backend": "responses",
                  "decoding": {"effort": "medium", "temperature": None}},
    "openai_compat": {"name": "grok-4.3", "alias": "m", "provider": "xai", "backend": "openai_compat",
                      "base_url": "https://api.x.ai/v1",
                      "decoding": {"effort": "low", "temperature": None}, "stream_usage": True},
    "messages": {"name": "claude-haiku-5-5", "alias": "m", "provider": "anthropic",
                 "backend": "messages", "decoding": {"effort": "medium", "temperature": None}},
}


OLLAMA_URL = "http://ollama.test"


def _transport(kind: str, *, status: int = 200, sse: bool = False, headers: dict | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if status >= 400:
            return httpx.Response(status, json={"error": "nope"}, headers=headers or {})
        if sse:
            body = "".join(f"{ln}\n" for ln in SSE_BODIES[kind])
            return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})
        # Ollama answers its own endpoints with their own shapes; a commercial backend has one URL
        if kind == "ollama":
            path = request.url.path
            if path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "m"}]})
            if path == "/api/ps":
                return httpx.Response(200, json={"models": []})
            if path == "/api/version":
                return httpx.Response(200, json={"version": "0.34.0"})
            if path == "/api/show":
                return httpx.Response(200, json={"model_info": {"general.context_length": 8192},
                                                 "details": {"parameter_size": "8B", "family": "qwen3"}})
        return httpx.Response(200, json=OK_BODIES[kind])

    # OllamaBackend asks for relative paths (`/api/chat`), so an injected client needs the base URL;
    # the commercial backends build absolute URLs themselves and do not care.
    return httpx.Client(transport=httpx.MockTransport(handler),
                        base_url=OLLAMA_URL if kind == "ollama" else "")


def _make(kind: str, **kw) -> Backend:
    """One backend of each kind, wired to a mock transport. `m` is the model name in every case."""
    if kind == "ollama":
        from orchelio_daemon.backend import OllamaBackend
        return OllamaBackend(OLLAMA_URL, client=_transport("ollama", **kw))
    if kind == "fake":
        return FakeBackend({"m": "ok"}, installed=["m"])
    cls = {"responses": OpenAIResponsesBackend, "openai_compat": OpenAICompatBackend,
           "messages": AnthropicMessagesBackend}[kind]
    return cls(ROWS[kind]["provider"], "k", {"m": ROWS[kind]}, client=_transport(kind, **kw))


REAL = ["ollama", "responses", "openai_compat", "messages"]      # talk HTTP
ALL = ["fake", *REAL]
STREAMING = ["responses", "openai_compat", "messages"]           # SSE readers (Ollama is NDJSON, below)


class TestTheSharedPromises:
    @pytest.mark.parametrize("kind", ALL)
    def test_chat_returns_text_and_usage(self, kind):
        """The executor reports `usage` from these two fields and the speed monitor needs the counts."""
        c = _make(kind).chat("m", PROMPT)
        assert isinstance(c, Completion) and c.text.strip() == "ok"
        assert c.prompt_tokens is not None and c.completion_tokens is not None
        assert c.finish_reason in ("stop", "length")

    @pytest.mark.parametrize("kind", REAL)
    def test_usage_is_the_vendors_own_numbers(self, kind):
        c = _make(kind).chat("m", PROMPT)
        assert (c.prompt_tokens, c.completion_tokens) == (11, 7)

    @pytest.mark.parametrize("kind", ALL)
    def test_model_info_answers_without_raising(self, kind):
        assert isinstance(_make(kind).model_info("m"), ModelInfo)

    @pytest.mark.parametrize("kind", ALL)
    def test_list_models_includes_the_model_it_serves(self, kind):
        assert "m" in _make(kind).list_models()

    @pytest.mark.parametrize("kind", ALL)
    def test_loaded_models_and_version_answer(self, kind):
        be = _make(kind)
        assert isinstance(be.loaded_models(), list)
        assert isinstance(be.version(), str) and be.version()

    @pytest.mark.parametrize("kind", ALL)
    def test_provider_is_a_contract_shaped_name(self, kind):
        """Contract §2: `provider` matches ^[a-z][a-z0-9_-]*$ and is at most 64 characters."""
        import re
        p = _make(kind).provider
        assert re.fullmatch(r"[a-z][a-z0-9_-]*", p) and len(p) <= 64


class TestStreamingPromises:
    @pytest.mark.parametrize("kind", STREAMING)
    def test_the_final_chunk_is_done_and_carries_the_usage(self, kind):
        """The usage travels in the chunk's own fields, not inside Ollama-named `raw` keys —
        an Anthropic or OpenAI answer has no such keys to put it in."""
        chunks = list(_make(kind, sse=True).chat_stream("m", PROMPT))
        assert all(isinstance(c, Chunk) for c in chunks)
        assert "".join(c.text for c in chunks).strip() == "ok"
        last = chunks[-1]
        assert last.done and (last.prompt_tokens, last.completion_tokens) == (11, 7)
        assert sum(1 for c in chunks if c.done) == 1          # exactly one terminal chunk

    def test_ollama_streams_and_fills_the_same_fields(self):
        """Ollama answers NDJSON rather than SSE, so it gets its own case — but it has to fill the same
        neutral fields, which is what lets the executor treat every backend alike."""
        from orchelio_daemon.backend import OllamaBackend
        lines = [json.dumps({"message": {"content": "ok"}, "done": False}),
                 json.dumps({"message": {"content": ""}, "done": True,
                             "prompt_eval_count": 11, "eval_count": 7})]

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="\n".join(lines))

        be = OllamaBackend(OLLAMA_URL, client=httpx.Client(
            transport=httpx.MockTransport(handler), base_url=OLLAMA_URL))
        chunks = list(be.chat_stream("m", PROMPT))
        assert "".join(c.text for c in chunks).strip() == "ok"
        assert chunks[-1].done and (chunks[-1].prompt_tokens, chunks[-1].completion_tokens) == (11, 7)


class TestFailurePromises:
    """Every failure the executor can act on has to arrive as a `BackendError` with a kind it knows."""

    KINDS = {"unavailable", "model_missing", "timeout", "oom", "rate_limited", "backend"}

    @pytest.mark.parametrize("kind", REAL)
    def test_a_rate_limit_is_rate_limited_in_both_paths(self, kind):
        """The breaker treats this one differently from the rest (it means busy, not broken), so both
        the streamed and the non-streamed path have to classify it the same way."""
        for sse in (False, True):
            if sse and kind == "ollama":
                continue                      # Ollama does not rate-limit; its 429 path is not special
            be = _make(kind, status=429, sse=sse, headers={"Retry-After": "5"})
            with pytest.raises(BackendError) as e:
                list(be.chat_stream("m", PROMPT)) if sse else be.chat("m", PROMPT)
            if kind != "ollama":              # Ollama maps any 4xx/5xx to its own kinds
                assert e.value.kind == "rate_limited"
                assert e.value.retry_after == 5.0

    @pytest.mark.parametrize("kind", REAL)
    def test_a_5xx_is_a_backend_error_with_a_known_kind(self, kind):
        be = _make(kind, status=503)
        with pytest.raises(BackendError) as e:
            be.chat("m", PROMPT)
        assert e.value.kind in self.KINDS
        assert e.value.kind != "rate_limited"          # not the busy case

    @pytest.mark.parametrize("kind", REAL)
    def test_a_404_says_the_model_is_missing(self, kind):
        be = _make(kind, status=404)
        with pytest.raises(BackendError) as e:
            be.chat("m", PROMPT)
        assert e.value.kind == "model_missing"

    @pytest.mark.parametrize("kind", ["responses", "openai_compat", "messages"])
    def test_a_commercial_backend_without_a_key_offers_nothing_and_says_why(self, kind):
        cls = {"responses": OpenAIResponsesBackend, "openai_compat": OpenAICompatBackend,
               "messages": AnthropicMessagesBackend}[kind]
        be = cls(ROWS[kind]["provider"], None, {"m": ROWS[kind]})
        assert be.list_models() == []                  # so routing never picks it
        with pytest.raises(BackendError) as e:
            be.chat("m", PROMPT)
        assert e.value.kind == "unavailable" and "no API key" in str(e.value)

    @pytest.mark.parametrize("kind", STREAMING)
    def test_commercial_backends_declare_they_have_no_logprobs(self, kind):
        """All four vendors answer no, so no confidence gate may be built on them."""
        assert _make(kind).supports_logprobs is False


class TestOllamaThinkField:
    """`think` is sent only to families that accept it, and families that cannot switch thinking off
    (gpt-oss) get the quietest level instead of `false` — the same rule the measurements behind the
    table applied, so the table and the product see the same behaviour."""

    @staticmethod
    def _payload(model: str, think):
        be = _make("ollama")
        return be._payload(model, [{"role": "user", "content": "hi"}], {"think": think}, stream=False)

    def test_a_thinking_model_gets_think_false_as_a_boolean(self):
        assert self._payload("qwen3:4b", False)["think"] is False
        assert self._payload("gemma4:12b", False)["think"] is False

    def test_gpt_oss_gets_low_instead_of_false(self):
        assert self._payload("gpt-oss:20b", False)["think"] == "low"

    def test_gpt_oss_keeps_think_true(self):
        assert self._payload("gpt-oss:20b", True)["think"] is True

    def test_a_non_thinking_model_never_sees_the_field(self):
        p = self._payload("llama3.2:3b", False)
        assert "think" not in p and "think" not in p["options"]

    def test_no_request_means_no_field(self):
        be = _make("ollama")
        p = be._payload("gpt-oss:20b", [{"role": "user", "content": "hi"}], {}, stream=False)
        assert "think" not in p