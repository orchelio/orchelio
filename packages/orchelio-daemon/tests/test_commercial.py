"""Commercial backends: the request each vendor gets, and what we read back.

Every vendor is an `httpx.MockTransport`, so these are contract tests against the shapes established
on the live APIs, with no network and no keys.
"""

from __future__ import annotations

import json

import httpx
import pytest

from orchelio_daemon.backend import BackendError
from orchelio_daemon.commercial import (
    CALLER_ID,
    MAX_RETRY_AFTER_S,
    USER_AGENT,
    AnthropicMessagesBackend,
    Identity,
    OpenAICompatBackend,
    OpenAIResponsesBackend,
    backends_for_pool,
    retry_after_seconds,
)

MSGS = [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "2+2?"}]

SOL = {"name": "gpt-6.1-sol", "alias": "gpt-6.1-sol", "provider": "openai", "backend": "responses",
       "decoding": {"effort": "medium", "temperature": None}, "context_window": 400000,
       "attribution": ["safety_identifier", "metadata", "prompt_cache_key"]}
GROK = {"name": "grok-4.3", "alias": "grok-4.3", "provider": "xai", "backend": "openai_compat",
        "base_url": "https://api.x.ai/v1", "decoding": {"effort": "low", "temperature": None},
        "attribution": ["safety_identifier"]}
GEMINI = {"name": "gemini-3.8-flash", "alias": "gemini-3.8-flash", "provider": "google",
          "backend": "openai_compat",
          "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
          "decoding": {"effort": "medium", "temperature": None}, "attribution": ["user"]}
HAIKU = {"name": "claude-haiku-5-5", "alias": "claude-haiku-5-5", "provider": "anthropic",
         "backend": "messages", "decoding": {"effort": "medium", "temperature": None},
         "attribution": ["user_id"]}


def _capture(payload: dict, status: int = 200, headers: dict | None = None):
    """A transport that records the one request it gets and answers with `payload`."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(status, json=payload, headers=headers or {})

    return httpx.Client(transport=httpx.MockTransport(handler),
                        headers={"User-Agent": USER_AGENT}), seen


class TestOpenAIResponses:
    def test_request_and_usage(self):
        client, seen = _capture({
            "status": "completed", "output": [{"type": "message", "content": [
                {"type": "output_text", "text": "4"}]}],
            "usage": {"input_tokens": 13, "output_tokens": 5}})
        be = OpenAIResponsesBackend("openai", "sk-test", {"gpt-6.1-sol": SOL}, client=client)
        c = be.chat("gpt-6.1-sol", MSGS)

        assert seen["url"] == "https://api.openai.com/v1/responses"
        assert seen["headers"]["authorization"] == "Bearer sk-test"
        # the system part goes in `instructions`, the rest in `input`
        assert seen["body"]["instructions"] == "Be terse." and seen["body"]["input"] == "2+2?"
        assert seen["body"]["reasoning"] == {"effort": "medium"}   # the measured decoding, from the table
        assert "temperature" not in seen["body"]                  # Sol answers 400 to it
        assert seen["body"]["store"] is False                     # do not leave the prompt with the vendor
        assert c.text == "4" and c.prompt_tokens == 13 and c.completion_tokens == 5
        assert c.finish_reason == "stop"

    def test_truncation_is_reported_as_length(self):
        client, _ = _capture({"status": "incomplete",
                              "incomplete_details": {"reason": "max_output_tokens"},
                              "output": [], "usage": {"input_tokens": 9, "output_tokens": 4096}})
        be = OpenAIResponsesBackend("openai", "sk-test", {"gpt-6.1-sol": SOL}, client=client)
        assert be.chat("gpt-6.1-sol", MSGS).finish_reason == "length"


class TestOpenAICompat:
    def test_xai_request_shape(self):
        client, seen = _capture({"choices": [{"message": {"content": "4"}, "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": 20, "completion_tokens": 3,
                                           "total_tokens": 23}})
        be = OpenAICompatBackend("xai", "xai-test", {"grok-4.3": GROK}, client=client)
        c = be.chat("grok-4.3", MSGS)
        assert seen["url"] == "https://api.x.ai/v1/chat/completions"
        assert seen["body"]["messages"] == [{"role": "system", "content": "Be terse."},
                                            {"role": "user", "content": "2+2?"}]
        assert seen["body"]["reasoning_effort"] == "low" and seen["body"]["stream"] is False
        assert "temperature" not in seen["body"]
        assert c.prompt_tokens == 20 and c.completion_tokens == 3

    def test_thinking_tokens_are_counted_as_billed_output(self):
        """The vendor bills thinking as output but keeps it out of `completion_tokens` (xAI) or omits it
        (Google). `total - prompt` is the billed figure; without this Gemini's cost came out ~100x low.
        """
        client, _ = _capture({"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                              "usage": {"prompt_tokens": 8, "completion_tokens": 1,
                                        "total_tokens": 86}})
        be = OpenAICompatBackend("google", "g-test", {"gemini-3.8-flash": GEMINI}, client=client)
        c = be.chat("gemini-3.8-flash", MSGS)
        assert c.completion_tokens == 78      # 86 - 8, not the reported 1
        assert c.prompt_tokens == 8

    def test_no_base_url_is_a_table_problem_not_a_crash(self):
        client, _ = _capture({})
        broken = {**GROK}
        broken.pop("base_url")
        be = OpenAICompatBackend("xai", "xai-test", {"grok-4.3": broken}, client=client)
        with pytest.raises(BackendError) as e:
            be.chat("grok-4.3", MSGS)
        assert "base_url" in str(e.value)


class TestAnthropicMessages:
    def test_request_shape_and_required_max_tokens(self):
        client, seen = _capture({"content": [{"type": "text", "text": "4"}], "stop_reason": "end_turn",
                                 "usage": {"input_tokens": 18, "output_tokens": 4}})
        be = AnthropicMessagesBackend("anthropic", "sk-ant-test", {"claude-haiku-5-5": HAIKU},
                                      client=client)
        c = be.chat("claude-haiku-5-5", MSGS)
        assert seen["url"] == "https://api.anthropic.com/v1/messages"
        assert seen["headers"]["x-api-key"] == "sk-ant-test"
        assert seen["headers"]["anthropic-version"] == "2023-06-01"
        assert seen["body"]["system"] == "Be terse."          # system is its own field, not a message
        assert seen["body"]["max_tokens"] == 4096             # required by the API
        assert seen["body"]["output_config"] == {"effort": "medium"}
        assert "temperature" not in seen["body"]              # Haiku answers 400 to it
        assert c.text == "4" and c.prompt_tokens == 18 and c.completion_tokens == 4

    def test_num_predict_becomes_max_tokens(self):
        client, seen = _capture({"content": [], "stop_reason": "max_tokens",
                                 "usage": {"input_tokens": 1, "output_tokens": 10}})
        be = AnthropicMessagesBackend("anthropic", "sk-ant-test", {"claude-haiku-5-5": HAIKU},
                                      client=client)
        assert be.chat("claude-haiku-5-5", MSGS, options={"num_predict": 10}).finish_reason == "length"
        assert seen["body"]["max_tokens"] == 10


class TestAttribution:
    """The fields that tell the vendor who is calling. The product must not claim to be the benchmark."""

    def test_the_product_declares_itself_not_the_measurement_harness(self):
        client, seen = _capture({"status": "completed", "output": [], "usage": {}})
        be = OpenAIResponsesBackend("openai", "sk-test", {"gpt-6.1-sol": SOL}, client=client)
        be.chat("gpt-6.1-sol", MSGS)
        assert seen["body"]["safety_identifier"] == CALLER_ID == "orchelio-daemon"
        assert seen["body"]["metadata"]["purpose"] == "end_user_request"
        # the harness's benchmark declaration would be a false statement from a product
        assert "benchmark" not in json.dumps(seen["body"]).lower()
        assert "benchmark" not in seen["headers"]["user-agent"].lower()
        assert "model-evaluation" not in seen["headers"]["user-agent"].lower()
        # a key we invent would group end-user prompts by a guess about their content
        assert "prompt_cache_key" not in seen["body"]

    def test_only_the_fields_a_vendor_documents_are_sent(self):
        """Google's compatible endpoint answers 400 to an unknown field, so the
        list comes from the model row rather than being sent to everyone."""
        client, seen = _capture({"choices": [{"message": {"content": "x"}}], "usage": {}})
        be = OpenAICompatBackend("google", "g-test", {"gemini-3.8-flash": GEMINI}, client=client)
        be.chat("gemini-3.8-flash", MSGS)
        assert seen["body"]["user"] == CALLER_ID            # Google takes `user`
        assert "safety_identifier" not in seen["body"]      # ...and 400s on this one
        assert "metadata" not in seen["body"]

        client2, seen2 = _capture({"content": [], "usage": {}})
        be2 = AnthropicMessagesBackend("anthropic", "k", {"claude-haiku-5-5": HAIKU}, client=client2)
        be2.chat("claude-haiku-5-5", MSGS)
        assert seen2["body"]["metadata"] == {"user_id": CALLER_ID}   # Anthropic: metadata.user_id only
        assert "safety_identifier" not in seen2["body"]


    def test_another_caller_declares_itself_in_every_field_the_vendor_takes(self):
        """The cloud's monitor sends the same request shape as the daemon but is a different caller with
        a different purpose, and must say so: the identity is a parameter, the
        request code is shared."""
        who = Identity(user_agent="Probe/1 (availability probe)", caller_id="probe-caller",
                       purpose="availability_probe")
        client, seen = _capture({"status": "completed", "output": [], "usage": {}})
        be = OpenAIResponsesBackend("openai", "sk-test", {"gpt-6.1-sol": SOL}, client=client,
                                    identity=who)
        be.chat("gpt-6.1-sol", MSGS)
        assert seen["body"]["safety_identifier"] == "probe-caller"
        assert seen["body"]["metadata"] == {"purpose": "availability_probe", "project": "probe-caller"}

        client2, seen2 = _capture({"content": [], "usage": {}})
        be2 = AnthropicMessagesBackend("anthropic", "k", {"claude-haiku-5-5": HAIKU}, client=client2,
                                       identity=who)
        be2.chat("claude-haiku-5-5", MSGS)
        assert seen2["body"]["metadata"] == {"user_id": "probe-caller"}
        # a backend that builds its own client sends the identity's User-Agent
        be3 = OpenAICompatBackend("xai", "k", {"grok-4.3": GROK}, identity=who)
        assert be3._client.headers["User-Agent"] == "Probe/1 (availability probe)"
        be3.close()
        # ...and backends_for_pool hands the identity to every vendor it builds
        made = backends_for_pool({"a": SOL, "b": HAIKU}, lambda p: "k", identity=who)
        assert {b.identity for b in made.values()} == {who}
        for b in made.values():
            b.close()


class TestKeysAndFailures:
    def test_without_a_key_the_model_is_not_offered_and_says_why(self):
        """No key must keep the model out of the candidates (empty list_models) while still giving a
        pass-through request a reason instead of a 404."""
        be = AnthropicMessagesBackend("anthropic", None, {"claude-haiku-5-5": HAIKU})
        assert be.list_models() == []
        with pytest.raises(BackendError) as e:
            be.chat("claude-haiku-5-5", MSGS)
        assert e.value.kind == "unavailable"
        assert "no API key for anthropic" in str(e.value)
        assert "providers set anthropic" in str(e.value)

    def test_with_a_key_the_models_are_offered(self):
        be = AnthropicMessagesBackend("anthropic", "k", {"claude-haiku-5-5": HAIKU})
        assert be.list_models() == ["claude-haiku-5-5"]
        assert be.loaded_models() == []            # nothing is resident for an API
        assert be.supports_logprobs is False       # none of the four returns per-token logprobs

    def test_429_is_its_own_kind_and_carries_the_wait_the_vendor_asked_for(self):
        """`rate_limited` is not `unavailable`. The others mean the model is broken; this one means
        it is busy until a stated time, and the breaker uses the vendor's number (Monitor.observe).
        The daemon itself never retries (contract §8) — it moves to the next candidate.
        """
        client, _ = _capture({"error": "rate limited"}, status=429, headers={"Retry-After": "7"})
        be = OpenAICompatBackend("xai", "k", {"grok-4.3": GROK}, client=client)
        with pytest.raises(BackendError) as e:
            be.chat("grok-4.3", MSGS)
        assert e.value.kind == "rate_limited" and e.value.status == 429
        assert e.value.retry_after == 7.0

    def test_a_5xx_stays_unavailable(self):
        """Only 429 is the busy case; a 503 is the vendor being down, which the fixed cooldown fits."""
        client, _ = _capture({"error": "overloaded"}, status=503)
        be = OpenAICompatBackend("xai", "k", {"grok-4.3": GROK}, client=client)
        with pytest.raises(BackendError) as e:
            be.chat("grok-4.3", MSGS)
        assert e.value.kind == "unavailable" and e.value.retry_after is None

    def test_a_bad_key_points_at_the_key(self):
        client, _ = _capture({"error": "invalid x-api-key"}, status=401)
        be = AnthropicMessagesBackend("anthropic", "wrong", {"claude-haiku-5-5": HAIKU}, client=client)
        with pytest.raises(BackendError) as e:
            be.chat("claude-haiku-5-5", MSGS)
        assert "check the API key for anthropic" in str(e.value)

    def test_retry_after_reads_the_vendors_duration_headers(self):
        """The header names are matched exactly, because the vendors do not agree on where "reset"
        goes: OpenAI puts it in the middle, Anthropic at the end. A pattern guess missed OpenAI's.
        """
        # plain seconds, and the duration spellings the vendors use (all under the cap below)
        assert retry_after_seconds({"Retry-After": "3"}) == 3.0
        assert retry_after_seconds({"x-ratelimit-reset-requests": "1m30s"}) == 90.0
        assert retry_after_seconds({"x-ratelimit-reset-tokens": "1s"}) == 1.0
        assert retry_after_seconds({"anthropic-ratelimit-requests-reset": "250ms"}) == 0.25
        assert retry_after_seconds({"anthropic-ratelimit-tokens-reset": "45s"}) == 45.0
        # several present → the soonest, because that is when the next attempt can succeed
        assert retry_after_seconds({"x-ratelimit-reset-requests": "6m0s",
                                    "x-ratelimit-reset-tokens": "4s"}) == 4.0
        # beyond MAX_RETRY_AFTER_S the breaker's own cooldown is the better guide, so the wait is capped
        assert retry_after_seconds({"Retry-After": "99999"}) == MAX_RETRY_AFTER_S == 120.0
        assert retry_after_seconds({"x-ratelimit-reset-requests": "6m0s"}) == MAX_RETRY_AFTER_S
        # a header that is not a reset must not be read as a wait
        assert retry_after_seconds({"x-ratelimit-limit-requests": "500"}) is None
        assert retry_after_seconds({}) is None


def _sse(lines: list[str], status: int = 200):
    """A transport that answers with a server-sent-event body, recording the request."""
    seen: dict = {}
    body = "".join(f"{ln}\n" for ln in lines)

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(status, text=body,
                              headers={"Content-Type": "text/event-stream"})

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


class TestStreaming:
    """Each vendor's SSE shape. They share only the `data: <json>` envelope."""

    def test_openai_responses_stream_and_does_not_leak_the_thinking(self):
        """`response.reasoning_summary_text.delta` is the model's thinking; emitting it would put the
        thinking into the user's answer. The usage arrives with the terminal event.
        """
        client, seen = _sse([
            'data: {"type":"response.created"}',
            'data: {"type":"response.reasoning_summary_text.delta","delta":"thinking out loud"}',
            'data: {"type":"response.output_text.delta","delta":"He"}',
            'data: {"type":"response.output_text.delta","delta":"llo"}',
            'data: {"type":"response.completed","response":{"status":"completed",'
            '"usage":{"input_tokens":13,"output_tokens":5}}}',
        ])
        be = OpenAIResponsesBackend("openai", "sk-test", {"gpt-6.1-sol": SOL}, client=client)
        chunks = list(be.chat_stream("gpt-6.1-sol", MSGS))
        assert seen["body"]["stream"] is True
        assert "".join(c.text for c in chunks) == "Hello"      # the thinking is not in the answer
        assert chunks[-1].done
        assert chunks[-1].prompt_tokens == 13 and chunks[-1].completion_tokens == 5

    def test_the_thinking_part_of_the_output_is_reported_next_to_the_billed_total(self):
        """The speed probe counts the visible tokens as billed minus thinking, so the stream's final
        chunk carries the vendor's reasoning count: OpenAI's `output_tokens_details`, xAI's
        `completion_tokens_details`, and for Google's endpoint the `total - prompt - completion` gap."""
        client, _ = _sse([
            'data: {"type":"response.output_text.delta","delta":"Hi"}',
            'data: {"type":"response.completed","response":{"status":"completed","usage":'
            '{"input_tokens":13,"output_tokens":45,"output_tokens_details":{"reasoning_tokens":40}}}}',
        ])
        be = OpenAIResponsesBackend("openai", "sk-test", {"gpt-6.1-sol": SOL}, client=client)
        last = list(be.chat_stream("gpt-6.1-sol", MSGS))[-1]
        assert (last.completion_tokens, last.reasoning_tokens) == (45, 40)

        client, _ = _sse([
            'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":20,"completion_tokens":2,"total_tokens":110}}',
            "data: [DONE]",
        ])
        be = OpenAICompatBackend("google", "k", {"gemini-3.8-flash": GEMINI}, client=client)
        last = list(be.chat_stream("gemini-3.8-flash", MSGS))[-1]
        assert (last.completion_tokens, last.reasoning_tokens) == (90, 88)

    def test_openai_compat_stream_with_usage_opted_in(self):
        client, seen = _sse([
            'data: {"choices":[{"delta":{"content":"He"},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"content":"llo"},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":20,"completion_tokens":2,"total_tokens":110}}',
            "data: [DONE]",
        ])
        be = OpenAICompatBackend("xai", "k", {"grok-4.3": {**GROK, "stream_usage": True}}, client=client)
        chunks = list(be.chat_stream("grok-4.3", MSGS))
        assert seen["body"]["stream_options"] == {"include_usage": True}
        assert "".join(c.text for c in chunks) == "Hello"
        # the billed-output correction applies to the stream too: 110 - 20, not the reported 2
        assert chunks[-1].prompt_tokens == 20 and chunks[-1].completion_tokens == 90

    def test_a_vendor_that_has_not_opted_in_is_not_sent_the_unknown_field(self):
        """Google's compatible endpoint answers 400 to a field it does not know (verified with
        `safety_identifier`), so `stream_options` is sent only where the model row opts in."""
        client, seen = _sse(['data: {"choices":[{"delta":{"content":"hi"}}]}', "data: [DONE]"])
        be = OpenAICompatBackend("google", "k", {"gemini-3.8-flash": GEMINI}, client=client)
        chunks = list(be.chat_stream("gemini-3.8-flash", MSGS))
        assert "stream_options" not in seen["body"]
        assert "".join(c.text for c in chunks) == "hi"
        assert chunks[-1].done and chunks[-1].completion_tokens is None   # no usage without the field

    def test_anthropic_stream_splits_usage_and_does_not_leak_the_thinking(self):
        """Anthropic sends the input count with `message_start` and the output count with
        `message_delta`. A thinking block streams `thinking_delta` through the same event name as the
        answer's `text_delta`, so the delta's own type has to be checked.
        """
        client, seen = _sse([
            'data: {"type":"message_start","message":{"usage":{"input_tokens":14,"output_tokens":1}}}',
            'data: {"type":"content_block_delta","delta":{"type":"thinking_delta",'
            '"thinking":"let me think"}}',
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"O"}}',
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"K"}}',
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
            '"usage":{"output_tokens":4}}',
            'data: {"type":"message_stop"}',
        ])
        be = AnthropicMessagesBackend("anthropic", "k", {"claude-haiku-5-5": HAIKU}, client=client)
        chunks = list(be.chat_stream("claude-haiku-5-5", MSGS))
        assert seen["body"]["stream"] is True
        assert "".join(c.text for c in chunks) == "OK"         # the thinking is not in the answer
        assert chunks[-1].prompt_tokens == 14                  # from message_start
        assert chunks[-1].completion_tokens == 4               # from message_delta, not the initial 1

    def test_an_error_before_the_stream_starts_is_a_backend_error(self):
        """The error body of a streamed response has to be pulled before it can be read, and the kind
        and the wait are classified the same way as for a non-streamed call (429 = rate_limited).
        """
        client, _ = _sse(['data: {"type":"response.created"}'], status=429)
        be = OpenAIResponsesBackend("openai", "k", {"gpt-6.1-sol": SOL}, client=client)
        with pytest.raises(BackendError) as e:
            list(be.chat_stream("gpt-6.1-sol", MSGS))
        assert e.value.kind == "rate_limited" and e.value.status == 429

    def test_a_connection_failure_mid_stream_is_unavailable(self):
        client, _ = _sse(['data: {"type":"response.created"}'], status=503)
        be = OpenAIResponsesBackend("openai", "k", {"gpt-6.1-sol": SOL}, client=client)
        with pytest.raises(BackendError) as e:
            list(be.chat_stream("gpt-6.1-sol", MSGS))
        assert e.value.kind == "unavailable"


class TestPassThroughWithoutAKey:
    def test_the_error_names_the_missing_key_not_just_not_installed(self):
        """Without a key the vendor offers nothing, so pass-through cannot reach the model. Reporting
        only "not installed" sends the user looking for an Ollama pull, which is the wrong thing.
        """
        from orchelio.branding import PACKAGE_NAME
        from orchelio_core.pool import Pool, model_meta_from_list
        from orchelio_daemon.service import Service, ServiceError
        from orchelio_daemon.settings import Settings

        pool = Pool(meta_by_mid=model_meta_from_list([HAIKU]), stats={}, version="c")
        svc = Service(Settings(config_dir=None), pool=pool, dispatcher=None)
        with pytest.raises(ServiceError) as e:
            svc._passthrough("rid", "claude-haiku-5-5", MSGS, False, 0.0)
        assert e.value.code == "model_not_found"
        assert "needs an API key for anthropic" in e.value.message
        assert f"{PACKAGE_NAME} providers set anthropic" in e.value.message
        # a name that is in no table at all keeps the original message
        with pytest.raises(ServiceError) as e2:
            svc._passthrough("rid", "no-such-model", MSGS, False, 0.0)
        assert "is not installed" in e2.value.message


class TestBuildingFromThePool:
    def test_one_backend_per_vendor_local_rows_ignored(self):
        meta = {"gpt-6.1-sol_medium": SOL, "grok-4.3_low": GROK, "gemini-3.8-flash_medium": GEMINI,
                "claude-haiku-5-5_medium": HAIKU,
                "Qwen3-8B": {"name": "Qwen/Qwen3-8B", "alias": "qwen3:8b", "provider": "ollama"}}
        made = backends_for_pool(meta, lambda p: "k" if p == "anthropic" else None)
        assert sorted(made) == ["anthropic", "google", "openai", "xai"]     # no "ollama"
        assert isinstance(made["openai"], OpenAIResponsesBackend)
        assert isinstance(made["xai"], OpenAICompatBackend)
        assert isinstance(made["anthropic"], AnthropicMessagesBackend)
        # a vendor with no key still gets a backend, but offers nothing
        assert made["anthropic"].list_models() == ["claude-haiku-5-5"]
        assert made["openai"].list_models() == []

    def test_a_pool_of_local_models_builds_nothing(self):
        meta = {"Qwen3-8B": {"name": "Qwen/Qwen3-8B", "alias": "qwen3:8b", "provider": "ollama"}}
        assert backends_for_pool(meta, lambda p: "k") == {}
