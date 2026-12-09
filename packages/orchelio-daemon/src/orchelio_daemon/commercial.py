"""Backends for the commercial APIs: one `Backend` per vendor family.

Three request shapes cover the first four models:
  responses       OpenAI Responses API            gpt-6.1-sol
  openai_compat   OpenAI-compatible chat/completions   grok-4.3 (api.x.ai), gemini-3.8-flash (Google)
  messages        Anthropic Messages API          claude-haiku-5-5

The request/response shapes were established against the live APIs. Three things are deliberate:

1. **The attribution values.** The product declares what it is (see USER_AGENT below): the fields tell
   the vendor who is calling, and xAI ties abuse review to the identifier rather than to the whole API
   key. They carry no personal data.
2. **No prompt cache key.** Nothing here repeats in a way a vendor could cache.
3. **Retries.** The daemon does not retry a model (contract §8): a failure becomes a `BackendError`,
   the executor moves to the next model, and the circuit breaker takes the model out for a while.
   `Retry-After` is parsed and carried on the error so that the breaker can use the vendor's own wait.

Keys never leave the machine: the daemon reads them from the environment or
`<config_dir>/providers/<vendor>` (see `Settings.provider_key`), and the cloud is never sent one.
"""

from __future__ import annotations

import email.utils
import json
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import httpx

from orchelio.branding import PACKAGE_NAME, PRODUCT_NAME, package_version

from .backend import Backend, BackendError, Chunk, Completion, ModelInfo

ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_TIMEOUT_S = 300.0        # a thinking model on a code prompt can run past a minute
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
MAX_RETRY_AFTER_S = 120.0        # beyond this the breaker's own cooldown is the better guide
ATTRIBUTION_FIELDS = {"safety_identifier", "metadata", "prompt_cache_key", "user_id", "user"}

# What the product tells the vendor about itself.
USER_AGENT = f"{PRODUCT_NAME}-Daemon/{package_version()} (local LLM router; routes end-user requests)"
CALLER_ID = f"{PACKAGE_NAME}-daemon"          # opaque, fixed, no personal data
METADATA_BASE = {"purpose": "end_user_request", "project": CALLER_ID}


@dataclass(frozen=True)
class Identity:
    """Who the vendor is told is calling, and why.

    The daemon serving a user's request and the cloud's monitor sending its fixed availability probe
    are different callers with different purposes, and both must say so truthfully — the request code
    is shared, the declaration is not. `caller_id` goes into the vendor's identifier field
    (`safety_identifier` / `user` / `metadata.user_id`), `purpose` into `metadata.purpose` where the
    vendor takes metadata, `user_agent` into the HTTP header.
    """

    user_agent: str = USER_AGENT
    caller_id: str = CALLER_ID
    purpose: str = "end_user_request"

    def metadata(self) -> dict:
        return {"purpose": self.purpose, "project": self.caller_id}


DAEMON_IDENTITY = Identity()


def _parse_duration(v: str) -> float | None:
    """'1s', '6m0s', '250ms' → seconds (the vendors' rate-limit reset headers use this form)."""
    if not v:
        return None
    total, found = 0.0, False
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", v):
        found = True
        total += float(num) * {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    if found:
        return total
    try:
        return float(v)
    except ValueError:
        return None


def retry_after_seconds(headers) -> float | None:
    """How long the vendor asked us to wait, from whichever header it used (capped)."""
    if not headers:
        return None
    get = headers.get
    ra = get("Retry-After") or get("retry-after")
    if ra:
        s = _parse_duration(str(ra).strip())
        if s is None:
            with_date = email.utils.parsedate_to_datetime(str(ra).strip())
            if with_date is not None:
                s = max(0.0, with_date.timestamp() - time.time())
        if s is not None:
            return min(s, MAX_RETRY_AFTER_S)
    # The vendors' own reset headers, named exactly as they send them. Guessing a pattern does not work:
    # OpenAI puts "reset" in the middle (`x-ratelimit-reset-requests`) and Anthropic at the end
    # (`anthropic-ratelimit-requests-reset`). The soonest of them is the wait.
    waits = []
    for k in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens",
              "anthropic-ratelimit-requests-reset", "anthropic-ratelimit-tokens-reset"):
        v = get(k) or get(k.title())
        if v:
            s = _parse_duration(str(v).strip())
            if s is not None:
                waits.append(s)
    return min(min(waits), MAX_RETRY_AFTER_S) if waits else None


def _iter_sse(resp) -> Iterator[dict]:
    """The `data: <json>` payloads of a server-sent-event stream, in order.

    `event:` lines are ignored: all three vendors repeat the event name inside the JSON (`type` for
    OpenAI and Anthropic), so reading the data lines alone is enough and keeps one reader for all.
    """
    for line in resp.iter_lines():
        if not line or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":        # OpenAI-compatible endpoints end with this
            continue
        obj = json.loads(payload) if payload[0] in "{[" else None
        if isinstance(obj, dict):
            yield obj


def _dig(d, *paths, default=None):
    """First present value among dotted paths (the vendors disagree on where usage lives)."""
    for path in paths:
        cur, ok = d, True
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok and cur is not None:
            return cur
    return default


class CommercialBackend(Backend):
    """Shared base: one vendor, the models of that vendor in this pool, one API key.

    `list_models` answers with the configured models **only while a key is present**, which is what
    keeps a keyless vendor's models out of the routing candidates (`Service.installed_mids` intersects
    the pool with what the backend reports).
    """

    provider = "commercial"
    supports_logprobs = False          # none of the four returns per-token logprobs
    backend_kind = "commercial"

    def __init__(self, provider: str, api_key: str | None, models: dict[str, dict], *,
                 timeout_s: float = DEFAULT_TIMEOUT_S, client: httpx.Client | None = None,
                 identity: Identity = DAEMON_IDENTITY):
        self.provider = provider
        self.api_key = (api_key or "").strip() or None
        self.models = dict(models)     # {alias: pool meta row}
        self.timeout_s = timeout_s
        self.identity = identity
        self._client = client or httpx.Client(timeout=httpx.Timeout(connect=10.0, read=timeout_s,
                                                                    write=30.0, pool=10.0),
                                              headers={"User-Agent": identity.user_agent})

    # ── Backend contract ──
    def list_models(self) -> list[str]:
        return sorted(self.models) if self.api_key else []

    def loaded_models(self) -> list[str]:
        """Nothing is resident for an API: there is no load time and no reload penalty."""
        return []

    def version(self) -> str:
        return self.provider

    def model_info(self, model: str) -> ModelInfo:
        meta = self.models.get(model, {})
        return ModelInfo(name=meta.get("name", model), context_length=meta.get("context_window"),
                         parameter_size=None, family=meta.get("family"))

    def chat(self, model: str, messages: list[dict], *, options: dict | None = None,
             logprobs: bool = False, top_logprobs: int = 5) -> Completion:
        # logprobs is accepted and ignored: the contract allows a backend not to have them, and
        # `supports_logprobs` already tells the planner not to build a confidence gate here.
        url, headers, body = self._request(model, messages, options or {})
        self._attribute(body, model)
        t0 = time.perf_counter()
        try:
            r = self._client.post(url, headers=headers, content=json.dumps(body))
        except httpx.TimeoutException as e:
            raise BackendError(f"timeout talking to {model}", model=model, kind="timeout") from e
        except httpx.HTTPError as e:
            raise BackendError(f"{self.provider} request failed: {e}", model=model,
                              kind="unavailable") from e
        wall_ms = (time.perf_counter() - t0) * 1000
        self._raise_for_status(r, model)
        return self._completion(model, r.json(), wall_ms)

    def chat_stream(self, model: str, messages: list[dict], *,
                    options: dict | None = None) -> Iterator[Chunk]:
        """Server-sent events → `Chunk`s, with the final one carrying the usage.

        The three vendors agree only on the SSE envelope (`data: <json>` lines); what the events are
        called and where the token counts arrive differ, so each subclass reads its own
        (`_stream_body` / `_stream_chunks`).
        """
        url, headers, body = self._request(model, messages, options or {})
        self._attribute(body, model)
        body = self._stream_body(model, body)
        try:
            with self._client.stream("POST", url, headers=headers, content=json.dumps(body)) as r:
                if r.status_code >= 400:
                    r.read()                 # a streamed error body has to be pulled before reading it
                    self._raise_for_status(r, model)
                yield from self._stream_chunks(_iter_sse(r))
        except httpx.TimeoutException as e:
            raise BackendError(f"timeout streaming from {model}", model=model, kind="timeout") from e
        except httpx.HTTPError as e:
            raise BackendError(f"{self.provider} stream failed: {e}", model=model,
                               kind="unavailable") from e

    def _stream_body(self, model: str, body: dict) -> dict:
        return {**body, "stream": True}

    def _stream_chunks(self, events: Iterator[dict]) -> Iterator[Chunk]:
        raise NotImplementedError

    def close(self) -> None:
        self._client.close()

    # ── per-vendor parts ──
    def _request(self, model: str, messages: list[dict], options: dict) -> tuple[str, dict, dict]:
        raise NotImplementedError

    def _completion(self, model: str, data: dict, wall_ms: float) -> Completion:
        raise NotImplementedError

    # ── shared helpers ──
    def _key_or_fail(self, model: str) -> str:
        if not self.api_key:
            raise BackendError(
                f"no API key for {self.provider}: run "
                f"`{PACKAGE_NAME} providers set {self.provider}`",
                model=model, kind="unavailable")
        return self.api_key

    @staticmethod
    def _split(messages: list[dict]) -> tuple[str | None, str]:
        """(system, user) — the vendors take the system part in their own field."""
        system = "\n\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
        rest = [str(m.get("content", "")) for m in messages if m.get("role") != "system"]
        return (system or None), "\n\n".join(rest)

    def _attribute(self, body: dict, model: str) -> None:
        """Add only the fields this vendor documents (guessing earns a 400) — see the module docstring."""
        who = self.identity
        for f in [x for x in (self.models.get(model, {}).get("attribution") or [])
                  if x in ATTRIBUTION_FIELDS]:
            if f == "safety_identifier":
                body["safety_identifier"] = who.caller_id[:128]
            elif f == "user":                 # older field name; xAI and Google accept it
                body["user"] = who.caller_id[:128]
            elif f == "metadata":
                body["metadata"] = dict(list(who.metadata().items())[:16])
            elif f == "user_id":              # Anthropic takes only metadata.user_id
                body.setdefault("metadata", {})["user_id"] = who.caller_id[:512]
            # prompt_cache_key is deliberately not sent: it groups similar traffic, and grouping
            # end-user prompts by a key we invent would be a guess about their content.

    def _raise_for_status(self, r: httpx.Response, model: str) -> None:
        if r.status_code < 400:
            return
        body = (r.text or "")[:300]
        kind = "unavailable" if r.status_code in RETRYABLE_STATUS else "backend"
        if r.status_code == 429:
            # Its own kind. The model is not broken, it is busy until a stated time, and the
            # breaker uses the vendor's wait rather than our fixed cooldown.
            kind = "rate_limited"
        if r.status_code in (401, 403):
            kind, body = "unavailable", f"{body} (check the API key for {self.provider})"
        if r.status_code == 404:
            kind = "model_missing"
        raise BackendError(f"{self.provider} HTTP {r.status_code}: {body}", model=model, kind=kind,
                           status=r.status_code, retry_after=retry_after_seconds(r.headers))

    @staticmethod
    def _billed_output(inp, out, reasoning, total):
        """Output tokens as the vendor bills them, i.e. including thinking.

        xAI keeps thinking out of `completion_tokens` and reports it separately; Google's compatible
        endpoint sometimes does not report it at all. Every endpoint does put it in `total_tokens`, so
        when `total - prompt` exceeds `completion` that is the billed figure. Without it Gemini's cost
        comes out about 100x too low.
        """
        billed = out
        if inp is not None and total is not None and (total - inp) > (out or 0):
            billed = total - inp
            if reasoning is None:
                reasoning = billed - (out or 0)
        elif total is None and out is not None and reasoning:
            billed = out + reasoning
        return billed, reasoning


class OpenAIResponsesBackend(CommercialBackend):
    """OpenAI Responses API: `instructions` is the system part, `input` the rest."""

    BASE = "https://api.openai.com/v1"

    def _request(self, model, messages, options):
        meta = self.models.get(model, {})
        system, user = self._split(messages)
        body: dict = {"model": meta.get("name", model), "input": user, "store": False}
        if system:
            body["instructions"] = system
        # the request's effort when the service allowed it through (pass-through and rule-based routing),
        # else the table's — the measured accuracy and cost belong to the table's effort
        effort = options.get("effort") or (meta.get("decoding") or {}).get("effort")
        if effort:
            body["reasoning"] = {"effort": effort}
        if options.get("num_predict"):
            body["max_output_tokens"] = int(options["num_predict"])
        headers = {"Authorization": f"Bearer {self._key_or_fail(model)}",
                   "Content-Type": "application/json"}
        return f"{self.BASE}/responses", headers, body

    def _stream_chunks(self, events):
        """Responses streams named events; the usage arrives with the terminal one.

        Only `response.output_text.delta` is the answer. The API also streams
        `response.reasoning_summary_text.delta`, which is the model's thinking — emitting it would put
        the thinking into the user's answer, so every other event is ignored.
        """
        inp = out = reasoning = None
        for e in events:
            kind = e.get("type")
            if kind == "response.output_text.delta":
                delta = e.get("delta") or ""
                if delta:
                    yield Chunk(text=delta)
            elif kind in ("response.completed", "response.incomplete", "response.failed"):
                usage = _dig(e, "response.usage") or {}
                inp, out = usage.get("input_tokens"), usage.get("output_tokens")
                reasoning = _dig(usage, "output_tokens_details.reasoning_tokens")
        yield Chunk(text="", done=True, prompt_tokens=inp, completion_tokens=out,
                    reasoning_tokens=reasoning)

    def _completion(self, model, data, wall_ms):
        texts = [c.get("text", "")
                 for item in (data.get("output") or []) if item.get("type") == "message"
                 for c in (item.get("content") or []) if c.get("type") == "output_text"]
        status = data.get("status", "") or ""
        reason = _dig(data, "incomplete_details.reason", default="") or ""
        inp = _dig(data, "usage.input_tokens")
        out = _dig(data, "usage.output_tokens")
        return Completion(
            model=model, text="".join(texts), prompt_tokens=inp, completion_tokens=out,
            total_ms=wall_ms,
            finish_reason=("length" if (status == "incomplete" and reason == "max_output_tokens")
                           else "stop"),
            raw=data)


class OpenAICompatBackend(CommercialBackend):
    """OpenAI-compatible chat/completions: xAI (api.x.ai) and Google's compatible endpoint.

    Google's endpoint rejects unknown fields with a 400, so nothing beyond what it
    documents is sent — this is why the fields to attach come from the model row, per vendor.
    """

    def _request(self, model, messages, options):
        meta = self.models.get(model, {})
        base = str(meta.get("base_url") or "").rstrip("/")
        if not base:
            raise BackendError(f"no base_url for {model} in the model table", model=model, kind="backend")
        system, user = self._split(messages)
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": user}]
        body: dict = {"model": meta.get("name", model), "messages": msgs, "stream": False}
        # the request's effort when the service allowed it through (pass-through and rule-based routing),
        # else the table's — the measured accuracy and cost belong to the table's effort
        effort = options.get("effort") or (meta.get("decoding") or {}).get("effort")
        if effort:
            body["reasoning_effort"] = effort
        if options.get("num_predict"):
            body["max_tokens"] = int(options["num_predict"])
        headers = {"Authorization": f"Bearer {self._key_or_fail(model)}",
                   "Content-Type": "application/json"}
        return f"{base}/chat/completions", headers, body

    def _stream_body(self, model, body):
        """`stream_options.include_usage` is what makes a compatible endpoint send the token counts in
        the stream, but **Google's endpoint answers 400 to a field it does not know** (verified with
        `safety_identifier`), so it is sent only for a model whose row opts in with
        `stream_usage: true`. A vendor that has not opted in streams the answer with no usage, which is
        reported as zeros rather than risking a failed request on a guess.
        """
        out = {**body, "stream": True}
        if (self.models.get(model) or {}).get("stream_usage"):
            out["stream_options"] = {"include_usage": True}
        return out

    def _stream_chunks(self, events):
        inp = out = reasoning = total = None
        for e in events:
            delta = _dig(e, "choices.0.delta") if isinstance(e.get("choices"), list) else None
            if isinstance(e.get("choices"), list) and e["choices"]:
                delta = (e["choices"][0] or {}).get("delta") or {}
                text = delta.get("content") or ""
                if isinstance(text, list):          # some endpoints answer in parts
                    text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
                if text:
                    yield Chunk(text=text)
            usage = e.get("usage")
            if usage:                               # the usage event comes last when it comes at all
                inp = usage.get("prompt_tokens", inp)
                out = usage.get("completion_tokens", out)
                total = usage.get("total_tokens", total)
                reasoning = (_dig(usage, "completion_tokens_details.reasoning_tokens",
                                  "reasoning_tokens") or reasoning)
        billed, reasoning = self._billed_output(inp, out, reasoning, total)
        yield Chunk(text="", done=True, prompt_tokens=inp, completion_tokens=billed,
                    reasoning_tokens=reasoning)

    def _completion(self, model, data, wall_ms):
        choice = (data.get("choices") or [{}])[0]
        content = _dig(choice, "message.content", default="") or ""
        if isinstance(content, list):          # some compatible endpoints answer in parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        inp = _dig(data, "usage.prompt_tokens")
        out = _dig(data, "usage.completion_tokens")
        reasoning = _dig(data, "usage.completion_tokens_details.reasoning_tokens",
                         "usage.reasoning_tokens")
        billed, _ = self._billed_output(inp, out, reasoning, _dig(data, "usage.total_tokens"))
        return Completion(
            model=model, text=content, prompt_tokens=inp, completion_tokens=billed, total_ms=wall_ms,
            finish_reason=("length" if choice.get("finish_reason") == "length" else "stop"),
            raw=data)


class AnthropicMessagesBackend(CommercialBackend):
    """Anthropic Messages API: `max_tokens` is required and the effort goes in `output_config`."""

    BASE = "https://api.anthropic.com/v1"
    DEFAULT_MAX_TOKENS = 4096

    def _request(self, model, messages, options):
        meta = self.models.get(model, {})
        system, user = self._split(messages)
        body: dict = {"model": meta.get("name", model),
                      "max_tokens": int(options.get("num_predict") or self.DEFAULT_MAX_TOKENS),
                      "messages": [{"role": "user", "content": user}]}
        if system:
            body["system"] = system
        # the request's effort when the service allowed it through (pass-through and rule-based routing),
        # else the table's — the measured accuracy and cost belong to the table's effort
        effort = options.get("effort") or (meta.get("decoding") or {}).get("effort")
        if effort:
            body["output_config"] = {"effort": effort}
        headers = {"x-api-key": self._key_or_fail(model), "anthropic-version": ANTHROPIC_VERSION,
                   "Content-Type": "application/json"}
        return f"{self.BASE}/messages", headers, body

    def _stream_chunks(self, events):
        """Anthropic splits the usage across two events: the input count arrives with `message_start`
        and the output count with `message_delta` at the end.

        Only `text_delta` is the answer. A thinking block streams `thinking_delta` through the same
        `content_block_delta` event, so matching on the event name alone would put the model's thinking
        into the user's answer.
        """
        inp = out = None
        for e in events:
            kind = e.get("type")
            if kind == "message_start":
                usage = _dig(e, "message.usage") or {}
                inp, out = usage.get("input_tokens"), usage.get("output_tokens")
            elif kind == "content_block_delta":
                d = e.get("delta") or {}
                if d.get("type") == "text_delta":
                    text = d.get("text") or ""
                    if text:
                        yield Chunk(text=text)
            elif kind == "message_delta":
                usage = e.get("usage") or {}
                if usage.get("output_tokens") is not None:
                    out = usage["output_tokens"]        # final, cumulative
                if usage.get("input_tokens") is not None:
                    inp = usage["input_tokens"]
        yield Chunk(text="", done=True, prompt_tokens=inp, completion_tokens=out)

    def _completion(self, model, data, wall_ms):
        texts = [b.get("text", "") for b in (data.get("content") or []) if b.get("type") == "text"]
        return Completion(
            model=model, text="".join(texts),
            prompt_tokens=_dig(data, "usage.input_tokens"),
            completion_tokens=_dig(data, "usage.output_tokens"),
            total_ms=wall_ms,
            finish_reason=("length" if data.get("stop_reason") == "max_tokens" else "stop"),
            raw=data)


BACKENDS = {"responses": OpenAIResponsesBackend,
            "openai_compat": OpenAICompatBackend,
            "messages": AnthropicMessagesBackend}


def is_commercial(meta: dict) -> bool:
    """A model row the commercial backends can serve (as opposed to a local Ollama model)."""
    return bool(meta.get("backend")) and meta.get("backend") in BACKENDS


def backends_for_pool(meta_by_mid: dict, key_of: Callable[[str], str | None], *,
                      timeout_s: float = DEFAULT_TIMEOUT_S,
                      identity: Identity = DAEMON_IDENTITY) -> dict[str, Backend]:
    """{provider: backend} for every commercial vendor present in the pool.

    One backend per vendor, holding that vendor's models and its key. A vendor with no key still gets a
    backend, because a pass-through request naming one of its models must answer "no API key for
    anthropic: run ..." rather than 404; its `list_models` stays empty so routing never picks it.
    `identity` is what the vendor is told about the caller (the daemon by default; the cloud's monitor
    passes its own).
    """
    by_provider: dict[str, dict] = {}
    for meta in meta_by_mid.values():
        kind = meta.get("backend")
        if not kind or kind not in BACKENDS:
            continue                                     # local model, or a kind we do not implement
        by_provider.setdefault(str(meta.get("provider") or ""), {})[str(meta.get("alias"))] = meta
    out: dict[str, Backend] = {}
    for provider, models in by_provider.items():
        if not provider:
            continue
        kinds = {m.get("backend") for m in models.values()}
        if len(kinds) != 1:                              # one vendor, one request shape
            continue
        cls = BACKENDS[kinds.pop()]
        out[provider] = cls(provider, key_of(provider), models, timeout_s=timeout_s, identity=identity)
    return out
