"""Model backend: the thing that actually runs a model. `OllamaBackend` talks to Ollama's HTTP API;
`FakeBackend` is the in-memory double the executor tests use. The executor only sees `Backend`.

Ollama specifics:
  - /api/chat with `stream` true/false; `options.temperature`, `options.num_predict`, `keep_alive`
  - qwen3-, gemma4- and deepseek-r1-family models take `think: false` (other models reject the field)
  - `logprobs: true, top_logprobs: K` returns per-token logprobs in the response
  - /api/tags = installed models, /api/ps = loaded (resident) models,
    /api/show = model info incl. context length
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx

# Models that accept `think`; routed requests send think=False. The measurements behind the table were
# made with the same list, so the models are measured the way they are routed. gemma4 is here because
# Ollama's gemma4:12b thinks by default, and without the field the thinking eats `num_predict` and a
# short-answer request comes back empty (with think=False it answers "Yes.", without it 64 tokens of
# thinking and no content). deepseek-r1 is listed because Ollama accepts the field for it, but the
# R1-0528 distill *ignores* it and thinks anyway, so that family cannot be routed without thinking and
# stays out of the table.
THINKING_MODEL_PREFIXES = ("qwen3", "gemma4", "deepseek-r1")
# Families whose thinking cannot be switched off, only dialled (Ollama accepts "low" / "medium" / "high").
# gpt-oss: without the field it thinks at its default "medium" and a 256-token short-answer request
# often comes back empty. A request for think=False is therefore sent as "low" — the quietest setting the
# model offers — and the measurements behind the table were made the same way, so the table and the
# product see the same behaviour. think=True is passed through unchanged.
THINKING_LEVEL_ONLY_PREFIXES = ("gpt-oss",)
DEFAULT_KEEP_ALIVE = "10m"
DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0)


class BackendError(Exception):
    """The backend could not produce a completion (connection, 5xx, model load failure, timeout).

    `rate_limited` comes with the two fields a commercial API gives us with it. The kind matters
    because the others mean "this model is broken" while this one means "this model is busy until a
    stated time" — the breaker treats them differently (Monitor.observe).
    """

    def __init__(self, message: str, *, model: str | None = None, kind: str = "backend",
                 status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.model = model
        # "unavailable" | "model_missing" | "timeout" | "oom" | "rate_limited" | "backend"
        self.kind = kind
        self.status = status             # the vendor's HTTP status, when there was one
        self.retry_after = retry_after   # seconds the vendor asked us to wait (rate_limited)


@dataclass
class Chunk:
    """One streamed piece of a completion.

    `prompt_tokens` / `completion_tokens` on the final chunk are the neutral names for the usage.
    Ollama's own `prompt_eval_count` / `eval_count` cannot be asked of an Anthropic or OpenAI answer,
    so a backend that is not Ollama would have to invent them. `raw` is the untouched vendor body and
    is read as a fallback for any backend that only fills it.
    """

    text: str
    done: bool = False
    raw: dict = field(default_factory=dict)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    # the part of `completion_tokens` that was thinking (billed, never shown). The speed probe needs it
    # to count the visible tokens; None when the vendor does not report one (then nothing was thinking
    # as far as we can tell).
    reasoning_tokens: int | None = None


@dataclass
class Completion:
    """A finished (non-streamed or fully collected) completion."""

    model: str
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_ms: float | None = None
    load_ms: float | None = None
    logprobs: list[dict] | None = None   # [{token, logprob, top_logprobs: [{token, logprob}]}]
    finish_reason: str = "stop"
    raw: dict = field(default_factory=dict)
    # How long reading the prompt and writing the answer took, in ms. The speed monitor needs this
    # split under neutral names: Ollama's `prompt_eval_duration` / `eval_duration` (ns) in `raw` are
    # something a commercial answer does not have. Left None by backends that cannot measure the two.
    prefill_ms: float | None = None
    decode_ms: float | None = None


@dataclass
class ModelInfo:
    name: str
    context_length: int | None = None
    parameter_size: str | None = None
    family: str | None = None


class Backend:
    """Interface. Model names are the backend's own (Ollama aliases like `qwen3:8b`)."""

    provider = "ollama"

    def list_models(self) -> list[str]:
        raise NotImplementedError

    def loaded_models(self) -> list[str]:
        raise NotImplementedError

    def version(self) -> str:
        """Backend software version ("unknown" when it cannot be read)."""
        raise NotImplementedError

    def model_info(self, model: str) -> ModelInfo:
        raise NotImplementedError

    def chat(self, model: str, messages: list[dict], *, options: dict | None = None,
             logprobs: bool = False, top_logprobs: int = 5) -> Completion:
        raise NotImplementedError

    def chat_stream(self, model: str, messages: list[dict], *,
                    options: dict | None = None) -> Iterator[Chunk]:
        raise NotImplementedError


class OllamaBackend(Backend):
    def __init__(self, base_url: str = "http://127.0.0.1:11434", *, keep_alive: str = DEFAULT_KEEP_ALIVE,
                 timeout: httpx.Timeout = DEFAULT_TIMEOUT, client: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self.keep_alive = keep_alive
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout)

    # ── inventory ──
    def list_models(self) -> list[str]:
        r = self._get("/api/tags")
        return [m["name"] for m in r.get("models", [])]

    def loaded_models(self) -> list[str]:
        r = self._get("/api/ps")
        return [m["name"] for m in r.get("models", [])]

    def version(self) -> str:
        try:
            return str(self._get("/api/version").get("version") or "unknown")
        except BackendError:
            return "unknown"

    def model_info(self, model: str) -> ModelInfo:
        r = self._post_json("/api/show", {"model": model}, model=model)
        info = r.get("model_info", {}) or {}
        ctx = next((int(v) for k, v in info.items() if k.endswith(".context_length")), None)
        details = r.get("details", {}) or {}
        return ModelInfo(name=model, context_length=ctx, parameter_size=details.get("parameter_size"),
                         family=details.get("family"))

    # ── generation ──
    def _payload(self, model: str, messages: list[dict], options: dict | None, stream: bool) -> dict:
        opts = dict(options or {})
        # `think` is a request-level field, not an Ollama option. Only thinking-capable models accept it
        # (others reject the field); when the caller does not set it, Ollama's own default applies.
        think = opts.pop("think", None)
        opts.pop("effort", None)      # reasoning effort is a commercial notion; Ollama has no such option
        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": stream,
                                   "keep_alive": self.keep_alive, "options": opts}
        if think is not None and model.startswith(THINKING_LEVEL_ONLY_PREFIXES):
            payload["think"] = "low" if not think else True
        elif think is not None and model.startswith(THINKING_MODEL_PREFIXES):
            payload["think"] = bool(think)
        return payload

    def chat(self, model: str, messages: list[dict], *, options: dict | None = None,
             logprobs: bool = False, top_logprobs: int = 5) -> Completion:
        payload = self._payload(model, messages, options, stream=False)
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = int(top_logprobs)
        t0 = time.perf_counter()
        r = self._post_json("/api/chat", payload, model=model)
        wall_ms = (time.perf_counter() - t0) * 1000
        msg = r.get("message", {}) or {}
        return Completion(
            model=model, text=msg.get("content", "") or "",
            prompt_tokens=r.get("prompt_eval_count"), completion_tokens=r.get("eval_count"),
            total_ms=(r["total_duration"] / 1e6) if r.get("total_duration") else wall_ms,
            load_ms=(r["load_duration"] / 1e6) if r.get("load_duration") else None,
            logprobs=r.get("logprobs") or msg.get("logprobs"),
            finish_reason=("length" if r.get("done_reason") == "length" else "stop"),
            raw=r,
            # the same two numbers under neutral names (Ollama reports them in nanoseconds)
            prefill_ms=(r["prompt_eval_duration"] / 1e6) if r.get("prompt_eval_duration") else None,
            decode_ms=(r["eval_duration"] / 1e6) if r.get("eval_duration") else None,
        )

    def chat_stream(self, model: str, messages: list[dict], *,
                    options: dict | None = None) -> Iterator[Chunk]:
        payload = self._payload(model, messages, options, stream=True)
        try:
            with self._client.stream("POST", "/api/chat", json=payload) as resp:
                self._raise_for_status(resp, model)
                for line in resp.iter_lines():
                    if not line:
                        continue
                    obj = _loads(line)
                    if obj is None:
                        continue
                    text = (obj.get("message", {}) or {}).get("content", "") or ""
                    done = bool(obj.get("done"))
                    # usage under neutral names on the final chunk (see Chunk's docstring)
                    yield Chunk(text=text, done=done, raw=obj,
                                prompt_tokens=obj.get("prompt_eval_count") if done else None,
                                completion_tokens=obj.get("eval_count") if done else None)
                    if done:
                        return
        except httpx.TimeoutException as e:
            raise BackendError(f"timeout talking to {model}", model=model, kind="timeout") from e
        except httpx.HTTPError as e:
            raise BackendError(f"ollama request failed: {e}", model=model, kind="unavailable") from e

    # ── http helpers ──
    def _get(self, path: str) -> dict:
        try:
            r = self._client.get(path)
        except httpx.TimeoutException as e:
            raise BackendError(f"timeout on {path}", kind="timeout") from e
        except httpx.HTTPError as e:
            raise BackendError(f"cannot reach ollama at {self.base_url}: {e}", kind="unavailable") from e
        self._raise_for_status(r, None)
        return r.json()

    def _post_json(self, path: str, payload: dict, *, model: str | None) -> dict:
        try:
            r = self._client.post(path, json=payload)
        except httpx.TimeoutException as e:
            raise BackendError(f"timeout on {path} ({model})", model=model, kind="timeout") from e
        except httpx.HTTPError as e:
            raise BackendError(f"ollama request failed: {e}", model=model, kind="unavailable") from e
        self._raise_for_status(r, model)
        return r.json()

    @staticmethod
    def _raise_for_status(r: httpx.Response, model: str | None) -> None:
        if r.status_code < 400:
            return
        body = ""
        with contextlib.suppress(Exception):  # the body is only for a better message
            body = r.read().decode("utf-8", "replace")[:300] if hasattr(r, "read") else r.text[:300]
        low = body.lower()
        if r.status_code == 404 or "not found" in low:
            raise BackendError(f"model not found: {model}", model=model, kind="model_missing")
        if "memory" in low or "out of memory" in low or "insufficient" in low:
            raise BackendError(f"not enough memory to load {model}: {body}", model=model, kind="oom")
        raise BackendError(f"ollama HTTP {r.status_code}: {body}", model=model, kind="backend")


def _loads(line: str | bytes):
    import json
    try:
        return json.loads(line)
    except (ValueError, TypeError):
        return None


class MultiBackend(Backend):
    """One `Backend` face over several real ones, picked per model.

    Local models are all served by Ollama, but commercial models need a different client each —
    Anthropic's Messages API, OpenAI's Responses API, the OpenAI-compatible endpoints of xAI and
    Google — so the choice has to be made per model. Doing it here, behind the same interface, means
    the executor and the HTTP layer call `backend.chat(model, ...)` whoever serves the model.

    `provider_of(model)` answers which vendor serves a backend-facing model name; the daemon implements
    it against the current pool, so a pool reload is picked up without rebuilding anything.
    """

    def __init__(self, backends: dict[str, Backend], *, default: Backend,
                 provider_of: Callable[[str], str] | None = None):
        self.backends = dict(backends)
        self.default = default
        self._provider_of = provider_of or (lambda _m: default.provider)

    # ── choosing ──
    def provider_of_model(self, model: str) -> str:
        try:
            return self._provider_of(model) or self.default.provider
        except Exception:                  # noqa: BLE001 - an unknown model falls back, never breaks
            return self.default.provider

    def backend_for(self, model: str) -> Backend:
        """The backend that serves this model; the default when its vendor has none configured (for
        example a commercial model whose API key is missing, which the pass-through path must report as
        a backend error rather than crash on)."""
        return self.backends.get(self.provider_of_model(model), self.default)

    @property
    def provider(self) -> str:
        """The local backend's provider. Kept for callers that have no model in hand; anything that does
        have one should ask `provider_of_model`."""
        return self.default.provider

    # ── per-model calls ──
    def model_info(self, model: str) -> ModelInfo:
        return self.backend_for(model).model_info(model)

    def chat(self, model: str, messages: list[dict], *, options: dict | None = None,
             logprobs: bool = False, top_logprobs: int = 5) -> Completion:
        return self.backend_for(model).chat(model, messages, options=options, logprobs=logprobs,
                                            top_logprobs=top_logprobs)

    def chat_stream(self, model: str, messages: list[dict], *,
                    options: dict | None = None) -> Iterator[Chunk]:
        return self.backend_for(model).chat_stream(model, messages, options=options)

    # ── fleet-wide questions ──
    def list_models(self) -> list[str]:
        """Everything any backend can serve. A commercial backend lists its models only while its API
        key is present, which is what keeps a keyless vendor's models out of the candidates."""
        out: list[str] = []
        for b in self._all():
            with contextlib.suppress(BackendError):   # one unreachable vendor must not hide the others
                out += [m for m in b.list_models() if m not in out]
        return out

    def loaded_models(self) -> list[str]:
        out: list[str] = []
        for b in self._all():
            with contextlib.suppress(BackendError):
                out += [m for m in b.loaded_models() if m not in out]
        return out

    def version(self) -> str:
        return self.default.version()

    def _all(self) -> list[Backend]:
        seen, out = set(), []
        for b in [self.default, *self.backends.values()]:
            if id(b) not in seen:
                seen.add(id(b))
                out.append(b)
        return out


class FakeBackend(Backend):
    """Scripted backend for tests: `replies[model]` is a Completion, a text, a callable(messages) → text,
    or an Exception to raise. Records every call."""

    def __init__(self, replies: dict | None = None, installed: list[str] | None = None,
                 loaded: list[str] | None = None, context: dict | None = None):
        self.replies = dict(replies or {})
        self.installed = list(installed if installed is not None else self.replies)
        self.loaded = list(loaded or [])
        self.context = dict(context or {})
        self.calls: list[tuple[str, list[dict], dict]] = []

    def list_models(self) -> list[str]:
        return list(self.installed)

    def loaded_models(self) -> list[str]:
        return list(self.loaded)

    def version(self) -> str:
        return getattr(self, "version_str", "fake")

    def model_info(self, model: str) -> ModelInfo:
        return ModelInfo(name=model, context_length=self.context.get(model))

    def _reply(self, model: str, messages: list[dict]) -> Completion:
        if model not in self.replies:
            raise BackendError(f"model not found: {model}", model=model, kind="model_missing")
        r = self.replies[model]
        if isinstance(r, Exception):
            raise r
        if callable(r):
            r = r(messages)
        if isinstance(r, Completion):
            return r
        return Completion(model=model, text=str(r), prompt_tokens=10, completion_tokens=len(str(r)) // 4,
                          total_ms=5.0)

    def chat(self, model: str, messages: list[dict], *, options: dict | None = None,
             logprobs: bool = False, top_logprobs: int = 5) -> Completion:
        self.calls.append((model, messages, {"options": options, "logprobs": logprobs}))
        if model not in self.loaded and model in self.installed:
            self.loaded.append(model)
        return self._reply(model, messages)

    def chat_stream(self, model: str, messages: list[dict], *,
                    options: dict | None = None) -> Iterator[Chunk]:
        self.calls.append((model, messages, {"options": options, "stream": True}))
        c = self._reply(model, messages)
        words = c.text.split(" ")
        for i, w in enumerate(words):
            yield Chunk(text=(w if i == 0 else " " + w), done=False)
        yield Chunk(text="", done=True,
                    raw={**c.raw, "prompt_eval_count": c.prompt_tokens, "eval_count": c.completion_tokens})
