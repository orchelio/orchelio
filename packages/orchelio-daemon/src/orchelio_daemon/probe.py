"""One wall-clock measurement of a streamed answer.

What a person feels when they press Enter is two numbers, and both are measured here from the outside,
with everything included — network, queue, model load, thinking, the daemon's own work:

  first_char_ms   Enter → the first visible character on screen. For a thinking model this includes the
                  whole thinking phase, because nothing is visible until it ends.
  display_cps     visible characters per second between the first and the last visible character — the
                  speed at which text appears once it has started. In characters, not tokens, because
                  characters are what is measured; a per-model characters-per-token ratio turns it into
                  a token rate when one is needed (the speed table carries that ratio).

Alongside, the raw counters the estimate formula works with: total_ms, prompt_tokens, completion_tokens
(the vendor's billed output, thinking included where the vendor counts it) and, for Ollama, load_ms.

The same measurement serves three callers: the daemon's background calibration of local models, the
cloud's LLM Monitor probing the commercial vendors, and `scripts/measure_e2e.py`, which puts "direct"
and "through the daemon" side by side under identical conditions. `probe_backend` measures through a
`Backend` (what the daemon runs); `probe_openai_sse` measures an OpenAI-compatible streaming endpoint
from the client's side (what a user's tool sees when it talks to the daemon).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass

import httpx

from .backend import Backend, BackendError, Chunk


@dataclass
class ProbeResult:
    model: str                              # what was asked for
    ok: bool
    first_char_ms: float | None = None      # send → first visible character
    total_ms: float | None = None           # send → final chunk
    display_cps: float | None = None        # visible chars / s between first and last visible char
    visible_chars: int = 0
    visible_chunks: int = 0                 # chunks that carried visible text (≈ tokens for Ollama)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None    # billed output (thinking included where counted)
    reasoning_tokens: int | None = None     # the thinking part of it, when the vendor reports one
    load_ms: float | None = None            # Ollama: load_duration of this call (cold load when > 0)
    answered_by: str | None = None          # the model that produced the answer (SSE `model` field)
    request_id: str | None = None           # X-Request-Id from an OpenAI-compatible endpoint
    error: str | None = None
    status: int | None = None               # the HTTP status behind a failure, when there was one
    retry_after_s: float | None = None      # how long the vendor asked us to wait (429)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def visible_tokens(self) -> int | None:
        """Billed output minus thinking: the tokens that were displayed (the display phase's count)."""
        if self.completion_tokens is None:
            return None
        return max(0, self.completion_tokens - (self.reasoning_tokens or 0))

    @property
    def sec_per_visible_token(self) -> float | None:
        """Display-phase seconds per token — the `b` of `time = c + in×a + out×b` — from the wall clock
        between the first and the last visible character over the tokens shown in between. Undefined
        when fewer than two visible tokens or when the display had no measurable span."""
        vis = self.visible_tokens
        if not vis or vis < 2 or self.display_cps is None or self.display_cps <= 0 or self.visible_chars <= 0:
            return None
        span_s = self.visible_chars / self.display_cps
        return span_s / vis


def measure_chunks(chunks: Iterator[Chunk], *, clock: Callable[[], float] = time.perf_counter,
                   t0: float | None = None) -> ProbeResult:
    """Consume a chunk stream and time it. `t0` is when the request was sent (default: now)."""
    t0 = clock() if t0 is None else t0
    first: float | None = None
    last: float | None = None
    chars = 0
    n_visible = 0
    prompt_tokens = completion_tokens = reasoning_tokens = None
    load_ms = None
    for c in chunks:
        now = clock()
        if c.text and c.text.strip():
            if first is None:
                first = now
            last = now
            chars += len(c.text)
            n_visible += 1
        if c.done:
            raw = c.raw or {}
            # the neutral fields first; Ollama's own names as the fallback, as the executor reads them
            prompt_tokens = c.prompt_tokens if c.prompt_tokens is not None else raw.get("prompt_eval_count")
            completion_tokens = (c.completion_tokens if c.completion_tokens is not None
                                 else raw.get("eval_count"))
            reasoning_tokens = c.reasoning_tokens
            ld = raw.get("load_duration")
            if ld is not None:
                load_ms = float(ld) / 1e6
            end = now
            break
    else:
        end = clock()
    total_ms = (end - t0) * 1000.0
    res = ProbeResult(model="", ok=True, total_ms=total_ms, visible_chars=chars, visible_chunks=n_visible,
                      prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                      reasoning_tokens=reasoning_tokens, load_ms=load_ms)
    if first is not None:
        res.first_char_ms = (first - t0) * 1000.0
        span = (last - first) if last is not None else 0.0
        # one chunk only (Google sends the whole answer at once): the display phase has no measurable
        # duration, so the rate is left undefined rather than reported as infinite
        res.display_cps = (chars / span) if span > 0 else None
    return res


def probe_backend(backend: Backend, model: str, messages: list[dict], *, options: dict | None = None,
                  clock: Callable[[], float] = time.perf_counter) -> ProbeResult:
    """Measure one streamed answer through a `Backend` (Ollama or a commercial vendor)."""
    t0 = clock()
    try:
        res = measure_chunks(backend.chat_stream(model, messages, options=options), clock=clock, t0=t0)
    except BackendError as e:
        return ProbeResult(model=model, ok=False, total_ms=(clock() - t0) * 1000.0,
                           error=f"{e.kind}: {e}", status=e.status, retry_after_s=e.retry_after)
    except httpx.HTTPError as e:
        return ProbeResult(model=model, ok=False, total_ms=(clock() - t0) * 1000.0,
                           error=f"http: {type(e).__name__}: {e}")
    res.model = model
    res.answered_by = model
    return res


def _iter_openai_sse(resp: httpx.Response) -> Iterator[Chunk]:
    """OpenAI-compatible SSE (`data: {...}` lines, `[DONE]` at the end) → neutral chunks.
    The final chunk carries the usage when the server sends one; `raw` keeps the vendor body."""
    for line in resp.iter_lines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        choices = obj.get("choices") or [{}]
        delta = (choices[0].get("delta") or {}) if choices else {}
        text = delta.get("content") or ""
        usage = obj.get("usage")
        done = bool(usage) or bool(choices and choices[0].get("finish_reason"))
        yield Chunk(text=text, done=done, raw=obj,
                    prompt_tokens=(usage or {}).get("prompt_tokens") if usage else None,
                    completion_tokens=(usage or {}).get("completion_tokens") if usage else None)
        if done:
            break


def probe_openai_sse(client: httpx.Client, base_url: str, model: str, messages: list[dict], *,
                     api_key: str | None = None, extra: dict | None = None,
                     clock: Callable[[], float] = time.perf_counter) -> ProbeResult:
    """Measure one streamed answer from an OpenAI-compatible endpoint — from the client's side.

    This is what a user's tool experiences when it talks to the daemon (`base_url` = its `/v1`), with
    the daemon's classification, selection, cloud round trip and execution all inside the clock.
    `answered_by` is read from the stream's `model` field, so a routed request (the reserved model id)
    reports which model actually answered.
    """
    body = {"model": model, "messages": messages, "stream": True, **(extra or {})}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    t0 = clock()
    answered: str | None = None
    rid: str | None = None
    try:
        with client.stream("POST", base_url.rstrip("/") + "/chat/completions", headers=headers,
                           content=json.dumps(body)) as resp:
            rid = resp.headers.get("X-Request-Id")
            if resp.status_code >= 400:
                resp.read()
                return ProbeResult(model=model, ok=False, total_ms=(clock() - t0) * 1000.0,
                                   request_id=rid, error=f"http {resp.status_code}: {resp.text[:200]}")

            def chunks() -> Iterator[Chunk]:
                nonlocal answered
                for c in _iter_openai_sse(resp):
                    if answered is None and c.raw.get("model"):
                        answered = str(c.raw["model"])
                    yield c

            res = measure_chunks(chunks(), clock=clock, t0=t0)
    except httpx.HTTPError as e:
        return ProbeResult(model=model, ok=False, total_ms=(clock() - t0) * 1000.0, request_id=rid,
                           error=f"http: {type(e).__name__}: {e}")
    res.model = model
    res.answered_by = answered
    res.request_id = rid
    return res


def median(xs: list[float]) -> float | None:
    """p50 of the non-None values (None when there are none)."""
    vals = sorted(x for x in xs if x is not None)
    if not vals:
        return None
    n = len(vals)
    return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2.0
