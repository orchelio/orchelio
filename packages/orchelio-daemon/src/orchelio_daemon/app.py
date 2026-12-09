"""HTTP layer (FastAPI): the contract's endpoints on top of `Service` (docs/contract_v1.md).

  POST /v1/chat/completions   OpenAI-compatible; extensions: priority, tests, target
  GET  /v1/models             OpenAI-compatible list: reserved id + presets + installed models
  POST /v1/route              recommendation only
  GET  /v1/explain/{id}       human-readable account of one request
  GET  /v1/stats              usage and the comparison against "always the biggest model"
  GET  /v1/status             live state of this daemon process (not a compatibility promise)
  GET  /version, GET /healthz   (operator endpoints: at the root, outside the OpenAI-compatible /v1)

OpenAI translation: Ollama messages are already OpenAI-shaped, so the request body passes through
(unknown OpenAI fields are accepted; the ones the backend does not support are dropped). Responses are
built in OpenAI's shape with `model` = the model that actually answered (contract §3).
Errors use the contract envelope for every endpoint (OpenAI SDKs surface `error.message`).
"""

from __future__ import annotations

import hmac
import json
import time
from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from orchelio.branding import HEADER_PREFIX, PRODUCT_NAME, RESERVED_MODEL_ID, package_version
from orchelio.schemas import (
    CONTRACT_VERSION,
    HTTP_STATUS,
    PRESETS,
    ChatExtensions,
    ErrorCode,
    ExplainResponse,
    HealthResponse,
    ModelList,
    ModelObject,
    ModelRef,
    RouteRequest,
    RouteResponse,
    VersionResponse,
)
from orchelio.schemas.version import BackendStatus

from .backend import BackendError, Chunk
from .records import parse_since
from .service import NO_BALANCE, Service, ServiceError, request_id_or_new
from .settings import Settings
from .usage_stats import client_family

# OpenAI Chat Completions fields we honour, and the Ollama option each maps to (contract §3). Everything
# else OpenAI defines is accepted and ignored (n, tools, response_format, logit_bias, user, …).
OPENAI_TO_OLLAMA_OPTIONS = {
    "temperature": "temperature", "top_p": "top_p", "max_tokens": "num_predict",
    "max_completion_tokens": "num_predict", "stop": "stop", "seed": "seed",
    "presence_penalty": "presence_penalty", "frequency_penalty": "frequency_penalty",
}


def requested_effort(body: dict) -> str | None:
    """The reasoning effort the caller asked for, in either OpenAI spelling.

    Chat Completions sends `reasoning_effort: "high"`, the Responses API `reasoning: {"effort": "high"}`.
    Who wins is `Service._apply_effort`: AI Routing keeps the table's effort (its measured accuracy and
    cost are for that one) and says so once; a named model or a rule's fixed model honours the caller.
    """
    value = body.get("reasoning_effort")
    if not value and isinstance(body.get("reasoning"), dict):
        value = body["reasoning"].get("effort")
    text = str(value).strip().lower() if value else ""
    return text or None


def _generation_options(body: dict) -> dict:
    out: dict = {}
    for k, opt in OPENAI_TO_OLLAMA_OPTIONS.items():
        v = body.get(k)
        if v is None:
            continue
        if k == "stop" and isinstance(v, str):
            v = [v]
        out[opt] = v
    return out


def error_response(code: str, message: str, details: dict | None = None, request_id: str | None = None):
    status = HTTP_STATUS.get(ErrorCode(code), 500) if code in ErrorCode._value2member_map_ else 500
    headers = {"X-Request-Id": request_id} if request_id else {}
    return JSONResponse({"error": {"code": code, "message": message, "details": details or {}}},
                        status_code=status, headers=headers)


def create_app(settings: Settings | None = None, service: Service | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title=PRODUCT_NAME, version=package_version(), docs_url="/docs", redoc_url=None)
    app.state.settings = settings
    app.state.service = service  # lazily built on first request when None (keeps import light)

    def svc() -> Service:
        if app.state.service is None:
            app.state.service = Service(settings)
        return app.state.service

    # ── auth (only when not loopback, contract §0) ──
    @app.middleware("http")
    async def _auth_and_request_id(request: Request, call_next):
        # one place decides this request's id: the caller's own when it sent a plain short one
        # (contract §0), else a generated one. Everything downstream — the record, the answer's id,
        # an error body — then sees the same vetted value.
        rid = request_id_or_new(request.headers.get("X-Request-Id"))
        request.state.request_id = rid
        if not settings.is_loopback and request.url.path not in ("/healthz",):
            token = settings.daemon_api_key
            got = request.headers.get("Authorization", "")
            # compare_digest: the time the comparison takes must not tell a caller how many leading
            # characters of its guess were right (bytes, so a non-ASCII header cannot raise)
            if not token or not hmac.compare_digest(got.encode(), f"Bearer {token}".encode()):
                return error_response("unauthorized",
                                      "missing or invalid daemon API key (tools pass it as api_key)",
                                      request_id=rid)
        response = await call_next(request)
        response.headers.setdefault("X-Request-Id", rid)
        # contract §11.6: where the plan came from — read back from the record the service kept
        if response.status_code < 400 and request.url.path in ("/v1/chat/completions", "/v1/route") \
                and app.state.service is not None:
            rec = app.state.service.record(response.headers.get("X-Request-Id", rid))
            # "passthrough": the request named a model itself, so there was no plan. Without it the
            # header would simply be absent, and a caller could not tell "not routed" from
            # "header missing" — the one thing someone who forgot the reserved model id needs to know.
            src = (rec.plan_source or ("passthrough" if not rec.routed else "")) if rec is not None else ""
            if src:
                response.headers[HEADER_PREFIX + "Plan-Source"] = src
            # contract §1: this answer came from the model the account chose for requests the balance
            # cannot pay, not from AI Routing — an application can watch for it without parsing anything
            if rec is not None and str(rec.fallback_reason or "").startswith(NO_BALANCE):
                response.headers[HEADER_PREFIX + "Balance"] = "empty"
        return response

    @app.exception_handler(ServiceError)
    async def _service_error(request: Request, exc: ServiceError):
        return error_response(exc.code, exc.message, exc.details, getattr(request.state, "request_id", None))

    @app.exception_handler(BackendError)
    async def _backend_error(request: Request, exc: BackendError):
        return error_response("backend_unavailable", str(exc), {"model": exc.model, "kind": exc.kind},
                              getattr(request.state, "request_id", None))

    @app.exception_handler(ValidationError)
    async def _validation_error(request: Request, exc: ValidationError):
        errs = exc.errors(include_url=False, include_context=False, include_input=False)
        about_priority = any("priority" in str(e.get("loc", ())) for e in errs)
        code = "invalid_priority" if about_priority else "invalid_request"
        details = {"errors": [{"loc": [str(x) for x in e.get("loc", ())], "msg": str(e.get("msg", ""))}
                              for e in errs]}
        return error_response(code, _validation_message(exc), details,
                              getattr(request.state, "request_id", None))

    # ── endpoints ──
    @app.get("/healthz")
    async def healthz():
        s = svc()
        try:
            models = s.backend.list_models()
            backend = BackendStatus(url=settings.ollama_url, reachable=True, models=len(models))
            status = "ok"
        except BackendError:
            backend = BackendStatus(url=settings.ollama_url, reachable=False, models=0)
            status = "degraded"
        return HealthResponse(status=status, backend=backend).model_dump()

    @app.get("/version")
    async def version():
        return VersionResponse(version=package_version(), contract_version=CONTRACT_VERSION,
                               product=PRODUCT_NAME, pool_version=svc().pool.version).model_dump()

    @app.get("/v1/status")
    async def daemon_status():
        """Live state of this daemon process: what `<cmd> status` cannot see from outside —
        breaker exclusions, plan sources since start, the cloud client's last error. Not part of the
        compatibility promise (details may change)."""
        s = svc()
        return await run_in_threadpool(s.live_status)

    @app.get("/v1/stats")
    async def stats(since: str | None = "7d"):
        """Usage and the comparison against "always the biggest model" (contract §1): the same JSON
        `<cmd> stats --json` prints. `?since=10m|24h|7d|2w|all` (default 7d)."""
        try:
            since_ts = parse_since(since)
        except ValueError as e:
            raise ServiceError("invalid_request", f"since: {e}") from e
        body = await run_in_threadpool(svc().stats, since=since_ts)
        body["since"] = since or "all"
        return body

    @app.get("/v1/models")
    async def models():
        # the reserved id, then the named presets (so tools that only offer a model picker can choose a
        # User Priority: contract §2/§3), then the installed models for pass-through.
        s = svc()
        data = [ModelObject(id=RESERVED_MODEL_ID, owned_by=RESERVED_MODEL_ID)]
        data += [ModelObject(id=f"{RESERVED_MODEL_ID}:{p}", owned_by=RESERVED_MODEL_ID) for p in PRESETS]
        # owned_by is the model's own vendor (contract §2: uniqueness is the (provider, model) pair)
        data += [ModelObject(id=a, owned_by=s.provider_of_alias(a)) for a in s.installed_aliases()]
        return ModelList(data=data).model_dump()

    @app.post("/v1/route")
    async def route(request: Request):
        body = await request.json()
        req = RouteRequest.model_validate(body)
        s = svc()
        rid, plan, _ = await run_in_threadpool(
            s.route, [m.model_dump() for m in req.messages], req.priority, rules=req.rules,
            target=req.target, max_alternatives=req.max_alternatives, request_id=request.state.request_id)
        # each recommendation carries its own vendor, so a mixed answer is unambiguous
        def _ref(mid: str) -> ModelRef:
            alias = s.pool.alias_of(mid)
            return ModelRef(provider=s.provider_of_alias(alias), model=alias)

        resp = RouteResponse(
            request_id=rid,
            model=_ref(plan.single),
            alternatives=[_ref(m) for m in plan.alternatives],
        )
        return JSONResponse(resp.model_dump(), headers={"X-Request-Id": rid})

    @app.get("/v1/explain/{request_id}")
    async def explain(request_id: str):
        s = svc()
        rec = await run_in_threadpool(s.record, request_id)
        if rec is None:
            raise ServiceError("request_not_found", f"no record for {request_id}")
        details = {"plan_kind": rec.plan_kind, "category": rec.category, "format": rec.format,
                   "input_tokens": rec.input_tokens, "single": rec.single, "alternatives": rec.alternatives,
                   "matched_rule": rec.matched_rule, "decision": rec.decision, "calls": rec.calls,
                   "trace": rec.trace, "router_ms": rec.router_ms, "classify_ms": rec.classify_ms,
                   "total_ms": rec.total_ms,
                   "error": rec.error}
        resp = ExplainResponse(request_id=request_id, summary=rec.summary(s.pool), details=details)
        return resp.model_dump()

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        if not isinstance(body, dict) or "model" not in body or "messages" not in body:
            raise ServiceError("invalid_request", "body must have 'model' and 'messages'")
        ext = ChatExtensions.model_validate(body)
        messages = _clean_messages(body["messages"])
        stream = bool(body.get("stream", False))
        s = svc()
        started = time.perf_counter()
        # Off the event loop: the service's chat is synchronous and a local answer can take minutes
        # on a CPU; run on the loop it would freeze the whole daemon — no /healthz, no /v1/stats, no
        # second user — until the model has finished. The threadpool
        # lets other requests through; the service's shared state (records, breaker, dispatcher) is
        # already lock-protected for the background calibration thread.
        rid, outcome, chunks, mid = await run_in_threadpool(
            s.chat, str(body["model"]), messages, priority=ext.priority, tests=ext.tests,
            target=ext.target, stream=stream, options=_generation_options(body),
            request_id=request.state.request_id, requested_effort=requested_effort(body),
            # only the kind of client is kept (one name from a fixed list), never the header
            client=client_family(request.headers.get("User-Agent")))
        alias = s.pool.alias_of(mid) if mid in s.pool.meta_by_mid else mid
        created = int(time.time())
        if not stream:
            return JSONResponse(_completion_json(rid, created, alias, outcome), headers={"X-Request-Id": rid})
        if chunks is None:      # composite plan: answer known; stream it in pieces
            gen = _chunks_from_text(outcome.text)
            usage = (outcome.prompt_tokens, outcome.completion_tokens)
        else:
            gen = chunks
            usage = None
        return StreamingResponse(_sse(s, rid, created, alias, gen, usage, started),
                                 media_type="text/event-stream", headers={"X-Request-Id": rid})

    return app


# ── helpers ──

def _validation_message(exc: ValidationError) -> str:
    errs = exc.errors()
    if not errs:
        return "invalid request"
    e = errs[0]
    loc = ".".join(str(x) for x in e.get("loc", ()))
    return f"{loc}: {e.get('msg', 'invalid')}" if loc else str(e.get("msg", "invalid"))


def _clean_messages(raw: Any) -> list[dict]:
    if not isinstance(raw, list) or not raw:
        raise ServiceError("invalid_request", "messages must be a non-empty list")
    out = []
    for m in raw:
        if not isinstance(m, dict) or "role" not in m:
            raise ServiceError("invalid_request", "each message needs 'role' and 'content'")
        content = m.get("content", "")
        if isinstance(content, list):  # OpenAI multi-part content: keep the text parts (v1 is text only)
            content = "".join(p.get("text", "") for p in content
                              if isinstance(p, dict) and p.get("type") == "text")
        out.append({"role": str(m["role"]), "content": str(content or "")})
    return out


def _completion_id(rid: str) -> str:
    """`chatcmpl-...` from a request id. Only the generated `req_` prefix is dropped: a caller's own id
    (contract §0) is kept whole (blind slicing would turn e.g. `live-1` into `chatcmpl-e-1`)."""
    return "chatcmpl-" + (rid[4:] if rid.startswith("req_") else rid)


def _completion_json(rid: str, created: int, alias: str, outcome) -> dict:
    pt, ct = outcome.prompt_tokens or 0, outcome.completion_tokens or 0
    return {
        "id": _completion_id(rid),
        "object": "chat.completion",
        "created": created,
        "model": alias,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": outcome.text}}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
    }


def _chunks_from_text(text: str, size: int = 24) -> Iterator[Chunk]:
    for i in range(0, len(text), size):
        yield Chunk(text=text[i:i + size], done=False)
    yield Chunk(text="", done=True)


def _sse(s: Service, rid: str, created: int, alias: str, chunks: Iterator[Chunk],
         usage: tuple[int, int] | None, started: float) -> Iterator[bytes]:
    cid = _completion_id(rid)
    n_chars = 0
    prompt_tokens = completion_tokens = None
    error = None
    ttft_ms = None

    def frame(delta: dict, finish: str | None = None, extra: dict | None = None) -> bytes:
        obj = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": alias,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if extra:
            obj.update(extra)
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()

    try:
        yield frame({"role": "assistant", "content": ""})
        for c in chunks:
            if c.text:
                if ttft_ms is None and usage is None:      # a real stream, not an answer cut in pieces
                    ttft_ms = (time.perf_counter() - started) * 1000
                n_chars += len(c.text)
                yield frame({"content": c.text})
            if c.done:
                # neutral fields first, Ollama's own raw names as the fallback (see Chunk)
                prompt_tokens = c.prompt_tokens
                completion_tokens = c.completion_tokens
                if prompt_tokens is None and c.raw:
                    prompt_tokens = c.raw.get("prompt_eval_count")
                if completion_tokens is None and c.raw:
                    completion_tokens = c.raw.get("eval_count")
                break
    except BackendError as e:
        error = str(e)
        yield frame({"content": f"\n[error: {e}]"}, finish="stop")
    if usage is not None:
        prompt_tokens, completion_tokens = usage
    pt, ct = prompt_tokens or 0, completion_tokens or 0
    yield frame({}, finish="stop", extra={"usage": {"prompt_tokens": pt, "completion_tokens": ct,
                                                    "total_tokens": pt + ct}})
    yield b"data: [DONE]\n\n"
    s.finish_stream(rid, text_len=n_chars, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    started=started, error=error, ttft_ms=ttft_ms)
