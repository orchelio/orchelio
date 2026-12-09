"""Execute a core `Plan` for real.

    execute(plan, messages, pool, backend, *, fmt, tests, alternatives) → Outcome

Plan kinds and what happens:
  single              call the model; stream-capable
  cascade_parallel    (one GPU) run members in the pool's order (best first) one at a time; the first
                      whose code passes the visible tests wins; all fail → the first member's output.
                      Identical outcome to the parallel evaluation ("highest-ranked passing member").
  cascade_sequential  run members cheapest first; stop at the first passing; all fail → last run
  agreement_gate      run both members; extract answers; agree → member[0]'s output, else escalation
  confidence_gate     run the member with logprobs; score ≥ theta → its output, else escalation
  vote                run all; majority answer's model, else member[0]

Failover: a BackendError on any call marks that model failed for this request and the plan falls
back to the next runnable single model from `plan.alternatives`; if a composite step fails, the composite
collapses the same way. Only when nothing runs does execute() raise BackendError (contract 502).
Context guard: models whose effective context (min of the model's maximum and the `num_ctx` we send
to Ollama) is below the request's input tokens are skipped up front.
Monitoring: every call's outcome and timings go to the `Monitor` (circuit breaker, speed correction).
Parallelism: members of parallel plans (cascade_parallel, agreement_gate, vote) run concurrently only
when `parallel=True` (the service sets it from OLLAMA_NUM_PARALLEL); otherwise one at a time, best first.
Everything decided is recorded in `Outcome.trace` for `explain`; the contract exposes only `Outcome.model`.
"""

from __future__ import annotations

import contextvars
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from orchelio_core import confidence, utility
from orchelio_core.pool import Pool
from orchelio_core.route import Plan

from . import extract
from .backend import Backend, BackendError, Chunk, Completion
from .monitor import Monitor
from .sandbox import run_tests

# Routed requests run with temperature 0 and thinking off, the decoding behind the statistics (the backend
# sends `think` only to thinking-capable models). Pass-through requests do not use this: they get
# Ollama's own defaults, as if the user had called Ollama directly.
GEN_OPTIONS = {"temperature": 0.0, "think": False}

# Per-request generation options (OpenAI fields mapped to Ollama options by app.py) — a context variable
# so that every call of one request, including composite members on worker threads, sees the same values.
_REQUEST_OPTIONS: contextvars.ContextVar[dict | None] = contextvars.ContextVar("request_options",
                                                                               default=None)


@dataclass
class Call:
    """One model invocation, for the trace."""

    mid: str
    alias: str
    ok: bool
    ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    note: str = ""


@dataclass
class Outcome:
    model: str                      # mid that produced `text`
    text: str
    kind: str                       # plan kind actually executed (after any failover collapse)
    calls: list[Call] = field(default_factory=list)
    decision: str = ""              # human-readable: "tests passed at step 1", "agreed", "escalated", ...
    escalated: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_ms: float = 0.0
    failed_models: list[str] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    alias: str = ""                 # backend name of `model`; set by finalize()

    def finalize(self, pool: Pool) -> Outcome:
        self.alias = pool.alias_of(self.model) if self.model in pool.meta_by_mid else self.model
        self.prompt_tokens = sum(c.prompt_tokens or 0 for c in self.calls)
        self.completion_tokens = sum(c.completion_tokens or 0 for c in self.calls)
        self.total_ms = sum(c.ms for c in self.calls)
        return self


class Executor:
    def __init__(self, pool: Pool, backend: Backend, *, test_timeout_s: float = 10.0,
                 monitor: Monitor | None = None, num_ctx: int | None = None, parallel: bool = False):
        self.pool = pool
        self.backend = backend
        self.test_timeout_s = test_timeout_s
        self.monitor = monitor
        self.num_ctx = num_ctx
        self.parallel = parallel
        self._context_cache: dict[str, int | None] = {}
        self.context_overrides: dict[str, int] = {}     # mid → context window declared in rules.models

    @property
    def options(self) -> dict:
        """Ollama options for the current call: measured defaults, num_ctx, then the request's own."""
        o = dict(GEN_OPTIONS)
        if self.num_ctx:
            o["num_ctx"] = int(self.num_ctx)
        o.update(_REQUEST_OPTIONS.get() or {})
        return o

    # ── public ──
    def execute(self, plan: Plan, messages: list[dict], *, fmt: str | None = None,
                tests: list[str] | None = None, options: dict | None = None) -> Outcome:
        _REQUEST_OPTIONS.set(dict(options or {}))
        fmt = fmt or plan.format or "gen"
        failed: list[str] = []
        trace: list[str] = []
        # context guard: drop models that cannot take this input before running anything
        singles_order = self._filter_context([plan.single or plan.steps[0], *plan.alternatives],
                                             plan.input_tokens, trace)
        runnable = set(singles_order) | set(self._filter_context(plan.models, plan.input_tokens, []))

        outcome: Outcome | None = None
        if plan.kind == "single":
            outcome = self._try_singles(singles_order, messages, failed, trace)
        else:
            if all(m in runnable for m in plan.models):
                try:
                    outcome = self._run_composite(plan, messages, fmt, tests, trace)
                except BackendError as e:
                    failed.append(e.model or "?")
                    trace.append(f"{plan.kind} failed at {e.model}: {e} → falling back to single models")
            else:
                missing = [m for m in plan.models if m not in runnable]
                trace.append(f"{plan.kind} skipped: {missing} cannot take {plan.input_tokens} tokens")
            if outcome is None:
                outcome = self._try_singles(singles_order, messages, failed, trace)
        if outcome is None:
            raise BackendError("no model could produce a completion for this request", kind="unavailable")
        outcome.failed_models = failed
        outcome.trace = trace + outcome.trace
        return outcome.finalize(self.pool)

    def execute_stream(self, plan: Plan, messages: list[dict], *, fmt: str | None = None,
                       tests: list[str] | None = None,
                       options: dict | None = None) -> tuple[Outcome | None, Iterator[Chunk] | None, str]:
        """Single plans stream straight from the backend: returns (None, chunks, mid). Composite plans
        must finish before their answer is known: returns (outcome, None, mid) and the caller chunks
        `outcome.text` itself."""
        _REQUEST_OPTIONS.set(dict(options or {}))
        if plan.kind != "single":
            out = self.execute(plan, messages, fmt=fmt, tests=tests, options=options)
            return out, None, out.model
        trace: list[str] = []
        for mid in self._filter_context([plan.steps[0], *plan.alternatives], plan.input_tokens, trace):
            alias = self.pool.alias_of(mid)
            try:
                gen = self.backend.chat_stream(alias, messages, options=self.options)
                first = next(gen)  # force the request so connection / model errors surface here
            except BackendError as e:
                self._observe_failure(mid, e)
                trace.append(f"{alias} failed: {e}; trying next")
                continue
            except StopIteration:
                first = Chunk(text="", done=True)

            def _chain(first_chunk: Chunk = first, rest: Iterator[Chunk] = gen,
                       m: str = mid) -> Iterator[Chunk]:
                t0 = time.perf_counter()
                last = first_chunk
                yield first_chunk
                if not first_chunk.done:
                    for ch in rest:
                        last = ch
                        yield ch
                self._observe_stream_end(m, last, (time.perf_counter() - t0) * 1000)
            return None, _chain(), mid
        raise BackendError("no model could produce a completion for this request", kind="unavailable")

    # ── helpers ──
    def _context_of(self, mid: str) -> int | None:
        """Effective context: min(model maximum, num_ctx we send). Unknown maximum → num_ctx alone."""
        if mid in self.context_overrides:
            self._context_cache[mid] = self.context_overrides[mid]
        if mid not in self._context_cache:
            try:
                self._context_cache[mid] = self.backend.model_info(self.pool.alias_of(mid)).context_length
            except BackendError:
                self._context_cache[mid] = None
        ctx = self._context_cache[mid]
        if self.num_ctx:
            return min(ctx, self.num_ctx) if ctx else self.num_ctx
        return ctx

    def _filter_context(self, mids: list[str], input_tokens: int, trace: list[str]) -> list[str]:
        out = []
        for m in mids:
            ctx = self._context_of(m)
            if ctx is not None and input_tokens > ctx:
                trace.append(f"{self.pool.alias_of(m)} skipped: context {ctx} < input {input_tokens} tokens")
                continue
            out.append(m)
        return out

    def _call(self, mid: str, messages: list[dict], *, logprobs: bool = False) -> tuple[Completion, Call]:
        alias = self.pool.alias_of(mid)
        t0 = time.perf_counter()
        try:
            c = self.backend.chat(alias, messages, options=self.options, logprobs=logprobs)
        except BackendError as e:
            e.model = e.model or mid
            self._observe_failure(mid, e)
            raise
        ms = c.total_ms if c.total_ms is not None else (time.perf_counter() - t0) * 1000
        self._observe_success(mid, c.raw, ms, c.prompt_tokens, c.completion_tokens,
                              prefill_ms=c.prefill_ms, decode_ms=c.decode_ms)
        return c, Call(mid=mid, alias=alias, ok=True, ms=ms, prompt_tokens=c.prompt_tokens,
                       completion_tokens=c.completion_tokens)

    def _call_many(self, mids: list[str], messages: list[dict]) -> dict[str, tuple[Completion, Call]]:
        """All members of a parallel plan. Concurrent only with `parallel=True`; a failing member raises
        (the caller's failover handles it), after the others have finished."""
        if not self.parallel or len(mids) < 2:
            return {m: self._call(m, messages) for m in mids}
        ctx = contextvars.copy_context()             # worker threads must see this request's options
        with ThreadPoolExecutor(max_workers=len(mids)) as ex:
            futs = {m: ex.submit(ctx.copy().run, self._call, m, messages) for m in mids}
            return {m: f.result() for m, f in futs.items()}

    # ── monitoring hooks ──
    def _observe_success(self, mid: str, raw: dict, ms: float, in_tok: int | None,
                         out_tok: int | None, prefill_ms: float | None = None,
                         decode_ms: float | None = None) -> None:
        if self.monitor is None:
            return
        # The two halves come from the neutral fields; `raw` (Ollama's own nanosecond names) is the
        # fallback so that a backend which only fills raw keeps feeding the monitor.
        if prefill_ms is None:
            pe = raw.get("prompt_eval_duration")
            prefill_ms = (pe / 1e6) if pe else None
        if decode_ms is None:
            ev = raw.get("eval_duration")
            decode_ms = (ev / 1e6) if ev else None
        base = self.pool.speed_by_name.get(self.pool.name_of(mid)) if mid in self.pool.meta_by_mid else None
        self.monitor.observe(mid, ok=True, ms=ms, prompt_tokens=in_tok, completion_tokens=out_tok,
                             prefill_ms=prefill_ms, decode_ms=decode_ms, base_rates=base)

    def _observe_failure(self, mid: str, e: BackendError) -> None:
        if self.monitor is not None:
            # A commercial API that rate-limits us says how long to wait; pass it on so the breaker
            # uses the vendor's number instead of guessing (see Monitor.observe).
            self.monitor.observe(mid, ok=False, error=f"{e.kind}: {e}",
                                 retry_after_s=getattr(e, "retry_after", None))

    def _observe_stream_end(self, mid: str, last: Chunk, ms: float) -> None:
        if not last.done:
            self._observe_success(mid, {}, ms, None, None)
            return
        raw = last.raw
        self._observe_success(mid, raw,
                              ms,
                              last.prompt_tokens if last.prompt_tokens is not None
                              else raw.get("prompt_eval_count"),
                              last.completion_tokens if last.completion_tokens is not None
                              else raw.get("eval_count"))

    def _try_singles(self, order: list[str], messages: list[dict], failed: list[str],
                     trace: list[str]) -> Outcome | None:
        if not order:
            return None
        seen = set()
        for mid in order:
            if mid in seen or mid in failed:
                continue
            seen.add(mid)
            try:
                c, call = self._call(mid, messages)
            except BackendError as e:
                failed.append(mid)
                trace.append(f"{self.pool.alias_of(mid)} failed ({e.kind}): {e}; trying next")
                continue
            note = "" if mid == order[0] else f"failover from {self.pool.alias_of(order[0])}"
            return Outcome(model=mid, text=c.text, kind="single", calls=[call], decision=note or "single")
        return None

    def _run_composite(self, plan: Plan, messages: list[dict], fmt: str, tests: list[str] | None,
                       trace: list[str]) -> Outcome:
        k = plan.kind
        if k in ("cascade_parallel", "cascade_sequential"):
            return self._run_cascade(plan, messages, tests, trace)
        if k == "agreement_gate":
            return self._run_agreement(plan, messages, fmt, trace)
        if k == "confidence_gate":
            return self._run_confidence(plan, messages, fmt, trace)
        if k == "vote":
            return self._run_vote(plan, messages, fmt, trace)
        raise ValueError(f"unknown plan kind {k!r}")

    def _run_cascade(self, plan: Plan, messages: list[dict], tests: list[str] | None,
                     trace: list[str]) -> Outcome:
        if not tests:
            raise BackendError("cascade needs visible tests", kind="backend")
        calls: list[Call] = []
        first: tuple[str, str] | None = None
        last: tuple[str, str] | None = None
        # parallel plan on a parallel-capable backend: all members at once, then the best-ranked passing one
        pre: dict[str, tuple[Completion, Call]] = {}
        if plan.kind == "cascade_parallel" and self.parallel:
            pre = self._call_many(plan.steps, messages)
        for i, mid in enumerate(plan.steps):
            c, call = pre[mid] if pre else self._call(mid, messages)
            code = extract.extract_code_block(c.text)
            res = run_tests(code, tests, timeout_s=self.test_timeout_s)
            call.note = f"tests {res.summary}"
            calls.append(call)
            trace.append(f"step {i + 1} {call.alias}: {res.summary}")
            if first is None:
                first = (mid, c.text)
            last = (mid, c.text)
            if res.passed:
                return Outcome(model=mid, text=c.text, kind=plan.kind, calls=calls,
                               decision=f"tests passed at step {i + 1}")
        # all failed: parallel → best-ranked (first) member; sequential → last run (usually the strongest)
        mid, text = first if plan.kind == "cascade_parallel" else last  # type: ignore[misc]
        return Outcome(model=mid, text=text, kind=plan.kind, calls=calls,
                       decision="no member passed the tests; using " +
                       ("the best-ranked member" if plan.kind == "cascade_parallel" else "the last member"))

    def _answer(self, text: str, fmt: str) -> str | None:
        if fmt == "gen":
            return extract.extract_gen_number(text)
        if fmt == "cls":
            return extract.extract_cls_yes_no(text)
        if fmt == "mc":
            return extract.extract_mc_letter(text, 26) or None
        return None

    def _run_agreement(self, plan: Plan, messages: list[dict], fmt: str, trace: list[str]) -> Outcome:
        a, b = plan.steps[0], plan.steps[1]
        both = self._call_many([a, b], messages)
        (ca, call_a), (cb, call_b) = both[a], both[b]
        pa, pb = self._answer(ca.text, fmt), self._answer(cb.text, fmt)
        calls = [call_a, call_b]
        if utility.preds_agree(pa, pb):
            trace.append(f"{call_a.alias} and {call_b.alias} agree on {pa!r}")
            return Outcome(model=a, text=ca.text, kind=plan.kind, calls=calls, decision="agreed")
        esc_alias = self.pool.alias_of(plan.escalation)
        trace.append(f"{call_a.alias} ({pa!r}) and {call_b.alias} ({pb!r}) disagree → {esc_alias}")
        ce, call_e = self._call(plan.escalation, messages)
        return Outcome(model=plan.escalation, text=ce.text, kind=plan.kind, calls=calls + [call_e],
                       decision="escalated (disagreement)", escalated=True)

    def _run_confidence(self, plan: Plan, messages: list[dict], fmt: str, trace: list[str]) -> Outcome:
        m = plan.steps[0]
        spec = self._conf_spec(plan, m)
        c, call = self._call(m, messages, logprobs=True)
        sc: float | None = None
        if spec is not None and c.logprobs:
            feats = confidence.features_from_logprobs(c.logprobs, "gen" if fmt == "gen" else fmt)
            sc = confidence.score(spec, feats)
        theta = plan.theta if plan.theta is not None else 0.0
        if sc is not None and sc >= theta:
            trace.append(f"{call.alias} confidence {sc:.3f} ≥ θ {theta:.3f}")
            return Outcome(model=m, text=c.text, kind=plan.kind, calls=[call], decision="confident")
        why = "no logprobs" if sc is None else f"confidence {sc:.3f} < θ {theta:.3f}"
        trace.append(f"{call.alias}: {why} → {self.pool.alias_of(plan.escalation)}")
        ce, call_e = self._call(plan.escalation, messages)
        return Outcome(model=plan.escalation, text=ce.text, kind=plan.kind, calls=[call, call_e],
                       decision=f"escalated ({why})", escalated=True)

    def _conf_spec(self, plan: Plan, mid: str) -> dict | None:
        if plan.gate:                          # the cloud sends the spec with the plan (§11.3)
            return plan.gate
        cat = plan.category
        for spec in self.pool.conf_gates.get(cat, []) if cat else []:
            if spec.get("model") == mid and spec.get("esc") == plan.escalation:
                if plan.format and spec.get("format") and spec["format"] != plan.format:
                    continue
                return spec
        return None

    def _run_vote(self, plan: Plan, messages: list[dict], fmt: str, trace: list[str]) -> Outcome:
        outs = self._call_many(list(plan.steps), messages)
        preds = {mid: self._answer(c.text, fmt) for mid, (c, _) in outs.items()}
        winner = utility.majority_pick(plan.steps, preds)
        trace.append(f"vote: {preds} → {self.pool.alias_of(winner)}")
        n_agree = sum(1 for v in preds.values() if utility.preds_agree(v, preds[winner]))
        decision = "majority" if n_agree >= 2 else "no majority; top-ranked"
        return Outcome(model=winner, text=outs[winner][0].text, kind=plan.kind,
                       calls=[call for _, call in outs.values()], decision=decision)
