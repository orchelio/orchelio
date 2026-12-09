"""What one model costs and how long it takes, and the small helpers the daemon needs after models
have answered.

    cost    … in_tok · cost_in / 1e6 + out_tok · cost_out / 1e6   (proxy units locally, USD commercially)
    time    … c + in_tok · sec_per_in_token + out_tok · sec_per_out_token  [s], from the measured speed
              table (c = overhead_ms / 1000, the per-request constant of a commercial API; 0 for local)

The *selection* — building the candidate table and ranking it — is not in this package: it runs on the
cloud, and the daemon only ever receives the resulting plan (contract §11). What stays here is what the
daemon shows the user (the savings in `stats`, the time estimates in `rules init`) and what the executor
decides after the answers are in (agreement, majority).

Everything here is a pure function over plain dicts. Loading those dicts is `pool.py`'s job.
"""

from __future__ import annotations

STATS_MIN_N = 50              # (category × format) stats need this many samples, else category stats
CATEGORY_TASK = {"MATH": "gen", "CODE": "code", "NLP": "cls", "GENERAL": "mc", "SCIENCE": "mc"}
CHARS_PER_TOKEN = 4.0         # input chars → tokens (same convention as the evaluator's cost)
DATASET_FORMAT = {"MMLU": "mc", "GLUE": "cls", "GSM8K": "gen", "EvalPlus_HumanEval": "code",
                  "EvalPlus_MBPP": "code", "MBPP_Full": "code"}


def format_of_dataset(ds_key: str) -> str:
    """Dataset's nominal output format (evaluation only; production infers from the prompt)."""
    return DATASET_FORMAT.get(ds_key, "gen")


# ── priority

def normalize_priority(priority: dict) -> tuple[float, float, float]:
    """{'quality': 8, 'cost': 2, 'speed': 0} → (0.8, 0.2, 0.0). All-zero means quality only."""
    q = float(priority.get("quality", 0))
    c = float(priority.get("cost", 0))
    s = float(priority.get("speed", 0))
    total = q + c + s
    if total <= 0:
        return 1.0, 0.0, 0.0
    return q / total, c / total, s / total


# ── answer comparison (agreement gates / votes)

def norm_pred(p) -> str | None:
    """Normalise a prediction string for equality. Extraction failures ('', '-1', 'nan') → None."""
    if p is None:
        return None
    s = str(p).strip()
    if s in ("", "-1", "nan", "None"):
        return None
    try:
        v = float(s.replace(",", ""))
        return repr(round(v, 6))
    except ValueError:
        return s


def preds_agree(a, b) -> bool:
    na, nb = norm_pred(a), norm_pred(b)
    return na is not None and na == nb


def majority_pick(members: list[str], preds: dict) -> str:
    """Majority vote: the highest-ranked member that agrees with another; else members[0]."""
    normed = {m: norm_pred(preds.get(m)) for m in members}
    for m in members:
        if normed[m] is None:
            continue
        if any(normed[o] == normed[m] for o in members if o != m):
            return m
    return members[0]


# ── statistics lookup

def resolve_stats(stats: dict, stats_by_format: dict | None, category: str, fmt: str | None) -> dict:
    """(category, format) stats if present and well-sampled, else category stats."""
    if fmt and stats_by_format:
        s = stats_by_format.get(category, {}).get(fmt)
        if s:
            n = max((v.get("count", 0) for v in s.values()), default=0)
            if n >= STATS_MIN_N:
                return s
    return stats.get(category, {})


def expected_out_tokens(model_name: str, category: str, by_task: dict, default: float = 64.0,
                        fmt: str | None = None) -> float:
    """Expected completion length. By format if known, else by the category's default task type.

    A model without a row for this task (typically one declared in `rules.models`, which has no
    measurements at all) gets the median of every model's length for the same task — the length is
    mostly a property of the task (a letter for multiple choice, a function for code), far more than of
    the model. Only when no model has the task does the model's own other tasks, then `default`, stand
    in.
    """
    task = fmt or CATEGORY_TASK.get(category, "mc")
    v = by_task.get((model_name, task))
    if v is None:
        same_task = [t for (_, k), t in by_task.items() if k == task]
        own = [t for (m, _), t in by_task.items() if m == model_name]
        vals = same_task or own
        v = sorted(vals)[len(vals) // 2] if vals else default
    return float(v)


# `cost_input` / `cost_output` do not mean one thing. A local model's figures are a compute
# proxy (model size x 1%), a commercial model's are dollars per million tokens. Comparing 0.08 against
# 2.0 as if they were the same number is what a mixed pool would do without this: the local model looks
# 25x cheaper when it is in fact more than a thousand times cheaper, so the `cost` axis stops working.
#
# A local model is therefore converted to dollars by multiplying the proxy by this coefficient. Any
# positive coefficient preserves the order among local models (they all get the same multiplier); its
# value only moves the boundary between local and commercial. It is set so that the heaviest local model
# (Qwen3-8B, proxy 0.08) costs 1% of the cheapest commercial one (claude-haiku-5-5, $0.10/Mtok):
# 0.01 x 0.10 / 0.08 = 0.0125. The claim behind it is only that local compute is far cheaper than an API
# call but not free; the 1% itself is a modelling choice, not a measurement. Users who rent GPUs or pay
# a lot for electricity override it.
COST_UNIT_RELATIVE = "relative_param_pct"
COST_UNIT_USD = "usd_per_mtok"
LOCAL_USD_PER_RELATIVE = 0.0125


def cost_pair(meta: dict, *, local_usd_per_relative: float | None = None) -> tuple[float, float]:
    """(input, output) price per million tokens, in dollars, whatever unit the row is written in."""
    ci, co = float(meta.get("cost_input", 0.0)), float(meta.get("cost_output", 0.0))
    if meta.get("cost_unit", COST_UNIT_RELATIVE) == COST_UNIT_USD:
        return ci, co
    k = LOCAL_USD_PER_RELATIVE if local_usd_per_relative is None else float(local_usd_per_relative)
    return ci * k, co * k


def model_cost(in_tok: float, out_tok: float, meta: dict) -> float:
    ci, co = cost_pair(meta)
    return in_tok / 1e6 * ci + out_tok / 1e6 * co


# ── the speed axis: what the user actually waits for
#
# `model_time_sec` returns the time until the answer is *complete*. That is the right axis when the
# caller cannot act before the last token (a classification that drives a branch, code that gets
# executed, JSON that gets parsed) — and it already counts thinking, because thinking tokens are part
# of the billed `out_tok`, so a model that thinks for a second is correctly a second slower.
#
# It is the wrong axis when a person is reading a stream. Then the wait ends at the first visible
# character; what comes after arrives faster than anyone reads. In our measurements the monitored
# models display at 137–2,680 characters per second, while a person reads 7–10 (Japanese) to 20
# (English), so the stream outruns the reader by 8–60x. The time spent *before* the first character is
# what separates the two kinds of model: on a 120-token answer it is 92% of the total for grok-4.3 and
# 90% for gemini-3.5-flash-lite (both think before speaking), but 32% for gpt-6.1-sol and 28% for
# claude-sonnet-5-5 (no thinking), whose completion time is therefore 3x what the reader feels.
#
# So for a streamed request the axis is `felt = ttft + k·(total − ttft)`: the dead wait in full, the
# streaming tail at weight k. k is not 0 because even a reader sometimes needs the whole answer
# (copying code, acting on a verdict).
#
# `ttft` is an absolute time, not a share of the total. A share (ttft / total) measured on one fixed
# probe, multiplied into the request's own total, would tie one half of the formula to the probe's answer
# length while the other half follows the request: against real requests such a share makes
# claude-haiku-5-5 come out 33% too slow on a 500-token answer and 28% too fast on a one-sentence answer,
# the error reversing sign at the probe's length. The time to the first character barely depends on how
# long the answer is, so keeping it as a time removes that coupling: the request's own `total` already
# grows with the expected output tokens, and `ttft` stays put.
FELT_STREAM_WEIGHT = 0.25        # k: how much of the post-first-character stream counts as waiting


def model_time_sec(in_tok: float, out_tok: float, rates: dict | None, *,
                   streaming: bool = False) -> float | None:
    """Expected wall time `c + in·a + out·b`. `overhead_ms` is c (a commercial API's per-request
    constant, fitted from measured requests of each model; it is what makes a 3-token answer still take
    a second). Local rows carry no c: the daemon's calibration
    measures with a request-sized prompt, so the fixed cost sits inside sec_per_in_token. `reload_s`
    (optional, set by the daemon's monitor for models that are not resident right now) is added on top;
    the measured tables never carry it, so offline results are unchanged.

    `streaming=True` returns what the reader feels instead (see FELT_STREAM_WEIGHT above), from the row's
    `ttft_ms` = the measured time to the first visible character — by the cloud's LLM Monitor for a
    commercial model, by the daemon's calibration for a local one. A row without `ttft_ms` keeps the
    completion time."""
    if not rates or rates.get("sec_per_in_token") is None or rates.get("sec_per_out_token") is None:
        return None
    total = (float(rates.get("overhead_ms") or 0.0) / 1000.0
             + in_tok * rates["sec_per_in_token"] + out_tok * rates["sec_per_out_token"]
             + float(rates.get("reload_s") or 0.0))
    if not streaming:
        return total
    return felt_time_sec(total, ttft_sec(in_tok, rates))


def ttft_sec(in_tok: float, rates: dict | None) -> float | None:
    """Expected seconds to the first visible character for a request of `in_tok` input tokens, or None
    when this row has no measurement.

    `ttft_ms` was measured on one prompt, and reading that prompt is part of the wait, so when the row
    says how long that prompt was (`ttft_in_tokens`) the difference is priced at the row's own
    `sec_per_in_token`. Without it the measured value is used as it stands — right for a request of
    about the probe's length, and the error is the input part only, never the answer's.

    `reload_s` is added in full: a local model that is not resident right now has to be loaded before it
    can say anything, so that wait falls before the first character, not after it."""
    if not rates or rates.get("ttft_ms") is None:
        return None
    ttft = float(rates["ttft_ms"]) / 1000.0 + float(rates.get("reload_s") or 0.0)
    probe_in, a = rates.get("ttft_in_tokens"), rates.get("sec_per_in_token")
    if probe_in is not None and a is not None:
        ttft += (float(in_tok) - float(probe_in)) * float(a)
    return max(0.0, ttft)


def felt_time_sec(total_s: float | None, ttft_s: float | None,
                  k: float = FELT_STREAM_WEIGHT) -> float | None:
    """`ttft + k·(total − ttft)`, with ttft held inside [0, total]. No measured first character → the
    completion time."""
    if total_s is None:
        return None
    if ttft_s is None:
        return float(total_s)
    ttft = min(max(0.0, float(ttft_s)), float(total_s))
    return ttft + k * (float(total_s) - ttft)


# ── execution helpers (decisions made after models have answered)

def gate_pick(members: list[str], esc: str, preds: dict) -> tuple[str, bool]:
    """Agreement gate: (members[0], False) if the two agree, else (esc, True)."""
    if preds_agree(preds.get(members[0]), preds.get(members[1])):
        return members[0], False
    return esc, True


def confgate_pick(spec_model: str, esc: str, theta: float, score) -> tuple[str, bool]:
    """Confidence gate: (model, False) if score >= theta, else (esc, True)."""
    if score is not None and score >= theta:
        return spec_model, False
    return esc, True


def cascade_seq_pick(order: list[str], base_pass: dict) -> tuple[str, list[str]]:
    """Sequential cascade: run in order, stop at the first model whose visible tests pass.
    All fail → the last model. Returns (chosen, models_run)."""
    ran: list[str] = []
    for m in order:
        ran.append(m)
        if base_pass.get(m) == 1:
            return m, ran
    return order[-1], ran
