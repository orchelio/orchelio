"""Confidence gate scoring.

A confidence-gate spec holds:
  model, esc, format, categories, features (names), scaler, clf (LogisticRegression), thetas
  [{id, theta, accept_rate, esc_rate, accuracy, accuracy_adj}, ...]
`features_from_logprobs` turns one completion's token logprobs into the feature dict the spec expects;
`score` applies the spec's scaler + LR. The executor uses both on live Ollama output; offline tooling
feeds recorded rows through `score_rows`.
"""

from __future__ import annotations

import math

import numpy as np

FEATURE_NAMES = ["n_tok", "mean_lp", "min_lp", "p10_lp", "frac_lp_lt_m1", "mean_entropy", "mean_margin",
                 "ans_n_tok", "ans_mean_lp", "ans_min_lp", "ans_margin"]


def _entropy_from_top(top) -> float:
    """Approximate entropy from the top-K logprobs (Σ −p·log p over the K, unnormalised)."""
    if not top:
        return float("nan")
    ps = [math.exp(t["logprob"]) for t in top if t.get("logprob") is not None]
    return float(-sum(p * math.log(p) for p in ps if p > 0))


def _margin(tok) -> float:
    top = tok.get("top_logprobs") or []
    if len(top) >= 2:
        return float(top[0]["logprob"] - top[1]["logprob"])
    return float("nan")


def features_from_logprobs(logprobs: list[dict], task: str) -> dict:
    """Token-level logprobs (Ollama / OpenAI shape: [{token, logprob, top_logprobs: [{token, logprob}]}])
    → feature dict. `task` 'gen' takes the answer span after the last '####'; otherwise the whole output."""
    toks = logprobs or []
    lps = np.array([t.get("logprob", float("nan")) for t in toks], dtype=float)
    lps = lps[np.isfinite(lps)]
    out: dict[str, float] = {"n_tok": len(toks)}
    if len(lps) == 0:
        for k in FEATURE_NAMES[1:]:
            out[k] = float("nan")
        return out
    out["mean_lp"] = float(lps.mean())
    out["min_lp"] = float(lps.min())
    out["p10_lp"] = float(np.percentile(lps, 10))
    out["frac_lp_lt_m1"] = float((lps < -1.0).mean())
    ents = [_entropy_from_top(t.get("top_logprobs")) for t in toks]
    ents = [e for e in ents if math.isfinite(e)]
    out["mean_entropy"] = float(np.mean(ents)) if ents else float("nan")
    margins = [_margin(t) for t in toks]
    margins = [m for m in margins if math.isfinite(m)]
    out["mean_margin"] = float(np.mean(margins)) if margins else float("nan")

    ans_idx = list(range(len(toks)))
    if task == "gen":
        text_so_far = ""
        last_hash_tok = None
        for i, t in enumerate(toks):
            text_so_far += t.get("token", "")
            if "####" in text_so_far[-8:] or text_so_far.rstrip().endswith("####"):
                last_hash_tok = i
        if last_hash_tok is not None and last_hash_tok + 1 < len(toks):
            ans_idx = list(range(last_hash_tok + 1, len(toks)))
        else:
            ans_idx = list(range(max(0, len(toks) - 5), len(toks)))
    ans = [toks[i] for i in ans_idx]
    alps = np.array([t.get("logprob", float("nan")) for t in ans], dtype=float)
    alps = alps[np.isfinite(alps)]
    out["ans_n_tok"] = len(ans)
    out["ans_mean_lp"] = float(alps.mean()) if len(alps) else float("nan")
    out["ans_min_lp"] = float(alps.min()) if len(alps) else float("nan")
    am = [_margin(t) for t in ans]
    am = [m for m in am if math.isfinite(m)]
    out["ans_margin"] = float(np.mean(am)) if am else float("nan")
    return out


def _p1(spec: dict, X: np.ndarray) -> np.ndarray:
    """P(correct) for standardised-linear specs. `spec["head"]` (JSON form: LinearHead dict) or
    sklearn `scaler` + `clf` objects."""
    if "head" in spec:
        from .dispatcher import LinearHead  # local import: keeps this module light
        return LinearHead.from_json(spec["head"]).proba(X)[:, 1]
    return spec["clf"].predict_proba(spec["scaler"].transform(X))[:, 1]


def score_rows(spec: dict, rows: list[dict]) -> list[float]:
    """Apply the spec's scaler + LR to feature dicts. NaNs are filled with the column median of the batch
    (the convention for recorded feature files)."""
    feats = spec["features"]
    X = np.array([[float(r.get(f, float("nan"))) for f in feats] for r in rows], dtype=float)
    if X.size == 0:
        return []
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isfinite(X), X, med)
    return [float(s) for s in _p1(spec, X)]


def score(spec: dict, feature_row: dict) -> float:
    """One request. NaN features fall back to 0 after scaling (no batch to take a median from)."""
    feats = spec["features"]
    x = np.array([[float(feature_row.get(f, float("nan"))) for f in feats]], dtype=float)
    x = np.where(np.isfinite(x), x, 0.0)
    return float(_p1(spec, x)[0])


def conf_gate_to_json(spec: dict) -> dict:
    """A confidence-gate spec in sklearn form (scaler + clf) → the JSON form (`head`); the rest is kept."""
    from .dispatcher import LinearHead, _jsonable
    out = {k: _jsonable(v) for k, v in spec.items() if k not in ("scaler", "clf")}
    out["format"] = "conf_gate_json_v1"
    out["head"] = LinearHead.from_sklearn(spec["clf"], spec["scaler"]).to_json()
    return out
