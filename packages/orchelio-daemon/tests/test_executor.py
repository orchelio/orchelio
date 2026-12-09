"""Executor against a scripted FakeBackend: every plan kind, failover, context guard, one-GPU cascade
order, streaming policy."""

import pytest

from orchelio_core.pool import Pool, model_meta_from_list
from orchelio_core.route import Plan
from orchelio_daemon.backend import BackendError, Completion, FakeBackend
from orchelio_daemon.executor import Executor
from orchelio_daemon.sandbox import run_tests

MODEL_LIST = [
    {"name": "org/Big", "alias": "big", "reason_effort": "", "cost_input": 0.08, "cost_output": 0.40},
    {"name": "org/Mid", "alias": "mid", "reason_effort": "", "cost_input": 0.017, "cost_output": 0.085},
    {"name": "org/Tiny", "alias": "tiny", "reason_effort": "", "cost_input": 0.0027, "cost_output": 0.0135},
]
MSGS = [{"role": "user", "content": "Q?"}]


def pool(conf_gates=None) -> Pool:
    return Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats={}, conf_gates=conf_gates or {})


def single(mid, alts=()):
    return Plan(kind="single", steps=[mid], single=mid, alternatives=list(alts), input_tokens=50)


class TestSandbox:
    def test_pass_and_fail_and_timeout(self):
        ok = run_tests("def f(x):\n    return x + 1\n", ["assert f(1) == 2", "assert f(0) == 1"])
        assert ok.passed and ok.n_tests == 2
        bad = run_tests("def f(x):\n    return x\n", ["assert f(1) == 2"])
        assert not bad.passed and "AssertionError" in bad.stderr
        loop = run_tests("def f(x):\n    while True: pass\n", ["assert f(1)"], timeout_s=1.0)
        assert not loop.passed and loop.timed_out
        assert not run_tests("x = 1", []).passed

    def test_isolated_from_cwd_and_output_capped(self, tmp_path, monkeypatch):
        (tmp_path / "secret.txt").write_text("s")
        monkeypatch.chdir(tmp_path)
        r = run_tests("import os\nassert not os.path.exists('secret.txt')\n", ["pass"])
        assert r.passed
        big = run_tests("print('x' * 200000)\n", ["pass"])
        assert big.passed and len(big.stdout) <= 64 * 1024 + 64


class TestSingleAndFailover:
    def test_single_runs_one_model(self):
        be = FakeBackend({"big": "hello"})
        out = Executor(pool(), be).execute(single("Big"), MSGS)
        assert out.model == "Big" and out.text == "hello" and out.kind == "single"
        assert [c.alias for c in out.calls] == ["big"] and out.alias == "big"

    def test_failover_to_alternative(self):
        be = FakeBackend({"big": BackendError("oom", model="big", kind="oom"), "mid": "from mid"})
        out = Executor(pool(), be).execute(single("Big", alts=["Mid", "Tiny"]), MSGS)
        assert out.model == "Mid" and out.failed_models == ["Big"]
        assert "failover" in out.decision and any("failed (oom)" in t for t in out.trace)

    def test_all_fail_raises(self):
        be = FakeBackend({"big": BackendError("x", model="big"), "mid": BackendError("y", model="mid")})
        with pytest.raises(BackendError):
            Executor(pool(), be).execute(single("Big", alts=["Mid"]), MSGS)

    def test_context_guard_skips_small_models(self):
        be = FakeBackend({"tiny": "t", "big": "b"}, context={"tiny": 32, "big": 4096})
        plan = single("Tiny", alts=["Big"])
        plan.input_tokens = 100
        out = Executor(pool(), be).execute(plan, MSGS)
        assert out.model == "Big" and any("context 32 < input 100" in t for t in out.trace)
        assert [c[0] for c in be.calls] == ["big"]          # tiny was never called


CODE_OK = "def f(x):\n    return x + 1\n"
CODE_BAD = "def f(x):\n    return x\n"
TESTS = ["assert f(1) == 2"]


class TestCascades:
    def test_sequential_stops_at_first_pass(self):
        be = FakeBackend({"tiny": f"```python\n{CODE_BAD}```", "mid": CODE_OK, "big": CODE_OK})
        plan = Plan(kind="cascade_sequential", steps=["Tiny", "Mid", "Big"], single="Big", input_tokens=50)
        out = Executor(pool(), be).execute(plan, MSGS, fmt="code", tests=TESTS)
        assert out.model == "Mid" and [c.alias for c in out.calls] == ["tiny", "mid"]
        assert out.decision == "tests passed at step 2"

    def test_sequential_all_fail_uses_last(self):
        be = FakeBackend({"tiny": CODE_BAD, "mid": CODE_BAD, "big": CODE_BAD})
        plan = Plan(kind="cascade_sequential", steps=["Tiny", "Mid", "Big"], single="Big", input_tokens=50)
        out = Executor(pool(), be).execute(plan, MSGS, fmt="code", tests=TESTS)
        assert out.model == "Big" and len(out.calls) == 3 and "last member" in out.decision

    def test_parallel_runs_best_first_and_all_fail_uses_first(self):
        be = FakeBackend({"big": CODE_BAD, "mid": CODE_BAD, "tiny": CODE_OK})
        plan = Plan(kind="cascade_parallel", steps=["Big", "Mid", "Tiny"], single="Big", input_tokens=50)
        out = Executor(pool(), be).execute(plan, MSGS, fmt="code", tests=TESTS)
        assert out.model == "Tiny" and [c.alias for c in out.calls] == ["big", "mid", "tiny"]   # best first
        be2 = FakeBackend({"big": CODE_BAD, "mid": CODE_BAD, "tiny": CODE_BAD})
        out2 = Executor(pool(), be2).execute(plan, MSGS, fmt="code", tests=TESTS)
        assert out2.model == "Big" and "best-ranked" in out2.decision

    def test_cascade_member_failure_collapses_to_single(self):
        be = FakeBackend({"tiny": BackendError("boom", model="tiny"), "mid": CODE_OK, "big": "single answer"})
        plan = Plan(kind="cascade_sequential", steps=["Tiny", "Mid", "Big"], single="Big",
                    alternatives=["Mid"], input_tokens=50)
        out = Executor(pool(), be).execute(plan, MSGS, fmt="code", tests=TESTS)
        assert out.kind == "single" and out.model == "Big" and "falling back" in " ".join(out.trace)


class TestGates:
    def test_agreement_accepts_and_escalates(self):
        agree = FakeBackend({"tiny": "so the answer is #### 42", "mid": "#### 42.0", "big": "#### 7"})
        plan = Plan(kind="agreement_gate", steps=["Tiny", "Mid"], escalation="Big", single="Big",
                    input_tokens=50)
        out = Executor(pool(), agree).execute(plan, MSGS, fmt="gen")
        assert out.model == "Tiny" and out.decision == "agreed" and not out.escalated
        assert [c.alias for c in out.calls] == ["tiny", "mid"]
        disagree = FakeBackend({"tiny": "#### 41", "mid": "#### 42", "big": "#### 42"})
        out2 = Executor(pool(), disagree).execute(plan, MSGS, fmt="gen")
        assert out2.model == "Big" and out2.escalated and len(out2.calls) == 3

    def test_agreement_extraction_failure_never_agrees(self):
        be = FakeBackend({"tiny": "no number here", "mid": "none either", "big": "#### 1"})
        plan = Plan(kind="agreement_gate", steps=["Tiny", "Mid"], escalation="Big", single="Big",
                    input_tokens=50)
        assert Executor(pool(), be).execute(plan, MSGS, fmt="gen").model == "Big"

    def test_confidence_gate(self):
        import numpy as np

        class _Scaler:
            def transform(self, X):
                return np.asarray(X)

        class _Clf:
            def __init__(self, p):
                self.p = p

            def predict_proba(self, X):
                return np.array([[1 - self.p, self.p]] * len(X))

        def spec(p):
            return {"model": "Tiny", "esc": "Big", "format": "gen", "features": ["mean_lp", "n_tok"],
                    "scaler": _Scaler(), "clf": _Clf(p), "thetas": []}

        lp = [{"token": "#### ", "logprob": -0.1, "top_logprobs": [{"logprob": -0.1}, {"logprob": -2.0}]},
              {"token": "42", "logprob": -0.05, "top_logprobs": [{"logprob": -0.05}, {"logprob": -3.0}]}]
        tiny = Completion(model="tiny", text="#### 42", logprobs=lp, prompt_tokens=5, completion_tokens=2)
        plan = Plan(kind="confidence_gate", steps=["Tiny"], escalation="Big", theta=0.6, single="Big",
                    category="MATH", format="gen", input_tokens=50)
        confident = Executor(pool({"MATH": [spec(0.9)]}), FakeBackend({"tiny": tiny, "big": "#### 9"}))
        out = confident.execute(plan, MSGS, fmt="gen")
        assert out.model == "Tiny" and out.decision == "confident" and be_called(out) == ["tiny"]
        unsure = Executor(pool({"MATH": [spec(0.2)]}), FakeBackend({"tiny": tiny, "big": "#### 9"}))
        out2 = unsure.execute(plan, MSGS, fmt="gen")
        assert out2.model == "Big" and out2.escalated and "0.200 < θ 0.600" in out2.decision
        nolp = Executor(pool({"MATH": [spec(0.9)]}), FakeBackend({"tiny": "#### 42", "big": "#### 9"}))
        assert "no logprobs" in nolp.execute(plan, MSGS, fmt="gen").decision

    def test_vote(self):
        be = FakeBackend({"big": "#### 1", "mid": "#### 2", "tiny": "#### 2"})
        plan = Plan(kind="vote", steps=["Big", "Mid", "Tiny"], single="Big", input_tokens=50)
        out = Executor(pool(), be).execute(plan, MSGS, fmt="gen")
        assert out.model == "Mid" and out.decision == "majority"


def be_called(out):
    return [c.alias for c in out.calls]


class TestStreaming:
    def test_single_streams_from_backend(self):
        be = FakeBackend({"big": "one two three"})
        outcome, chunks, mid = Executor(pool(), be).execute_stream(single("Big"), MSGS)
        assert outcome is None and mid == "Big"
        assert "".join(c.text for c in chunks) == "one two three"

    def test_stream_failover(self):
        be = FakeBackend({"big": BackendError("x", model="big"), "mid": "ok"})
        outcome, chunks, mid = Executor(pool(), be).execute_stream(single("Big", alts=["Mid"]), MSGS)
        assert mid == "Mid" and "".join(c.text for c in chunks) == "ok"

    def test_composite_completes_before_streaming(self):
        be = FakeBackend({"tiny": "#### 5", "mid": "#### 5", "big": "#### 6"})
        plan = Plan(kind="agreement_gate", steps=["Tiny", "Mid"], escalation="Big", single="Big",
                    input_tokens=50)
        outcome, chunks, mid = Executor(pool(), be).execute_stream(plan, MSGS, fmt="gen")
        assert chunks is None and outcome is not None and outcome.model == mid == "Tiny"


class TestRequestOptions:
    def test_options_reach_every_member_including_worker_threads(self):
        be = FakeBackend({"tiny": "#### 5", "mid": "#### 5", "big": "#### 6"})
        plan = Plan(kind="agreement_gate", steps=["Tiny", "Mid"], escalation="Big", single="Big",
                    input_tokens=50)
        Executor(pool(), be, parallel=True).execute(plan, MSGS, fmt="gen", options={"num_predict": 7})
        assert all(call[2]["options"]["num_predict"] == 7 for call in be.calls)
        assert all(call[2]["options"]["temperature"] == 0.0 for call in be.calls)   # measured default kept
        Executor(pool(), be).execute(single("Big"), MSGS)
        assert "num_predict" not in be.calls[-1][2]["options"]

    def test_context_override_from_rules(self):
        be = FakeBackend({"tiny": "t", "big": "b"}, context={"tiny": 32768, "big": 32768})
        ex = Executor(pool(), be, num_ctx=8192)
        ex.context_overrides = {"Tiny": 100}
        plan = single("Tiny", alts=["Big"])
        plan.input_tokens = 500
        assert ex.execute(plan, MSGS).model == "Big"


class TestMonitoringAndParallel:
    """The monitoring hooks and the OLLAMA_NUM_PARALLEL-aware member execution."""

    def test_calls_feed_the_monitor(self):
        from orchelio_daemon.monitor import Monitor
        raw = {"prompt_eval_duration": 100e6, "eval_duration": 400e6}
        be = FakeBackend({"big": Completion(model="big", text="x", prompt_tokens=20, completion_tokens=40,
                                            total_ms=600.0, raw=raw),
                          "mid": BackendError("oom", model="mid", kind="oom")})
        mon = Monitor(failure_threshold=1)
        ex = Executor(pool(), be, monitor=mon)
        ex.execute(single("Big"), MSGS)
        h = mon.health["Big"]
        assert h.n_ok == 1 and h.ewma_sec_per_in_token == 0.005 and h.ewma_sec_per_out_token == 0.01
        ex.execute(single("Mid", alts=["Big"]), MSGS)
        assert mon.is_excluded("Mid") and "oom" in mon.health["Mid"].last_error

    def test_a_rate_limit_passes_the_vendors_wait_to_the_breaker(self):
        """The executor does not retry — it fails the model over — but the vendor told us
        how long to wait, so the breaker uses that instead of its own fixed cooldown.
        """
        from orchelio_daemon.monitor import Monitor
        be = FakeBackend({"mid": BackendError("xai HTTP 429", model="mid", kind="rate_limited",
                                              status=429, retry_after=45.0),
                          "big": "answered instead"})
        mon = Monitor(cooldown_s=120, failure_threshold=2)
        out = Executor(pool(), be, monitor=mon).execute(single("Mid", alts=["Big"]), MSGS)
        assert out.text == "answered instead"          # the request succeeds: that is the point of routing
        # one rate limit is enough, and for the vendor's 45 s rather than the 120 s cooldown
        assert mon.is_excluded("Mid")
        assert 44.0 < mon.excluded_detail()["Mid"]["seconds_left"] <= 45.0

    def test_stream_end_feeds_the_monitor(self):
        from orchelio_daemon.monitor import Monitor
        be = FakeBackend({"big": Completion(model="big", text="a b c", prompt_tokens=10, completion_tokens=30,
                                            raw={"eval_duration": 300e6})})
        mon = Monitor()
        _, chunks, _ = Executor(pool(), be, monitor=mon).execute_stream(single("Big"), MSGS)
        assert "Big" not in mon.health
        list(chunks)
        assert mon.health["Big"].n_ok == 1 and mon.health["Big"].ewma_sec_per_out_token == 0.01

    def test_num_ctx_is_sent_and_caps_the_context_guard(self):
        be = FakeBackend({"tiny": "t", "big": "b"}, context={"tiny": 32768, "big": 32768})
        ex = Executor(pool(), be, num_ctx=2048)
        plan = single("Tiny", alts=["Big"])
        plan.input_tokens = 3000
        with pytest.raises(BackendError):          # every model is capped at 2048 by num_ctx
            ex.execute(plan, MSGS)
        plan.input_tokens = 1000
        out = ex.execute(plan, MSGS)
        assert out.model == "Tiny" and be.calls[0][2]["options"]["num_ctx"] == 2048
        assert Executor(pool(), be)._context_of("Tiny") == 32768     # no num_ctx → the model's own limit

    def test_parallel_members_run_together_with_same_outcome(self):
        import threading
        seen: set[str] = set()
        gate = threading.Barrier(2, timeout=5)

        def reply(text):
            def f(msgs):
                seen.add(threading.current_thread().name)
                gate.wait()                         # both members must be in flight at once
                return text
            return f

        be = FakeBackend({"tiny": reply("#### 5"), "mid": reply("#### 5"), "big": "#### 6"})
        plan = Plan(kind="agreement_gate", steps=["Tiny", "Mid"], escalation="Big", single="Big",
                    input_tokens=50)
        out = Executor(pool(), be, parallel=True).execute(plan, MSGS, fmt="gen")
        assert out.model == "Tiny" and out.decision == "agreed" and len(seen) == 2

    def test_parallel_cascade_picks_best_ranked_passing(self):
        be = FakeBackend({"big": CODE_BAD, "mid": CODE_OK, "tiny": CODE_OK})
        plan = Plan(kind="cascade_parallel", steps=["Big", "Mid", "Tiny"], single="Big", input_tokens=50)
        out = Executor(pool(), be, parallel=True).execute(plan, MSGS, fmt="code", tests=TESTS)
        assert out.model == "Mid" and sorted(c[0] for c in be.calls) == ["big", "mid", "tiny"]   # all ran
        assert out.decision == "tests passed at step 2"
