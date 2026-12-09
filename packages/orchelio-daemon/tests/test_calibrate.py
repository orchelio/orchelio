"""Speed calibration: prompts, per-model aggregation, CSV merge, and that the result feeds the
pool's time estimates."""

import csv

from orchelio_core import prompts, utility
from orchelio_core.pool import Pool, load_out_tokens_by_task, load_speed_table, model_meta_from_list
from orchelio_daemon import calibrate as cal
from orchelio_daemon.backend import BackendError, Completion, FakeBackend

MODEL_LIST = [
    {"name": "org/Big", "alias": "big", "reason_effort": "", "cost_input": 0.08, "cost_output": 0.40},
    {"name": "org/Mid", "alias": "mid", "reason_effort": "", "cost_input": 0.017, "cost_output": 0.085},
]


def timed(text: str, in_tok=20, out_tok=40, prefill_ms=100.0, decode_ms=400.0, load_ms=0.0,
          done="stop") -> Completion:
    return Completion(model="?", text=text, prompt_tokens=in_tok, completion_tokens=out_tok,
                      raw={"prompt_eval_duration": prefill_ms * 1e6, "eval_duration": decode_ms * 1e6,
                           "load_duration": load_ms * 1e6, "done_reason": done})


def pool() -> Pool:
    return Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats={})


class TestPrompts:
    def test_shapes_match_measurement_harness(self):
        mc = cal.build_prompts("mc", 2)
        assert len(mc) == 2 and mc[0].startswith(prompts.SYSTEM_PROMPT_MC)
        assert "Options: {A, B, C, D}" in mc[0]
        cls = cal.build_prompts("cls", 1)[0]
        assert cls.startswith(prompts.SYSTEM_PROMPT_CLS_MRPC) and "sentence1:" in cls
        gen = cal.build_prompts("gen", 1)[0]
        assert gen.startswith(prompts.SYSTEM_PROMPT_GEN_MATH)
        code = cal.build_prompts("code", 3)
        assert code[0].startswith(prompts.SYSTEM_PROMPT_CODE) and "must pass this test" in code[2]


class TestMeasure:
    def test_aggregates_per_model_and_task(self):
        be = FakeBackend({"big": lambda msgs: timed("A", load_ms=2500.0)})
        res = cal.measure_model(be, "org/Big", "big", n=2)
        assert res is not None
        latest, by_task = res
        assert latest["model"] == "org/Big" and latest["n_requests"] == 8   # 4 tasks × 2, warm-up excluded
        assert latest["cold_load_ms"] == 2500.0
        assert latest["sec_per_in_token"] == 0.005 and latest["sec_per_out_token"] == 0.01
        assert latest["decode_tps"] == 100.0 and latest["prefill_tps"] == 200.0
        assert [r["task"] for r in by_task] == ["mc", "cls", "gen", "code"]
        assert all(r["n"] == 2 and r["out_tokens_p50"] == 40 for r in by_task)
        # warm-up first, then round-robin over tasks (mc, cls, gen, code, mc, ...)
        assert be.calls[0][1][0]["content"] == cal.WARMUP_PROMPT
        assert be.calls[1][2]["options"]["num_predict"] == cal.NUM_PREDICT["mc"]
        assert be.calls[4][2]["options"]["num_predict"] == cal.NUM_PREDICT["code"]

    def test_warmup_failure_skips_model(self):
        be = FakeBackend({"big": BackendError("boom", model="big", kind="oom")})
        assert cal.measure_model(be, "org/Big", "big", n=1) is None

    def test_truncations_are_counted(self):
        be = FakeBackend({"big": lambda msgs: timed("A", done="length")})
        latest, by_task = cal.measure_model(be, "org/Big", "big", n=1)
        assert latest["n_truncated"] == 4 and all(r["n_truncated"] == 1 for r in by_task)


class TestCalibrateAndMerge:
    def test_writes_csvs_and_pool_reads_them(self, tmp_path):
        be = FakeBackend({"big": lambda m: timed("A", prefill_ms=200, decode_ms=800),
                          "mid": lambda m: timed("B", prefill_ms=50, decode_ms=200)})
        res = cal.calibrate(pool(), be, tmp_path, n=1)
        assert res["measured"] == ["Big", "Mid"] and res["skipped"] == []
        speed = load_speed_table(res["latest"])
        assert speed["org/Big"]["sec_per_out_token"] == 0.02
        assert speed["org/Mid"]["sec_per_out_token"] == 0.005
        by_task = load_out_tokens_by_task(res["by_task"])
        assert by_task[("org/Big", "gen")] == 40.0
        # the estimate the daemon uses now reflects this machine
        assert utility.model_time_sec(10, 10, speed["org/Big"]) == 10 * 0.01 + 10 * 0.02

    def test_merge_keeps_unmeasured_models(self, tmp_path):
        be = FakeBackend({"big": lambda m: timed("A")}, installed=["big"])
        old = tmp_path / "speed_latest.csv"
        with old.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cal.LATEST_FIELDS)
            w.writeheader()
            w.writerow({"model": "org/Mid", "alias": "mid", "sec_per_in_token": 0.001,
                        "sec_per_out_token": 0.002})
            w.writerow({"model": "org/Big", "alias": "big", "sec_per_in_token": 9, "sec_per_out_token": 9})
        res = cal.calibrate(pool(), be, tmp_path, n=1)
        assert res["measured"] == ["Big"]
        speed = load_speed_table(old)
        assert speed["org/Mid"]["sec_per_out_token"] == 0.002       # kept
        assert speed["org/Big"]["sec_per_out_token"] == 0.01        # replaced

    def test_not_installed_models_are_skipped(self, tmp_path):
        be = FakeBackend({"mid": lambda m: timed("B")}, installed=["mid"])
        res = cal.calibrate(pool(), be, tmp_path, mids=["Big", "Mid"], n=1)
        assert res["measured"] == ["Mid"]
