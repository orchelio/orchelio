"""speedcal.py: the local models' speed measured on this machine — reference first, shipped shape scaled
by the reference until a model has its own measurement, measured rows written to the config table."""

from __future__ import annotations

import csv
import json

import pytest

from orchelio_core.pool import Pool, model_meta_from_list
from orchelio_daemon import speedcal
from orchelio_daemon.backend import BackendError, Completion, FakeBackend
from orchelio_daemon.calibrate import LATEST_FIELDS

MODEL_LIST = [
    {"name": "org/Big", "alias": "big", "reason_effort": "", "cost_input": 0.08, "cost_output": 0.40},
    {"name": "org/Mid", "alias": "mid", "reason_effort": "", "cost_input": 0.03, "cost_output": 0.15},
    {"name": "org/Tiny", "alias": "tiny", "reason_effort": "", "cost_input": 0.006, "cost_output": 0.03},
    {"name": "claude-haiku-5-5", "alias": "claude-haiku-5-5", "reason_effort": "medium",
     "provider": "anthropic", "backend": "messages", "cost_input": 0.1, "cost_output": 0.5},
]


def pool() -> Pool:
    return Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats={})


def timed(text: str = " ".join(["word"] * 40), *, in_tok=20, out_tok=40, prefill_ms=100.0,
          decode_ms=400.0, load_ms=0.0) -> Completion:
    """A fake Ollama answer with the counters the measurement reads off the final chunk."""
    return Completion(model="?", text=text, prompt_tokens=in_tok, completion_tokens=out_tok,
                      raw={"prompt_eval_duration": prefill_ms * 1e6, "eval_duration": decode_ms * 1e6,
                           "load_duration": load_ms * 1e6, "done_reason": "stop"})


def shipped_table(path, rows: dict[str, tuple[float, float]]) -> None:
    """A shipped speed_latest.csv with (sec_per_in_token, sec_per_out_token) per HF name."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LATEST_FIELDS)
        w.writeheader()
        for name, (a, b) in rows.items():
            w.writerow({"model": name, "alias": name.split("/")[-1].lower(), "sec_per_in_token": a,
                        "sec_per_out_token": b, "decode_tps": round(1 / b, 1), "prefill_tps": round(1 / a, 1),
                        "cold_load_ms": 1500.0, "n_requests": 20, "n_truncated": 0})


class TestMeasureLocalModel:
    def test_one_request_when_resident_two_when_the_first_paid_a_load(self):
        calls = []

        def reply(msgs):
            calls.append(1)
            return timed(load_ms=2500.0 if len(calls) == 1 else 0.0)

        be = FakeBackend({"tiny": reply})
        be.installed = ["tiny"]
        m = speedcal.measure_local_model(be, "org/Tiny", "tiny", num_ctx=4096)
        assert m is not None and len(calls) == 2            # cold load observed → measured again warm
        assert m.cold_load_ms == 2500.0 and m.row["cold_load_ms"] == 2500.0
        assert m.row["sec_per_in_token"] == 0.005 and m.row["sec_per_out_token"] == 0.01
        assert m.row["decode_tps"] == 100.0 and m.row["prefill_tps"] == 200.0
        assert m.first_char_ms is not None and m.row["latency_ms"] == round(m.first_char_ms, 1)
        # the routed decoding, on the daemon's own path
        opts = be.calls[0][2]["options"]
        assert opts["temperature"] == 0.0 and opts["think"] is False and opts["num_ctx"] == 4096
        assert be.calls[0][2]["stream"] is True

        be2 = FakeBackend({"tiny": lambda msgs: timed()})
        be2.installed = ["tiny"]
        m2 = speedcal.measure_local_model(be2, "org/Tiny", "tiny")
        assert m2 is not None and len(be2.calls) == 1 and m2.cold_load_ms is None

    def test_a_few_ms_of_load_is_a_resident_model_not_a_cold_load(self):
        """Ollama reports ~3 ms of load_duration for a resident model; that is not a load."""
        be = FakeBackend({"tiny": lambda msgs: timed(load_ms=3.0)})
        be.installed = ["tiny"]
        m = speedcal.measure_local_model(be, "org/Tiny", "tiny")
        assert m is not None and len(be.calls) == 1 and m.cold_load_ms is None

    def test_a_resident_measurement_keeps_the_known_load_time(self, tmp_path):
        shipped = tmp_path / "shipped.csv"
        shipped_table(shipped, {"org/Tiny": (0.001, 0.02)})      # shipped cold load 1500 ms
        sc = speedcal.SpeedCalibrator(shipped_csv=shipped, config_dir=tmp_path / "cfg")
        be = FakeBackend({"tiny": lambda msgs: timed(load_ms=3.0)})
        be.installed = ["tiny"]
        m = sc.measure(be, pool(), "Tiny", "org/Tiny")
        assert m is not None and m.row["cold_load_ms"] == 1500.0
        assert sc.measured_rows()["org/Tiny"]["cold_load_ms"] == 1500.0

    def test_a_failure_is_none_not_an_exception(self):
        be = FakeBackend({"tiny": BackendError("boom", model="tiny", kind="oom")})
        assert speedcal.measure_local_model(be, "org/Tiny", "tiny") is None


class TestChoice:
    def test_reference_is_the_smallest_candidate_and_commercial_is_never_one(self):
        p = pool()
        cands = speedcal.SpeedCalibrator.candidates(p, ["Big", "Tiny", "Mid", "claude-haiku-5-5_medium"])
        assert [c[1] for c in cands] == ["org/Big", "org/Tiny", "org/Mid"]
        assert speedcal.SpeedCalibrator.reference_of(p, cands) == ("Tiny", "org/Tiny")

    def test_order_is_reference_then_resident_then_biggest_first(self, tmp_path):
        p = pool()
        sc = speedcal.SpeedCalibrator(shipped_csv=None, config_dir=tmp_path)
        cands = sc.candidates(p, ["Big", "Mid", "Tiny"])
        assert [c[0] for c in sc.order(p, cands, loaded_aliases=["mid"])] == ["Tiny", "Mid", "Big"]
        assert [c[0] for c in sc.order(p, cands, loaded_aliases=[])] == ["Tiny", "Big", "Mid"]


class TestScaling:
    def test_shipped_shape_scaled_by_the_reference_separately_for_in_and_out(self, tmp_path):
        shipped = tmp_path / "shipped.csv"
        # on the developer's machine: Tiny 0.001 / 0.02, Big 0.01 / 0.2 (Big is 10x slower on both)
        shipped_table(shipped, {"org/Tiny": (0.001, 0.02), "org/Big": (0.01, 0.2)})
        sc = speedcal.SpeedCalibrator(shipped_csv=shipped, config_dir=tmp_path / "cfg")
        p = pool()
        # this machine: Tiny measures 0.005 / 0.01 → input 5x slower, generation 2x faster
        be = FakeBackend({"tiny": lambda msgs: timed()})
        be.installed = ["tiny"]
        m = sc.measure(be, p, "Tiny", "org/Tiny")
        assert m is not None
        assert sc.state.reference == "org/Tiny"
        assert sc.state.ratio_in == pytest.approx(5.0) and sc.state.ratio_out == pytest.approx(0.5)

        eff = sc.effective_speed(p)
        assert eff["org/Tiny"]["source"] == speedcal.SOURCE_MEASURED
        assert eff["org/Tiny"]["sec_per_out_token"] == 0.01
        big = eff["org/Big"]
        assert big["source"] == speedcal.SOURCE_SCALED
        assert big["sec_per_in_token"] == pytest.approx(0.05)      # 0.01 × 5
        assert big["sec_per_out_token"] == pytest.approx(0.1)      # 0.2 × 0.5
        assert big["cold_load_ms"] == 1500.0                      # load time is not scaled
        assert "claude-haiku-5-5" not in eff                      # commercial speed is the cloud's
        # Mid has no shipped row and no parameter count: flagged, not invented
        assert "org/Mid" not in eff

    def test_declared_model_shape_comes_from_parameter_count(self, tmp_path):
        shipped = tmp_path / "shipped.csv"
        shipped_table(shipped, {"org/Tiny": (0.001, 0.02)})
        sc = speedcal.SpeedCalibrator(shipped_csv=shipped, config_dir=tmp_path / "cfg")
        p = pool()
        be = FakeBackend({"tiny": lambda msgs: timed()})
        be.installed = ["tiny"]
        sc.measure(be, p, "Tiny", "org/Tiny")
        eff = sc.effective_speed(p, params={"org/Tiny": 0.6e9, "org/Mid": 3.0e9})
        mid = eff["org/Mid"]
        assert mid["source"] == speedcal.SOURCE_PARAMS
        assert mid["sec_per_out_token"] == pytest.approx(0.01 * 5)   # 5x the parameters of the reference

    def test_without_a_reference_shipped_rows_are_flagged_not_scaled(self, tmp_path):
        shipped = tmp_path / "shipped.csv"
        shipped_table(shipped, {"org/Big": (0.01, 0.2)})
        sc = speedcal.SpeedCalibrator(shipped_csv=shipped, config_dir=tmp_path / "cfg")
        eff = sc.effective_speed(pool())
        assert eff["org/Big"]["source"] == speedcal.SOURCE_NONE
        assert eff["org/Big"]["sec_per_out_token"] == 0.2

    def test_an_old_table_without_the_new_columns_is_rebuilt_keeping_the_measured_rows(self, tmp_path):
        """A table can lack a column the shipped one has, such as overhead_ms (the commercial rows'
        constant c); rebuilding it from the shipped table brings c back for the commercial rows while
        this machine's own measurements stay."""
        shipped = tmp_path / "shipped.csv"
        shipped_table(shipped, {"org/Tiny": (0.001, 0.01), "claude-haiku-5-5": (0.0007, 0.0041)})
        with open(shipped, newline="") as f:
            rows = list(csv.DictReader(f))
        rows[1]["overhead_ms"] = "573.8"
        with open(shipped, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LATEST_FIELDS)
            w.writeheader()
            w.writerows(rows)
        old_fields = [c for c in LATEST_FIELDS if c != "overhead_ms"]
        cfg = tmp_path / "cfg"
        cfg.mkdir()
        with open(cfg / "speed_latest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=old_fields)
            w.writeheader()
            w.writerow({"model": "org/Tiny", "alias": "tiny", "sec_per_in_token": "0.002",
                        "sec_per_out_token": "0.02"})                 # measured here (state says so)
            w.writerow({"model": "claude-haiku-5-5", "alias": "claude-haiku-5-5",
                        "sec_per_in_token": "0.0007", "sec_per_out_token": "0.0041"})   # copied, no c
        (cfg / speedcal.STATE_FILE).write_text(json.dumps({"measured": {"org/Tiny": "2026-10-14T00:00:00Z"}}))
        cal = speedcal.SpeedCalibrator(shipped_csv=shipped, config_dir=cfg)
        cal.ensure_table()
        with open(cfg / "speed_latest.csv", newline="") as f:
            got = {r["model"]: r for r in csv.DictReader(f)}
        assert "overhead_ms" in next(iter(got.values()))
        assert got["org/Tiny"]["sec_per_out_token"] == "0.02"            # the measurement survived
        assert got["claude-haiku-5-5"]["overhead_ms"] == "573.8"         # c is back
        cal.ensure_table()                                              # a second pass changes nothing
        with open(cfg / "speed_latest.csv", newline="") as f:
            assert {r["model"]: r for r in csv.DictReader(f)} == got

    def test_a_copied_shipped_row_is_not_a_measurement(self, tmp_path):
        """The first write seeds the config table from the shipped one; those rows keep the Monitor's
        base rates but must not read as measured on this machine."""
        shipped = tmp_path / "shipped.csv"
        shipped_table(shipped, {"org/Tiny": (0.001, 0.02), "org/Big": (0.01, 0.2)})
        cfg = tmp_path / "cfg"
        sc = speedcal.SpeedCalibrator(shipped_csv=shipped, config_dir=cfg)
        be = FakeBackend({"tiny": lambda msgs: timed()})
        be.installed = ["tiny"]
        sc.measure(be, pool(), "Tiny", "org/Tiny")
        with open(cfg / "speed_latest.csv", newline="") as f:
            names = {r["model"] for r in csv.DictReader(f)}
        assert names == {"org/Tiny", "org/Big"}                   # Big copied in, Tiny measured
        assert set(sc.measured_rows()) == {"org/Tiny"}
        state = json.loads((cfg / speedcal.STATE_FILE).read_text())
        assert state["reference"] == "org/Tiny" and list(state["measured"]) == ["org/Tiny"]


class TestQueue:
    def test_run_once_measures_in_order_and_reloads_after_each(self, tmp_path):
        shipped = tmp_path / "shipped.csv"
        shipped_table(shipped, {"org/Tiny": (0.001, 0.02), "org/Big": (0.01, 0.2), "org/Mid": (0.003, 0.06)})
        sc = speedcal.SpeedCalibrator(shipped_csv=shipped, config_dir=tmp_path / "cfg")
        p = pool()
        be = FakeBackend({a: (lambda msgs: timed()) for a in ("tiny", "mid", "big")})
        be.installed = ["tiny", "mid", "big"]
        reloads = []
        sc.enqueue(sc.order(p, sc.candidates(p, ["Big", "Mid", "Tiny"]), loaded_aliases=[]))
        assert sc.summary(p)["queued"] == 3
        while sc.run_once(be, p, lambda: reloads.append(1)):
            pass
        assert len(reloads) == 3 and list(sc.state.measured) == ["org/Tiny", "org/Big", "org/Mid"]
        assert sc.pending(p, sc.candidates(p, ["Big", "Mid", "Tiny"])) == []
        assert sc.pending(p, sc.candidates(p, ["Big"]), force=True) == [("Big", "org/Big")]
        summ = sc.summary(p)
        assert summ["by_source"] == {speedcal.SOURCE_MEASURED: 3} and summ["reference"] == "tiny"

    def test_idle_gate(self, tmp_path):
        now = [1000.0]
        sc = speedcal.SpeedCalibrator(shipped_csv=None, config_dir=tmp_path, idle_s=10.0,
                                      clock=lambda: now[0])
        sc.last_request_at = 995.0
        assert not sc.idle()
        now[0] = 1006.0
        assert sc.idle()


def test_parse_params():
    assert speedcal.parse_params("4.0B") == 4.0e9
    assert speedcal.parse_params("270M") == 2.7e8
    assert speedcal.parse_params("8.03B") == pytest.approx(8.03e9)
    assert speedcal.parse_params(None) is None and speedcal.parse_params("n/a") is None
