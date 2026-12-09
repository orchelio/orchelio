"""Pool reconciliation, "worth adding" gains and the doctor report, against a FakeBackend."""

import json

from local_brain import local_gains  # sibling test module: the optional local selection, or skip

from orchelio_core.pool import Pool, model_meta_from_list
from orchelio_daemon import pool_manager as pm
from orchelio_daemon.backend import BackendError, FakeBackend

MODEL_LIST = [
    {"name": "org/Big", "alias": "big", "reason_effort": "", "cost_input": 0.08, "cost_output": 0.40},
    {"name": "org/Mid", "alias": "mid", "reason_effort": "", "cost_input": 0.017, "cost_output": 0.085},
    {"name": "org/Tiny", "alias": "tiny", "reason_effort": "", "cost_input": 0.0027, "cost_output": 0.0135},
]
STATS = {"GENERAL": {"Big": {"accuracy": 80.0, "count": 100}, "Mid": {"accuracy": 55.0, "count": 100},
                     "Tiny": {"accuracy": 27.0, "count": 100}},
         "MATH": {"Big": {"accuracy": 93.0, "count": 100}, "Mid": {"accuracy": 76.0, "count": 100},
                  "Tiny": {"accuracy": 12.0, "count": 100}}}
BY_FMT = {"MATH": {"gen": {"Big": {"accuracy": 95.0, "count": 300},
                           "Mid": {"accuracy": 70.0, "count": 300}},
                   "mc": {"Big": {"accuracy": 60.0, "count": 5}, "Mid": {"accuracy": 90.0, "count": 5}}}}


def pool() -> Pool:
    return Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats=STATS, stats_by_format=BY_FMT)


class _Down(FakeBackend):
    def list_models(self):
        raise BackendError("connection refused", kind="unavailable")


class TestInspect:
    def test_partitions_installed_measured_unmeasured(self):
        be = FakeBackend({"mid": "x", "tiny": "y", "deepseek-r1:8b": "z"}, loaded=["mid"],
                         context={"mid": 32768, "tiny": 8192})
        st = pm.inspect(pool(), be)
        assert st.active == ["Mid", "Tiny"] and st.missing == ["Big"]
        assert st.unmeasured_aliases == ["deepseek-r1:8b"] and st.loaded_aliases == ["mid"]
        assert st.context == {"mid": 32768, "tiny": 8192} and st.backend_reachable

    def test_gain_of_missing_model_over_best_installed(self):
        be = FakeBackend({"mid": "x", "tiny": "y"})
        st = pm.inspect(pool(), be, gains_fn=local_gains())
        g = st.gains[0]
        assert g.mid == "Big" and g.beats == "mid"
        # best gain: MATH/gen (95 vs 70 = +25) beats MATH category (93 vs 76 = +17) and GENERAL (+25 too);
        # the under-sampled MATH/mc slot (count 5 < STATS_MIN_N) is ignored, so Big never "loses" there
        assert g.best_gain_pt == 25.0 and g.where in ("MATH/gen", "GENERAL")
        assert "MATH/mc" not in g.per_slot and g.per_slot["MATH"] == 17.0

    def test_how_to_add_a_model_depends_on_who_serves_it(self):
        """A commercial model is not pulled, it needs an API key. `status` must not tell the user to
        `ollama pull gpt-6.1-sol` — something that does not exist.
        """
        rows = MODEL_LIST + [
            {"name": "claude-haiku-5-5", "alias": "claude-haiku-5-5", "reason_effort": "medium",
             "provider": "anthropic", "backend": "messages", "cost_input": 0.10, "cost_output": 0.50,
             "cost_unit": "usd_per_mtok"}]
        stats = {"GENERAL": {**STATS["GENERAL"], "claude-haiku-5-5_medium": {"accuracy": 92.0,
                                                                            "count": 100}},
                 "MATH": STATS["MATH"]}
        p = Pool(meta_by_mid=model_meta_from_list(rows), stats=stats, stats_by_format={})
        be = FakeBackend({"big": "x", "mid": "y", "tiny": "z"})
        text = pm.doctor_report(pm.inspect(p, be, gains_fn=local_gains()), p)
        # the commercial model is reached with a key, the local one with a pull
        assert "providers set anthropic" in text and "claude-haiku-5-5" in text
        assert "ollama pull claude-haiku-5-5" not in text

    def test_the_statistics_key_travels_with_a_suggestion(self):
        """The gain is sent to the daemon as JSON. `id` is the alias; the statistics key can differ (a
        thinking effort is part of it), and without it the receiver cannot find the model in its table
        and so cannot tell whose it is — which is how the `ollama pull` line happened.
        """
        from orchelio_core.suggest import ModelGain
        g = ModelGain(mid="claude-haiku-5-5_medium", alias="claude-haiku-5-5", best_gain_pt=8.7,
                      where="NLP/cls", beats="phi4-mini:3.8b")
        js = g.to_json()
        assert js["mid"] == "claude-haiku-5-5_medium" and js["id"] == "claude-haiku-5-5"
        assert ModelGain.from_json(js).mid == "claude-haiku-5-5_medium"

    def test_no_gain_when_missing_model_is_weaker(self):
        be = FakeBackend({"big": "x", "mid": "y"})
        st = pm.inspect(pool(), be, gains_fn=local_gains())
        assert st.missing == ["Tiny"] and st.gains == []

    def test_without_the_cloud_or_a_local_selection_the_list_is_empty(self):
        """The daemon computes no gains itself: they come from the cloud."""
        st = pm.inspect(pool(), FakeBackend({"mid": "x", "tiny": "y"}))
        assert st.missing == ["Big"] and st.gains == []

    def test_backend_down(self):
        st = pm.inspect(pool(), _Down({}))
        assert not st.backend_reachable and st.missing == ["Big", "Mid", "Tiny"] and st.active == []


class TestDoctor:
    def test_report_lines(self):
        be = FakeBackend({"mid": "x", "tiny": "y", "other:7b": "z"}, loaded=["mid"],
                         context={"mid": 32768, "tiny": 2048})
        st = pm.inspect(pool(), be, gains_fn=local_gains())
        rep = pm.doctor_report(st, pool(), artifacts={"lookup.pkl": True, "speed.csv": False},
                               brain_available=False, num_ctx=4096, classifier_note="disabled (X=off)")
        assert "3 models installed, 1 loaded now (mid)" in rep
        assert "Routing pool: 2/3" in rep and "Not installed (measured): big" in rep
        assert "ollama pull big" in rep and "+25.0 pt" in rep
        assert "pass-through only): other:7b" in rep
        assert "Context window in use: 4096 tokens (Ollama's default" in rep and "2048–32768" in rep
        assert "smaller than num_ctx" in rep and "tiny" in rep
        assert "MISSING speed.csv" in rep and "Classifier: not available (disabled (X=off))" in rep
        assert "Usable by name" not in rep                           # no row is marked

    def test_a_model_usable_by_name_only_is_counted_apart_from_the_routing_pool(self):
        """A row marked `"routing": false` answers by name and is never chosen: it is neither in the
        routing pool's count nor in the list of measured models still to install."""
        rows = [dict(r, routing=False) if r["alias"] in ("big", "tiny") else r for r in MODEL_LIST]
        p = Pool(meta_by_mid=model_meta_from_list(rows), stats=STATS, stats_by_format=BY_FMT)
        rep = pm.doctor_report(pm.inspect(p, FakeBackend({"mid": "x", "tiny": "y"})), p)
        assert "Routing pool: 1/1 measured models installed — mid" in rep
        assert "Not installed (measured)" not in rep
        assert "Usable by name, not chosen by AI Routing: big, tiny" in rep

    def test_version_line_and_old_ollama_warning(self):
        be = FakeBackend({"mid": "x"})
        be.version_str = "0.12.3"
        rep = pm.doctor_report(pm.inspect(pool(), be), pool())
        assert "Backend: reachable (Ollama 0.12.3)" in rep and "predates" not in rep
        be.version_str = "0.6.8"
        rep = pm.doctor_report(pm.inspect(pool(), be), pool())
        assert "Ollama 0.6.8 predates the `think` field (0.9.0+)" in rep
        be.version_str = "unknown"
        assert "version unknown" in pm.doctor_report(pm.inspect(pool(), be), pool())
        assert pm.parse_version("0.9.0-rc1") == (0, 9, 0) and pm.parse_version("garbage") is None

    def test_report_when_down(self):
        rep = pm.doctor_report(pm.inspect(pool(), _Down({})), pool())
        assert rep.startswith("Backend: NOT reachable")


class TestPoolVersion:
    def test_reads_version_field(self, tmp_path):
        p = tmp_path / "models.json"
        p.write_text(json.dumps({"version": "2026-09-16", "models": []}))
        assert pm.pool_version_from_models_json(p) == "2026-09-16"
        assert pm.pool_version_from_models_json(tmp_path / "nope.json") is None
        p.write_text(json.dumps({"models": []}))
        assert pm.pool_version_from_models_json(p) is None
