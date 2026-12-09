"""SQLite record store and the stats computation."""

import time

from orchelio_core.pool import Pool, model_meta_from_list
from orchelio_daemon.records import Record, RecordStore, compute_stats, format_stats

MODEL_LIST = [
    {"name": "org/Big", "alias": "big", "reason_effort": "", "cost_input": 0.08, "cost_output": 0.40},
    {"name": "org/Mid", "alias": "mid", "reason_effort": "", "cost_input": 0.017, "cost_output": 0.085},
    {"name": "org/Tiny", "alias": "tiny", "reason_effort": "", "cost_input": 0.0027, "cost_output": 0.0135},
]
SPEED = {"org/Big": {"sec_per_in_token": 0.01, "sec_per_out_token": 0.1},
         "org/Mid": {"sec_per_in_token": 0.001, "sec_per_out_token": 0.01}}
STATS = {"GENERAL": {"Big": {"accuracy": 80.0, "count": 100}, "Mid": {"accuracy": 55.0, "count": 100},
                     "Tiny": {"accuracy": 27.0, "count": 100}}}


def pool() -> Pool:
    return Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats=STATS, speed_by_name=SPEED)


def rec(rid, *, chosen="Mid", alias="mid", ms=1000.0, in_tok=100, out_tok=100, created=None,
        decision="single", error=None, routed=True, plan_kind="single", trace=()):
    return Record(request_id=rid, created=created or time.time(),
                  priority={"quality": 4, "cost": 3, "speed": 3}, routed=routed, plan_kind=plan_kind,
                  category="GENERAL", format="gen", input_tokens=in_tok,
                  chosen=chosen, alias=alias, single=chosen, alternatives=["tiny"], rationale="utility",
                  decision=decision, calls=[{"alias": alias, "ms": ms, "prompt_tokens": in_tok,
                                             "completion_tokens": out_tok, "note": ""}],
                  trace=list(trace), router_ms=12.0, total_ms=ms + 12.0, error=error)


class TestStore:
    def test_roundtrip_and_replace(self, tmp_path):
        st = RecordStore(tmp_path / "r.sqlite")
        r = rec("req_1", trace=["a", "b"])
        st.put(r)
        got = st.get("req_1")
        assert got == r and got.calls[0]["alias"] == "mid" and got.routed is True
        r.decision = "updated"
        st.put(r)
        assert st.get("req_1").decision == "updated" and st.count() == 1
        assert st.get("req_missing") is None
        st.close()
        # survives a reopen
        st2 = RecordStore(tmp_path / "r.sqlite")
        assert st2.get("req_1").decision == "updated"

    def test_memory_store_and_query_order(self):
        st = RecordStore(None)
        t0 = time.time()
        for i in range(5):
            st.put(rec(f"req_{i}", created=t0 + i))
        rows = st.query()
        assert [r.request_id for r in rows] == ["req_4", "req_3", "req_2", "req_1", "req_0"]
        assert [r.request_id for r in st.query(since=t0 + 3)] == ["req_4", "req_3"]
        assert [r.request_id for r in st.query(until=t0 + 1)] == ["req_0"]
        assert len(st.query(limit=2)) == 2

    def test_prune(self):
        st = RecordStore(None)
        t0 = time.time()
        st.put(rec("old", created=t0 - 100))
        st.put(rec("new", created=t0))
        assert st.prune(before=t0 - 50) == 1 and st.count() == 1 and st.get("new") is not None

    def test_old_database_gets_new_columns(self, tmp_path):
        import sqlite3
        p = tmp_path / "old.sqlite"
        db = sqlite3.connect(p)
        db.executescript("CREATE TABLE requests (request_id TEXT PRIMARY KEY, created REAL NOT NULL, "
                         "priority TEXT NOT NULL, routed INTEGER NOT NULL, plan_kind TEXT, category TEXT, "
                         "format TEXT, input_tokens INTEGER NOT NULL DEFAULT 0, chosen TEXT, alias TEXT, "
                         "single TEXT, alternatives TEXT NOT NULL DEFAULT '[]', matched_rule INTEGER, "
                         "rationale TEXT NOT NULL DEFAULT '', decision TEXT NOT NULL DEFAULT '', "
                         "calls TEXT NOT NULL DEFAULT '[]', trace TEXT NOT NULL DEFAULT '[]', "
                         "router_ms REAL NOT NULL DEFAULT 0, total_ms REAL NOT NULL DEFAULT 0, error TEXT);"
                         "INSERT INTO requests (request_id, created, priority, routed) "
                         "VALUES ('req_old', 1, '{}', 1);")
        db.commit()
        db.close()
        st = RecordStore(p)                      # opens and adds classify_ms
        assert st.get("req_old").classify_ms == 0.0
        st.put(rec("req_new"))
        assert st.get("req_new") is not None

    def test_summary_shows_classify_split(self):
        r = rec("a")
        r.router_ms, r.classify_ms = 30.0, 22.0
        assert "Router time 30 ms (classify 22, select 8)" in r.summary(pool())
        r.classify_ms = 0.0
        assert "(classify" not in r.summary(pool())

    def test_no_prompt_text_column(self, tmp_path):
        st = RecordStore(tmp_path / "r.sqlite")
        cols = [r[1] for r in st._db.execute("PRAGMA table_info(requests)").fetchall()]
        assert "prompt" not in cols and "messages" not in cols and "text" not in cols


class TestStats:
    def test_counts_and_comparison(self):
        rows = [rec("a"), rec("b", chosen="Big", alias="big", ms=10000.0),
                rec("c", chosen="Mid", alias="mid", decision="failover from big",
                    trace=["big failed (oom): x; trying next"]),
                rec("d", routed=False, chosen="Tiny", alias="tiny"),
                rec("e", error="backend_unavailable: down")]
        s = compute_stats(rows, pool())
        assert s["requests"] == 5 and s["routed"] == 4 and s["passthrough"] == 1
        assert s["errors"] == {"backend_unavailable": 1}
        assert s["answered_by"] == {"mid": 2, "big": 1} and s["plans"] == {"single": 3}
        assert s["priorities"] == {"q4c3s3": 4} and s["failovers"] == 1
        assert s["router_ms_p50"] == 12.0
        c = s["vs_biggest"]
        assert c["baseline"] == "big"
        # compute: actual = 2 × mid(100,100) + 1 × big(100,100); baseline = 3 × big(100,100)
        mid_cost = 100 / 1e6 * 0.017 + 100 / 1e6 * 0.085
        big_cost = 100 / 1e6 * 0.08 + 100 / 1e6 * 0.40
        # ratios are rounded to 3 decimals
        assert c["compute_ratio"] == round((2 * mid_cost + big_cost) / (3 * big_cost), 3)
        # time: actual total (1.012 + 10.012 + 1.012 s) vs baseline 3 × (100×0.01 + 100×0.1 = 11 s)
        assert c["time_ratio"] == round((1.012 + 10.012 + 1.012) / 33.0, 3) and c["time_n"] == 3
        # expected accuracy: (55 + 80 + 55)/3 − 80 = −16.67 pt
        assert c["expected_accuracy_delta_pt"] == -16.67 and c["accuracy_n"] == 3

    def test_empty_and_format(self):
        s = compute_stats([], pool())
        assert s["requests"] == 0 and s["vs_biggest"] == {}
        assert format_stats(s).startswith("Requests: 0")
        s2 = compute_stats([rec("a"), rec("b", chosen="Big", alias="big")], pool())
        text = format_stats(s2, since_label="(last 7d)")
        assert "Requests (last 7d): 2 (routed 2, pass-through 0)" in text
        assert "Answered by:" in text and "mid" in text and "Router latency: p50 12.0 ms" in text
        assert "vs always big: compute" in text and "expected accuracy -12.5 pt" in text

    def test_baseline_tie_goes_to_the_more_accurate_model(self):
        from orchelio_daemon.records import _biggest_mid
        p = Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats={"GENERAL": dict(STATS["GENERAL"])})
        p.meta_by_mid["Twin"] = dict(p.meta_by_mid["Big"], name="org/Twin", alias="twin")
        p.stats["GENERAL"]["Twin"] = {"accuracy": 70.0, "count": 100}     # same cost as Big, less accurate
        assert _biggest_mid(p, ["Twin", "Big", "Mid"]) == "Big"
        assert _biggest_mid(p, ["Mid", "Twin", "Big"]) == "Big"

    def test_route_only_records_are_not_compared(self):
        # /v1/route records have no calls and only router time: they must not pull the time ratio down
        route_only = rec("r", chosen="Mid", alias="mid")
        route_only.calls, route_only.total_ms = [], 12.0
        s = compute_stats([rec("a", chosen="Big", alias="big", ms=11000.0 - 12.0), route_only], pool())
        assert s["routed"] == 2 and s["executed"] == 1 and s["route_only"] == 1
        assert s["answered_by"] == {"big": 1} and s["recommended"] == {"mid": 1}
        assert s["vs_biggest"]["time_ratio"] == 1.0 and s["vs_biggest"]["time_n"] == 1
        assert "recommend-only 1" in format_stats(s) and "Recommended (route only):" in format_stats(s)
