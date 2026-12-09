"""A model row marked `"routing": false` is listed and answers a request that names it, but nothing
chooses it on its own: not the cloud's candidates, not the defaults the daemon falls back to without a
selection, not the "always the biggest model" baseline."""

from __future__ import annotations

from test_app import MSGS  # sibling test module
from test_cloud import Q10, FakeCloud, make_service  # sibling test module
from test_no_balance import empty  # sibling test module

from orchelio.schemas import Rules
from orchelio_core.pool import Pool, model_meta_from_list
from orchelio_daemon.records import _biggest_mid


def mark(svc, mid: str) -> None:
    svc.pool.meta_by_mid[mid]["routing"] = False


class TestTheDaemonNeverChoosesIt:
    def test_it_is_not_sent_to_the_cloud_as_a_candidate(self):
        cloud = FakeCloud()
        svc, _ = make_service(cloud)
        mark(svc, "Big")
        svc.plan_for(MSGS, Q10)
        assert cloud.requests[0]["candidates"] == ["mid", "tiny"]

    def test_the_cheapest_default_skips_it(self):
        svc, _ = make_service(empty())
        mark(svc, "Tiny")
        plan = svc.plan_for(MSGS, Q10)
        assert plan.single == "Mid" and "Tiny" not in plan.alternatives

    def test_the_most_expensive_default_skips_it(self):
        svc, _ = make_service(empty("biggest"))
        mark(svc, "Big")
        plan = svc.plan_for(MSGS, Q10)
        assert plan.single == "Mid" and "Big" not in plan.alternatives
        assert "(now: mid)" in svc.no_balance_line({"when_empty": "biggest"})

    def test_without_a_cloud_key_the_default_skips_it(self):
        svc, _ = make_service(None, key=None)
        svc.selector = None                         # no stand-in either: the cheapest-model tail
        mark(svc, "Tiny")
        plan = svc.plan_for(MSGS, Q10)
        assert plan.plan_source == "default" and plan.single == "Mid"

    def test_a_rule_that_names_it_is_obeyed(self):
        rules = Rules.model_validate({"fallback": {"provider": "ollama", "model": "big"}})
        svc, _ = make_service(FakeCloud(), rules=rules)
        mark(svc, "Big")
        plan = svc.plan_for(MSGS, Q10)
        assert plan.single == "Big" and plan.alternatives == ["Mid", "Tiny"]

    def test_it_is_not_the_baseline(self):
        rows = [{"name": "org/Big", "alias": "big", "cost_input": 0.08, "cost_output": 0.40,
                 "routing": False},
                {"name": "org/Mid", "alias": "mid", "cost_input": 0.017, "cost_output": 0.085}]
        pool = Pool(meta_by_mid=model_meta_from_list(rows), stats={})
        assert _biggest_mid(pool, ["Big", "Mid"]) == "Mid"
        assert _biggest_mid(pool, ["Big"]) is None


class TestTheCloudsWordReachesTheTable:
    def test_the_mark_survives_the_merge_and_its_absence_keeps_the_shipped_word(self):
        svc, _ = make_service(FakeCloud())
        row = {"id": "x-model", "name": "x-model", "reason_effort": "medium", "provider": "google",
               "cost_input": 4.0, "cost_output": 20.0}
        assert svc._merge_cloud_model(dict(row, routing=False))["routing"] is False
        assert "routing" not in svc._merge_cloud_model(row)
        svc._shipped_cache = {"x-model_medium": {"routing": False}}
        assert svc._merge_cloud_model(row)["routing"] is False
        assert svc._merge_cloud_model(dict(row, routing=None))["routing"] is False
