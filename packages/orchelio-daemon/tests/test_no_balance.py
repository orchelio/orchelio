"""The free requests are used and the balance is empty (contract §11.6 step 0): the daemon does what
the account chose — the cheapest model, the most expensive one, or no answer (402) — without the kept
decisions and without asking the cloud per request, also while the cloud cannot be reached."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from test_app import MSGS  # sibling test module
from test_cloud import PLAN_SOURCE, Q10, FakeCloud, make_service  # sibling test module

from orchelio.branding import HEADER_PREFIX, RESERVED_MODEL_ID
from orchelio.schemas import Rules
from orchelio_daemon.app import create_app
from orchelio_daemon.cloud_client import CloudClient, usd
from orchelio_daemon.service import BILLING_URL, ServiceError

BALANCE = HEADER_PREFIX + "Balance"
FUTURE, PAST = "2099-01-01T00:00:00Z", "2020-01-01T00:00:00Z"
OTHER = {"quality": 5, "cost": 5, "speed": 0}


class BillingCloud(FakeCloud):
    """FakeCloud that says how the next request is paid (§11.3 `billing`) and refuses with 429 while the
    state is `empty`, as the real cloud does."""

    def __init__(self, state: str = "free", when_empty: str = "cheapest", balance: int = 0,
                 resets_at: str = FUTURE, **kw):
        super().__init__(**kw)
        self.state, self.when_empty, self.balance, self.resets_at = state, when_empty, balance, resets_at

    def billing(self) -> dict:
        return {"state": self.state, "when_empty": self.when_empty, "balance_micro": self.balance,
                "price_micro": 500}

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if self.mode == "ok" and path == "/cloud/v1/route" and self.state == "empty":
            self.requests.append(json.loads(request.content))
            return httpx.Response(429, json={"error": {
                "code": "quota_exceeded", "message": "the free requests are used and the balance is empty",
                "details": {"quota": {"used": 5, "limit": 5, "resets_at": self.resets_at},
                            "billing": self.billing()}}})
        r = super().handler(request)
        if r.status_code == 200 and path in ("/cloud/v1/status", "/cloud/v1/usage", "/cloud/v1/route"):
            body = json.loads(r.content)
            body["billing"] = self.billing()
            body["quota"]["resets_at"] = self.resets_at
            return httpx.Response(200, json=body)
        return r


def empty(when_empty: str = "cheapest", **kw) -> BillingCloud:
    return BillingCloud("empty", when_empty, **kw)


# ── the three choices ──

class TestTheChoice:
    def test_cheapest_is_the_default_choice(self):
        cloud = empty()
        svc, _ = make_service(cloud)
        plan = svc.plan_for(MSGS, Q10)
        assert plan.kind == "single" and plan.single == "Tiny" and plan.steps == ["Tiny"]
        assert plan.alternatives == ["Mid", "Big"]                # the next cheapest first
        assert plan.plan_source == "default" and plan.fallback_reason.startswith("no_balance")
        assert "cheapest eligible model tiny" in plan.rationale and BILLING_URL in plan.rationale
        counts = svc.cloud_status()["counts"]
        assert (counts["no_balance"], counts["default"], counts["quota_exceeded"]) == (1, 1, 1)

    def test_biggest_is_the_most_expensive_candidate(self):
        svc, _ = make_service(empty("biggest"))
        plan = svc.plan_for(MSGS, Q10)
        assert plan.single == "Big" and plan.alternatives == ["Mid", "Tiny"]
        assert plan.plan_source == "default" and "most expensive eligible model big" in plan.rationale

    def test_reject_refuses_the_request(self):
        svc, _ = make_service(empty("reject"))
        with pytest.raises(ServiceError) as e:
            svc.plan_for(MSGS, Q10)
        assert e.value.code == "payment_required" and BILLING_URL in e.value.message
        assert e.value.details == {"billing_url": BILLING_URL, "resets_at": FUTURE}
        assert "2099-01-01 00:00 UTC" in e.value.message
        counts = svc.cloud_status()["counts"]
        assert (counts["no_balance"], counts["default"]) == (1, 0)

    def test_the_choice_is_among_the_models_the_request_may_use(self):
        """`target` / allow / deny narrow the candidates first: the cheapest of what is left."""
        rules = Rules.model_validate({"constraints": {"deny": ["ollama/tiny"]}})
        svc, _ = make_service(empty(), rules=rules)
        assert svc.plan_for(MSGS, Q10).single == "Mid"
        svc2, _ = make_service(empty("biggest"),
                               rules=Rules.model_validate({"constraints": {"deny": ["ollama/big"]}}))
        assert svc2.plan_for(MSGS, Q10).single == "Mid"

    def test_rules_fallback_is_not_consulted(self):
        """The choice is the account's, one for all of its machines; `rules.fallback` stays what it
        was — the model for when the cloud cannot be reached."""
        # the rule sends the request to AI Routing; without it, a `fallback` that names a model answers
        # every unmatched request itself and the request never reaches AI Routing (the next test)
        rules = Rules.model_validate({"routes": [{"when": {"format": "gen"}, "use": "dynamic"}],
                                      "fallback": {"provider": "ollama", "model": "mid"}})
        cloud = empty("biggest")
        svc, _ = make_service(cloud, rules=rules)
        assert svc.plan_for(MSGS, Q10).single == "Big"
        cloud2 = BillingCloud("free")
        svc2, _ = make_service(cloud2, rules=rules)
        cloud2.mode = "down"
        plan = svc2.plan_for(MSGS, Q10)
        assert plan.plan_source == "static" and plan.single == "Mid"

    def test_a_request_a_rule_sends_to_a_fixed_model_is_still_answered(self):
        rules = Rules.model_validate({"routes": [{"when": {"format": "gen"},
                                                  "use": {"provider": "ollama", "model": "mid"}}]})
        cloud = empty("reject")
        svc, _ = make_service(cloud, rules=rules)
        plan = svc.plan_for(MSGS, Q10)
        assert plan.single == "Mid" and plan.plan_source != "default" and cloud.requests == []
        assert not (plan.fallback_reason or "").startswith("no_balance")
        # the same for a `fallback` that names a model and no rule that asks for AI Routing: every
        # request is the rules' own, so none is refused
        only_fallback = Rules.model_validate({"fallback": {"provider": "ollama", "model": "mid"}})
        cloud2 = empty("reject")
        svc2, _ = make_service(cloud2, rules=only_fallback)
        plan2 = svc2.plan_for(MSGS, Q10)
        assert plan2.single == "Mid" and cloud2.requests == []


# ── the cloud is not asked per request, and the kept decisions are not used ──

class TestWhileEmpty:
    def test_the_cloud_is_asked_once_and_then_only_by_the_status_poll(self):
        cloud = empty()
        svc, _ = make_service(cloud)
        for _ in range(4):
            assert svc.plan_for(MSGS, Q10).single == "Tiny"
        assert svc.plan_for(MSGS, OTHER).single == "Tiny"         # another shape does not ask either
        assert len(cloud.requests) == 1
        counts = svc.cloud_status()["counts"]
        assert (counts["no_balance"], counts["quota_exceeded"]) == (5, 1)

    def test_kept_decisions_are_not_used(self):
        cloud = BillingCloud("free")
        svc, _ = make_service(cloud)
        assert svc.plan_for(MSGS, Q10).plan_source == "cloud"
        assert svc.plan_for(MSGS, Q10).plan_source == "cache"
        cloud.state = "empty"
        svc.refresh_cloud_state()                                 # the status poll hears it
        plan = svc.plan_for(MSGS, Q10)
        assert plan.plan_source == "default" and plan.single == "Tiny"
        assert svc.plan_cache.usable() == 1                       # the decision is kept, only not used
        assert len(cloud.requests) == 1

    def test_the_usage_report_brings_the_news_too(self):
        """Between two status reads the daemon answers from its kept decisions; the report of those
        uses is answered with the billing, so it knows within a minute."""
        cloud = BillingCloud("free")
        svc, _ = make_service(cloud)
        svc.route(MSGS, Q10)
        svc.route(MSGS, Q10)                                      # from the kept decision
        cloud.state = "empty"
        assert svc.plan_for(MSGS, Q10).plan_source == "cache"     # not heard yet
        assert svc.report_usage()["accepted"] >= 1
        assert svc.plan_for(MSGS, Q10).plan_source == "default"

    def test_a_top_up_brings_ai_routing_back_with_the_next_status_read(self):
        cloud = empty()
        svc, _ = make_service(cloud)
        assert svc.plan_for(MSGS, Q10).plan_source == "default"
        cloud.state, cloud.balance = "paid", 5_000_000
        assert svc.plan_for(MSGS, Q10).plan_source == "default"   # not heard yet (at most a minute)
        svc.refresh_cloud_state()
        plan = svc.plan_for(MSGS, Q10)
        assert plan.plan_source == "cloud" and plan.single == "Mid" and plan.fallback_reason is None
        assert svc.plan_for(MSGS, Q10).plan_source == "cache"     # and the kept decisions are used again

    def test_the_end_of_the_period_sends_the_next_request_to_the_cloud(self):
        """The daemon knows when the free requests come back, so it does not wait for the poll."""
        cloud = empty()
        svc, _ = make_service(cloud)
        assert svc.plan_for(MSGS, Q10).plan_source == "default"
        svc.cloud.billing = {**svc.cloud.billing, "resets_at": PAST}      # as if that time had come
        cloud.state = "free"
        assert svc.plan_for(MSGS, Q10).plan_source == "cloud" and len(cloud.requests) == 2

    def test_a_cloud_that_still_says_empty_is_believed_whatever_the_date(self):
        cloud = empty("biggest", resets_at=PAST)
        svc, _ = make_service(cloud)
        for _ in range(2):
            plan = svc.plan_for(MSGS, Q10)
            assert plan.single == "Big" and plan.fallback_reason.startswith("no_balance")
        assert len(cloud.requests) == 2                           # asked each time: the date has passed

    def test_a_changed_choice_is_heard_with_the_next_status_read(self):
        cloud = empty()
        svc, _ = make_service(cloud)
        assert svc.plan_for(MSGS, Q10).single == "Tiny"
        cloud.when_empty = "biggest"
        svc.refresh_cloud_state()
        assert svc.plan_for(MSGS, Q10).single == "Big"
        cloud.when_empty = "reject"
        svc.refresh_cloud_state()
        with pytest.raises(ServiceError):
            svc.plan_for(MSGS, Q10)


# ── the cloud cannot be reached: what was last heard stays in force ──

class TestUnreachable:
    def test_the_choice_holds_while_the_cloud_is_down(self):
        cloud = empty("reject")
        svc, _ = make_service(cloud)
        with pytest.raises(ServiceError):
            svc.plan_for(MSGS, Q10)
        cloud.mode = "down"
        assert svc.refresh_cloud_state() is None                  # the poll fails; nothing is forgotten
        with pytest.raises(ServiceError) as e:
            svc.plan_for(MSGS, Q10)
        assert e.value.code == "payment_required"
        cloud.mode, cloud.state = "ok", "free"
        svc.refresh_cloud_state()
        assert svc.plan_for(MSGS, Q10).plan_source == "cloud"

    def test_the_choice_holds_across_a_restart_without_the_cloud(self, tmp_path):
        cloud = empty("biggest")
        svc, _ = make_service(cloud, config_dir=tmp_path)
        assert svc.plan_for(MSGS, Q10).single == "Big"
        assert json.loads(svc.store.meta_get("billing"))["when_empty"] == "biggest"
        down = BillingCloud("free")
        down.mode = "down"
        again, _ = make_service(down, config_dir=tmp_path)        # a new process, the cloud unreachable
        plan = again.plan_for(MSGS, Q10)
        assert plan.single == "Big" and plan.fallback_reason.startswith("no_balance")
        assert down.requests == []

    def test_an_outage_without_an_empty_balance_is_the_usual_fallback(self):
        cloud = BillingCloud("paid", "reject", balance=5_000)
        svc, _ = make_service(cloud)
        assert svc.plan_for(MSGS, Q10).plan_source == "cloud"
        cloud.mode = "down"
        assert svc.plan_for(MSGS, Q10).plan_source == "cache"     # the kept decision, as before
        plan = svc.plan_for(MSGS, OTHER)
        assert plan.plan_source == "default" and plan.single == "Tiny"     # the cheapest candidate
        assert plan.fallback_reason.startswith("http_503")


# ── how often the status is read ──

class TestPollCadence:
    def test_one_minute_while_empty_ten_seconds_while_refusing(self):
        cloud = BillingCloud("free")
        svc, _ = make_service(cloud)
        assert svc.cloud_poll_interval() == 300.0                 # nothing heard yet
        svc.refresh_cloud_state()
        assert svc.cloud_poll_interval() == 300.0
        cloud.state = "paid"
        svc.refresh_cloud_state()
        assert svc.cloud_poll_interval() == 300.0
        cloud.state = "empty"
        svc.refresh_cloud_state()
        assert svc.cloud_poll_interval() == 60.0
        cloud.when_empty = "biggest"
        svc.refresh_cloud_state()
        assert svc.cloud_poll_interval() == 60.0
        cloud.when_empty = "reject"
        svc.refresh_cloud_state()
        assert svc.cloud_poll_interval() == 10.0
        # past the end of the period the daemon keeps reading until the cloud says the requests are back
        svc.cloud.billing = {**svc.cloud.billing, "resets_at": PAST}
        assert svc.cloud_poll_interval() == 10.0
        cloud.state = "free"
        svc.refresh_cloud_state()
        assert svc.cloud_poll_interval() == 300.0
        assert svc.cloud_poll_interval(5.0) == 5.0                # a shorter normal interval is kept

    def test_the_poll_thread_reads_sooner_once_the_balance_is_empty(self):
        import time
        cloud = empty("reject")
        svc, _ = make_service(cloud)
        svc.settings.reject_poll_s = 0.02
        with pytest.raises(ServiceError):
            svc.plan_for(MSGS, Q10)
        t = svc.start_cloud_poll(interval_s=3600.0)               # the normal interval never comes
        try:
            deadline = time.time() + 5.0
            while cloud.status_reads < 2 and time.time() < deadline:
                time.sleep(0.01)
        finally:
            svc.stop_cloud_poll()
            t.join(timeout=2.0)
        assert cloud.status_reads >= 2


# ── what the application and the user see ──

class TestSurface:
    def _client(self, cloud, **kw):
        svc, _ = make_service(cloud, **kw)
        return TestClient(create_app(svc.settings, service=svc)), svc

    def test_the_header_says_the_balance_is_empty(self):
        c, svc = self._client(empty())
        r = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS})
        assert r.status_code == 200 and r.json()["model"] == "tiny"
        assert r.headers[BALANCE] == "empty" and r.headers[PLAN_SOURCE] == "default"
        summary = c.get(f"/v1/explain/{r.headers['X-Request-Id']}").json()["summary"]
        assert "no_balance" in summary
        r = c.post("/v1/route", json={"messages": MSGS})
        assert r.status_code == 200 and r.headers[BALANCE] == "empty" and r.json()["model"]["model"] == "tiny"

    def test_no_header_while_the_request_is_paid_for(self):
        c, svc = self._client(BillingCloud("paid", balance=5_000))
        r = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS})
        assert r.status_code == 200 and BALANCE not in r.headers and r.headers[PLAN_SOURCE] == "cloud"
        r = c.post("/v1/chat/completions", json={"model": "tiny", "messages": MSGS})    # a named model
        assert r.status_code == 200 and BALANCE not in r.headers

    def test_reject_is_402_with_the_billing_page(self):
        c, svc = self._client(empty("reject"))
        for path, body in (("/v1/chat/completions", {"model": RESERVED_MODEL_ID, "messages": MSGS}),
                           ("/v1/route", {"messages": MSGS})):
            r = c.post(path, json=body)
            assert r.status_code == 402
            err = r.json()["error"]
            assert err["code"] == "payment_required" and BILLING_URL in err["message"]
            assert err["details"] == {"billing_url": BILLING_URL, "resets_at": FUTURE}
            assert r.headers["X-Request-Id"]
        # a request that names its model is not an AI Routing request: answered
        r = c.post("/v1/chat/completions", json={"model": "mid", "messages": MSGS})
        assert r.status_code == 200 and r.json()["model"] == "mid"
        # and so is a streamed AI Routing request refused, before anything is streamed
        r = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS,
                                                  "stream": True})
        assert r.status_code == 402

    def test_status_shows_the_balance(self):
        svc, _ = make_service(BillingCloud("paid", balance=4_999_500))
        text, code = svc.status_report()
        assert code == 0 and "  balance: $4.9995 (9,999 requests at $0.0005 each)" in text
        assert "balance is empty" not in text and "plan free" not in text

    def test_status_says_which_model_answers_while_the_balance_is_empty(self):
        svc, _ = make_service(empty())
        text, code = svc.status_report()
        assert code == 1 and "  balance: $0 (0 requests at $0.0005 each)" in text
        assert ("the free requests of this period are used and the balance is empty: AI Routing requests "
                "go to the cheapest model a request may use (now: tiny), as this account chose, until the "
                "free requests come back at 2099-01-01 00:00 UTC or you top up") in text
        assert BILLING_URL in text
        svc2, _ = make_service(empty("biggest"))
        assert "go to the most expensive model a request may use (now: big)" in svc2.status_report()[0]
        svc3, _ = make_service(empty("reject"))
        text3, code3 = svc3.status_report()
        assert code3 == 1 and "AI Routing requests are refused (HTTP 402), as this account chose" in text3

    def test_status_says_what_holds_while_the_cloud_is_down(self):
        cloud = empty("biggest")
        svc, _ = make_service(cloud)
        svc.plan_for(MSGS, Q10)
        cloud.mode = "down"
        text, code = svc.status_report()
        assert code == 1 and "Cloud: NOT reachable" in text
        assert "when the cloud last answered, the free requests of this period were used" in text
        assert "most expensive model a request may use (now: big)" in text
        assert "balance empty 1" in text                          # the counter line


# ── what the client keeps of the cloud's words ──

class TestWhatIsKept:
    def _client(self) -> CloudClient:
        return CloudClient("https://cloud.test", "ock_test", pool_name="ollama-q4",
                           transport=httpx.MockTransport(lambda r: httpx.Response(500)))

    def test_only_known_words_are_kept(self):
        c = self._client()
        heard = []
        c.on_billing = heard.append
        c.note_billing({"state": "empty", "when_empty": "reject", "balance_micro": 12, "price_micro": 500},
                       {"resets_at": FUTURE})
        assert c.billing == {"state": "empty", "when_empty": "reject", "balance_micro": 12,
                             "price_micro": 500, "resets_at": FUTURE}
        assert c.balance_empty() == c.billing and len(heard) == 1
        c.note_billing(dict(c.billing), {"resets_at": FUTURE})    # the same again: nothing to save
        assert len(heard) == 1
        c.note_billing({"state": "empty", "when_empty": "smallest"}, None)   # an unknown choice: the default
        assert c.billing["when_empty"] == "cheapest" and c.billing["resets_at"] is None
        assert c.balance_empty() is not None                      # no date known: empty until told otherwise
        c.note_billing({"state": "frozen", "when_empty": "reject"}, None)    # an unknown state: not said
        assert c.billing is None and c.balance_empty() is None and heard[-1] is None
        c.note_billing(None, None)
        assert c.billing is None
        c.close()

    def test_empty_ends_with_the_period(self):
        c = self._client()
        c.note_billing({"state": "empty", "when_empty": "cheapest"}, {"resets_at": "2026-12-07T00:00:00Z"})
        end = 1796601600.0                                        # 2026-12-07T00:00:00Z
        assert c.balance_empty(now=end - 1) is not None
        assert c.balance_empty(now=end) is None
        for state in ("free", "paid"):
            c.note_billing({"state": state, "when_empty": "reject"}, {"resets_at": FUTURE})
            assert c.balance_empty() is None
        c.close()

    def test_a_cloud_that_does_not_send_billing_is_asked_again_after_the_next_status_read(self):
        cloud = FakeCloud("quota")                                # 429 without `billing`, status without it
        svc, _ = make_service(cloud)
        assert svc.plan_for(MSGS, Q10).single == "Tiny"
        assert svc.plan_for(MSGS, Q10).single == "Tiny" and len(cloud.requests) == 1
        svc.refresh_cloud_state()                                 # says nothing about billing
        assert svc.cloud.billing is None
        cloud.mode = "ok"
        assert svc.plan_for(MSGS, Q10).plan_source == "cloud" and len(cloud.requests) == 2

    def test_amounts_are_shown_in_dollars(self):
        assert usd(4_999_500) == "$4.9995" and usd(0) == "$0" and usd(None) == "$0"
        assert usd(1_234_567_800) == "$1,234.5678"
