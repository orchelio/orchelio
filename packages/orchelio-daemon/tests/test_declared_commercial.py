"""Self-declared commercial models (contract §7 `rules.models`).

A model outside the measured table can be used by declaring a quality estimate — including a
commercial one that a vendor has just released. These tests
cover the three places the daemon has to know about such a model: whether it is a candidate at all
(its vendor needs a key), which backend it is called through, and what the cloud is told about it.
"""

from __future__ import annotations

from local_brain import local_selector  # sibling test module: the optional local selection, or skip
from test_app import MSGS, OUT_TOK, SPEED, STATS, FakeDispatcher

from orchelio.schemas import Rules
from orchelio_core.pool import Pool, model_meta_from_list
from orchelio_core.route import Features
from orchelio_daemon.backend import FakeBackend
from orchelio_daemon.cloud_client import CloudClient
from orchelio_daemon.service import Service
from orchelio_daemon.settings import Settings

# a pool with one local and one commercial row, so that a declaration can inherit openai's request shape
MIXED = [
    {"name": "org/Big", "alias": "big", "cost_input": 0.08, "cost_output": 0.40},
    {"name": "vendor/Sol", "alias": "sol", "cost_input": 1.25, "cost_output": 10.0, "provider": "openai",
     "backend": "responses", "cost_unit": "usd_per_mtok", "logprobs": False},
]
MIXED_SPEED = {**SPEED, "vendor/Sol": {"sec_per_in_token": 0.0001, "sec_per_out_token": 0.002}}
MIXED_OUT = {**OUT_TOK, ("vendor/Sol", "gen"): 200}
MIXED_STATS = {"GENERAL": {**STATS["GENERAL"], "Sol": {"accuracy": 88.0, "count": 100}}}

NEW_GPT = {"ref": {"provider": "openai", "model": "gpt-new"}, "quality": 10,
           "price": {"input": 2.5, "output": 10.0}, "context_window": 400000}
NEW_VENDOR = {"ref": {"provider": "mistral", "model": "large-3"}, "quality": 8,
              "price": {"input": 2.0, "output": 6.0}, "backend": "openai_compat",
              "base_url": "https://api.mistral.ai/v1"}


def make_service(rules_models: list[dict], *, keys: dict[str, str] | None = None, monkeypatch=None,
                 installed=("big", "sol")) -> Service:
    for name, value in (keys or {}).items():
        monkeypatch.setenv(name, value)
    settings = Settings(config_dir=None)
    pool = Pool(meta_by_mid=model_meta_from_list(MIXED), stats=MIXED_STATS, table={"GENERAL": "Big"},
                speed_by_name=MIXED_SPEED, out_tok_by_task=MIXED_OUT, version="test-pool")
    rules = Rules.model_validate({"models": rules_models}) if rules_models else None
    be = FakeBackend({a: f"{a} says hi" for a in installed}, installed=list(installed))
    # local mode: the pool carries the statistics and the optional local selector selects (local_brain.py)
    return Service(settings, backend=be, pool=pool, dispatcher=FakeDispatcher(), rules=rules,
                   selector=local_selector())


class TestCandidacy:
    def test_declared_commercial_is_a_candidate_when_its_vendor_has_a_key(self, monkeypatch):
        """quality 10 → accuracy 100, so a quality-only request must choose it over the measured Big."""
        svc = make_service([NEW_GPT], keys={"OPENAI_API_KEY": "sk-test"}, monkeypatch=monkeypatch)
        plan = svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0})
        assert plan.single == "gpt-new"
        assert svc.executor.context_overrides == {"gpt-new": 400000}

    def test_without_a_key_for_the_vendor_it_is_not_a_candidate(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        svc = make_service([NEW_GPT], monkeypatch=monkeypatch)
        plan = svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0})
        assert plan.single == "Sol"          # the measured rows only, as before the declaration

    def test_a_local_declaration_still_needs_the_model_installed(self, monkeypatch):
        mine = {"ref": {"provider": "ollama", "model": "my-ft:latest"}, "quality": 10}
        svc = make_service([mine], monkeypatch=monkeypatch, installed=("big", "sol", "my-ft:latest"))
        assert svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0}).single == "my-ft:latest"
        svc2 = make_service([mine], monkeypatch=monkeypatch, installed=("big", "sol"))
        assert svc2.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0}).single == "Sol"

    def test_the_price_is_used_as_dollars_not_as_a_compute_proxy(self, monkeypatch):
        """A cost-only request must prefer the cheap local model: the declaration's $2.5/$10 are real
        money, so they must not be scaled by LOCAL_USD_PER_RELATIVE the way a local row's figures are."""
        svc = make_service([NEW_GPT], keys={"OPENAI_API_KEY": "sk-test"}, monkeypatch=monkeypatch)
        pool = svc.pool
        from orchelio_core.utility import cost_pair
        from orchelio_daemon import rule_models
        merged = rule_models.pool_with_rule_models(pool, svc.rules)
        assert cost_pair(merged.meta_by_mid["gpt-new"]) == (2.5, 10.0)
        assert cost_pair(merged.meta_by_mid["Big"])[0] < 0.08          # the local row is scaled down


class TestBackend:
    def test_a_new_model_of_a_known_vendor_inherits_its_request_shape(self, monkeypatch):
        svc = make_service([NEW_GPT], keys={"OPENAI_API_KEY": "sk-test"}, monkeypatch=monkeypatch)
        rows = svc._declared_commercial()
        assert rows["gpt-new"]["provider"] == "openai"
        assert rows["gpt-new"]["backend"] == "responses"        # from the pool's openai row
        assert rows["gpt-new"]["cost_unit"] == "usd_per_mtok"
        assert svc.provider_of_alias("gpt-new") == "openai"     # or the request would go to Ollama
        assert svc.provider_of_alias("big") == "ollama"

    def test_a_new_vendor_must_declare_its_request_shape(self, monkeypatch, caplog):
        svc = make_service([NEW_VENDOR], keys={"MISTRAL_API_KEY": "x"}, monkeypatch=monkeypatch)
        rows = svc._declared_commercial()
        assert rows["large-3"]["backend"] == "openai_compat"
        assert rows["large-3"]["base_url"] == "https://api.mistral.ai/v1"
        assert svc.provider_of_alias("large-3") == "mistral"
        # ... and without it the daemon says so instead of calling the wrong place
        bare = dict(NEW_VENDOR)
        bare.pop("backend"), bare.pop("base_url")
        svc2 = make_service([bare], monkeypatch=monkeypatch)
        with caplog.at_level("WARNING"):
            assert svc2._declared_commercial() == {}
        assert "no `backend`" in caplog.text

    def test_declaring_a_measured_model_is_refused(self, monkeypatch):
        import pytest

        from orchelio_daemon.service import ServiceError
        clash = {"ref": {"provider": "openai", "model": "sol"}, "quality": 9,
                 "price": {"input": 1, "output": 2}}
        svc = make_service([clash], keys={"OPENAI_API_KEY": "sk-test"}, monkeypatch=monkeypatch)
        with pytest.raises(ServiceError, match="measured DB"):
            svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0})


class TestWire:
    def test_the_cloud_is_told_the_vendor_and_the_price(self, monkeypatch):
        """The cloud holds the statistics but not the user's rules, so a commercial declaration has to
        carry its price there — otherwise the cloud could not weigh its cost (contract §11.2)."""
        svc = make_service([NEW_GPT, {"ref": {"provider": "ollama", "model": "mine"}, "quality": 6}],
                           keys={"OPENAI_API_KEY": "sk-test"}, monkeypatch=monkeypatch,
                           installed=("big", "sol", "mine"))
        from orchelio_daemon import rule_models
        pool = rule_models.pool_with_rule_models(svc.pool, svc.rules)
        client = CloudClient("https://cloud.test", "ock_test", pool_name="mixed")
        f = Features(category="GENERAL", format="gen", input_tokens=10,
                     priority={"quality": 10, "cost": 0, "speed": 0},
                     candidates=["Big", "gpt-new", "mine"])
        body = client.build_request(f, pool, max_alternatives=3, loaded=set(), conf_supported=False)
        client.close()
        by_id = {d["id"]: d for d in body["declared"]}
        assert set(by_id) == {"gpt-new", "mine"}
        assert by_id["gpt-new"]["provider"] == "openai"
        assert by_id["gpt-new"]["price"] == {"input": 2.5, "output": 10.0}
        assert by_id["gpt-new"]["context_window"] == 400000
        assert "provider" not in by_id["mine"] and "price" not in by_id["mine"]   # local: unchanged


class TestStartupOrder:
    def test_the_vendor_map_is_built_after_the_rules_are_loaded(self, monkeypatch, tmp_path, caplog):
        """`_attach_commercial_backends` runs before `self.rules` exists (the vendor map comes from
        the model table). Reading the declarations there must not raise: the broad `except` would
        turn that into "commercial backends not built" and leave *every* commercial model
        uncallable. The rules are read from disk here, as `serve` does."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        (tmp_path / "routing_rules.yaml").write_text(
            "models:\n  - ref: {provider: openai, model: gpt-new}\n    quality: 9\n"
            "    price: {input: 2.5, output: 10}\nroutes: []\nfallback: dynamic\n", encoding="utf-8")
        settings = Settings(config_dir=tmp_path)
        pool = Pool(meta_by_mid=model_meta_from_list(MIXED), stats=MIXED_STATS, table={"GENERAL": "Big"},
                    speed_by_name=MIXED_SPEED, out_tok_by_task=MIXED_OUT, version="test-pool")
        with caplog.at_level("WARNING"):
            svc = Service(settings, pool=pool, dispatcher=FakeDispatcher())
        assert "commercial backends not built" not in caplog.text
        assert "has no attribute 'rules'" not in caplog.text
        # the declaration is in the vendor map, next to the measured row it inherits its shape from
        assert svc.backend.backends["openai"].list_models() == ["gpt-new", "sol"]
        assert svc.provider_of_alias("gpt-new") == "openai"


class TestOlderCloud:
    """A cloud that does not know `declared[].provider` / `price` refuses the whole request with a
    400, which reads like an outage and would push every request to the offline fallback. The daemon
    leaves the declared commercial models out, says so once, and carries on with the measured ones."""

    def _service(self, monkeypatch, cloud):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        settings = Settings(config_dir=None)
        pool = Pool(meta_by_mid=model_meta_from_list(MIXED), stats=MIXED_STATS, table={"GENERAL": "Big"},
                    speed_by_name=MIXED_SPEED, out_tok_by_task=MIXED_OUT, version="test-pool")
        rules = Rules.model_validate({"models": [NEW_GPT]})
        be = FakeBackend({"big": "b", "sol": "s"}, installed=["big", "sol"])
        return Service(settings, backend=be, pool=pool, dispatcher=FakeDispatcher(), rules=rules,
                       cloud=cloud)

    def test_the_declared_model_is_left_out_and_the_rest_still_routes(self, monkeypatch):
        from orchelio_core.route import Plan
        from orchelio_daemon.cloud_client import CloudUnavailable

        class OldCloud:
            pool_name = "mixed"
            lease_until = None

            def __init__(self):
                self.seen: list[list[str]] = []

            def route(self, features, pool, **kw):
                self.seen.append(sorted(features.candidates))
                if any(pool.meta_by_mid.get(m, {}).get("declared") for m in features.candidates):
                    raise CloudUnavailable("invalid_request",
                                           "body.declared.0.provider: Extra inputs are not permitted")
                return Plan(kind="single", steps=["Sol"], single="Sol", category=features.category,
                            format=features.format, plan_source="cloud", rationale="old cloud")

        cloud, notes = OldCloud(), []
        svc = self._service(monkeypatch, cloud)
        svc.notice = notes.append
        plan = svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0})
        assert plan.single == "Sol" and plan.plan_source == "cloud"     # not the offline fallback
        assert cloud.seen[0] != cloud.seen[1] and "gpt-new" not in cloud.seen[1]
        assert len(notes) == 1 and "does not understand a self-declared commercial model" in notes[0]
        assert "gpt-new" in notes[0]
        # the next request does not try again, and says nothing more
        svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0})
        assert len(notes) == 1 and "gpt-new" not in cloud.seen[-1]

    def test_an_empty_candidate_list_never_reaches_the_cloud(self, monkeypatch):
        """A `target` naming a model with no key leaves nothing eligible. Before, the daemon asked the
        cloud to validate an empty list and logged its 400 as an outage."""
        import pytest

        from orchelio_daemon.service import ServiceError

        class Loud:
            pool_name = "mixed"
            lease_until = None
            called = False

            def route(self, features, pool, **kw):
                Loud.called = True
                raise AssertionError("the cloud must not be asked with no candidates")

        svc = self._service(monkeypatch, Loud())
        with pytest.raises(ServiceError, match="left nothing to route to"):
            svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0}, target=["nope"])
        assert Loud.called is False

    def test_a_declared_only_request_does_not_retry_with_an_empty_list(self, monkeypatch):
        """`target: [the declared model]` leaves nothing after dropping it, so the retry would ask the
        cloud to validate an empty list — a second 400 in the log for no gain."""
        from orchelio_core.route import Plan
        from orchelio_daemon.cloud_client import CloudUnavailable

        class OldCloud:
            pool_name = "mixed"
            lease_until = None
            calls = 0

            def route(self, features, pool, **kw):
                OldCloud.calls += 1
                if not features.candidates:
                    raise AssertionError("asked with no candidates")
                if any(pool.meta_by_mid.get(m, {}).get("declared") for m in features.candidates):
                    raise CloudUnavailable("invalid_request", "body.declared.0.price: Extra inputs")
                return Plan(kind="single", steps=["Sol"], single="Sol", plan_source="cloud")

        svc = self._service(monkeypatch, OldCloud())
        svc.notice = lambda m: None
        plan = svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0}, target=["gpt-new"])
        assert plan.single == "gpt-new" and plan.plan_source == "default"   # the only candidate
        assert OldCloud.calls == 1                                         # no second, empty call

class TestRulesCheckKeys:
    def test_a_key_file_for_a_vendor_outside_the_table_counts(self, monkeypatch, tmp_path):
        """`providers set localapi` writes providers/localapi; `rules check` must see it although the
        vendor has no environment variable."""
        settings = Settings(config_dir=tmp_path)
        (tmp_path / "providers").mkdir()
        (tmp_path / "providers" / "localapi").write_text("dummy-key\n")
        pool = Pool(meta_by_mid=model_meta_from_list(MIXED), stats=MIXED_STATS, table={"GENERAL": "Big"},
                    speed_by_name=MIXED_SPEED, out_tok_by_task=MIXED_OUT, version="test-pool")
        text = ("models:\n  - ref: {provider: localapi, model: falcon3:1b}\n    quality: 6\n"
                "    price: {input: 0.1, output: 0.4}\n    backend: openai_compat\n"
                "    base_url: http://127.0.0.1:11434/v1\n")
        import yaml
        rules = Rules.model_validate(yaml.safe_load(text))
        be = FakeBackend({"big": "b"}, installed=["big"])
        svc = Service(settings, backend=be, pool=pool, dispatcher=FakeDispatcher(), rules=rules)
        assert "localapi" in svc.check_machine().providers_with_key
        from orchelio_daemon import rules_check
        lines = [f.line() for f in rules_check.check(text, svc.check_machine())]
        assert not any("no Provider API Key for localapi" in ln for ln in lines)


class TestBaselineUnits:
    def test_the_biggest_model_is_compared_in_one_unit(self):
        """`_biggest_mid` (the offline fallback and the stats baseline) must not compare raw
        `cost_output`: that mixes a local row's compute proxy with a commercial row's dollars, and in
        a mixed pool the answer would always be commercial."""
        from orchelio_core.pool import Pool as P
        from orchelio_daemon.records import _biggest_mid
        pool = P(meta_by_mid=model_meta_from_list(MIXED), stats=MIXED_STATS, table={},
                 speed_by_name=MIXED_SPEED, out_tok_by_task=MIXED_OUT, version="t")
        # Big: 0.40 relative (x 0.0125 = $0.005) vs Sol: $10.0 → Sol is genuinely the costlier one
        assert _biggest_mid(pool, ["Big", "Sol"]) == "Sol"
        # ... but a local row whose proxy number is larger than a cheap API's dollars must not win
        pool.meta_by_mid["Big"]["cost_output"] = 400.0        # proxy, = $5.0 after scaling
        pool.meta_by_mid["Sol"]["cost_output"] = 9.0          # dollars
        assert _biggest_mid(pool, ["Big", "Sol"]) == "Sol"
        pool.meta_by_mid["Sol"]["cost_output"] = 1.0
        assert _biggest_mid(pool, ["Big", "Sol"]) == "Big"


class TestExcludedNote:
    def test_a_tripped_declared_model_is_named_once(self, monkeypatch):
        """When a declared model trips the breaker, the rationale must name it: looked up in the
        shipped pool the name is empty ("(temporarily excluded after failures: )"), and a cached plan
        must not collect the note again on every request."""
        from orchelio_core.route import Plan

        class Cloud:
            pool_name = "mixed"
            lease_until = None

            def route(self, features, pool, **kw):
                return Plan(kind="single", steps=["Sol"], single="Sol", category=features.category,
                            format=features.format, plan_source="cloud", rationale="cloud says Sol")

        svc = make_service([NEW_GPT], keys={"OPENAI_API_KEY": "sk-test"}, monkeypatch=monkeypatch)
        svc.cloud = Cloud()
        svc.notice = lambda m: None
        svc.monitor.excluded = lambda: {"gpt-new"}          # the declared model is the tripped one
        p1 = svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0})
        assert p1.rationale.endswith("(temporarily excluded after failures: gpt-new)")
        p2 = svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0})   # served from the cache
        assert p2.rationale.count("temporarily excluded") == 1
        svc.monitor.excluded = lambda: {"not-in-any-pool"}
        p3 = svc.plan_for(MSGS, {"quality": 5, "cost": 5, "speed": 0})
        assert "temporarily excluded" not in p3.rationale


class TestReasoningEffort:
    """Whose reasoning effort is used: the effort follows whoever chose the
    model. AI Routing chose from the table, whose accuracy and cost are the numbers for the effort it was
    measured at, so the table's effort wins and the caller hears about it once. A named model or a rule's
    fixed model was chosen outside the table, so the caller's effort is honoured."""

    def _svc(self, monkeypatch, plan_source="cloud"):
        from orchelio_core.route import Plan

        class Cloud:
            pool_name = "mixed"
            lease_until = None

            def route(self, features, pool, **kw):
                return Plan(kind="single", steps=["Sol"], single="Sol", category=features.category,
                            format=features.format, plan_source=plan_source, rationale="cloud says Sol")

        svc = make_service([], keys={"OPENAI_API_KEY": "sk-test"}, monkeypatch=monkeypatch)
        svc.pool.meta_by_mid["Sol"]["decoding"] = {"effort": "medium"}
        svc.cloud = Cloud()
        svc.notes = []
        svc.notice = svc.notes.append
        return svc

    def test_ai_routing_keeps_the_tables_effort_and_says_so_once(self, monkeypatch):
        svc = self._svc(monkeypatch)
        plan = svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0})
        opts, note = svc._apply_effort(plan, {"num_predict": 8}, "high")
        assert opts == {"num_predict": 8}                      # the request's effort is not passed on
        assert "AI Routing calls sol at 'medium'" in note
        assert len(svc.notes) == 1 and "reasoning effort 'high'" in svc.notes[0]
        svc._apply_effort(plan, None, "high")                  # the same ask does not repeat the notice
        assert len(svc.notes) == 1

    def test_the_same_effort_passes_without_a_word(self, monkeypatch):
        svc = self._svc(monkeypatch)
        plan = svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0})
        opts, note = svc._apply_effort(plan, {"num_predict": 8}, "medium")
        assert opts == {"num_predict": 8} and note == "" and svc.notes == []

    def test_a_rule_decided_plan_honours_the_caller(self, monkeypatch):
        svc = self._svc(monkeypatch, plan_source="local")      # a rule's fixed `use` chose the model
        plan = svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0})
        opts, note = svc._apply_effort(plan, {"num_predict": 8}, "high")
        assert opts == {"num_predict": 8, "effort": "high"}
        assert "as requested" in note and svc.notes == []

    def test_a_local_model_has_no_effort(self, monkeypatch):
        svc = self._svc(monkeypatch)
        plan = svc.plan_for(MSGS, {"quality": 10, "cost": 0, "speed": 0})
        plan.single = plan.steps[0] = "Big"                    # an Ollama row
        opts, note = svc._apply_effort(plan, {"num_predict": 8}, "high")
        assert opts == {"num_predict": 8} and note == "" and svc.notes == []

    def test_the_http_layer_reads_both_openai_spellings(self):
        from orchelio_daemon.app import requested_effort
        assert requested_effort({"reasoning_effort": "High"}) == "high"
        assert requested_effort({"reasoning": {"effort": "low"}}) == "low"
        assert requested_effort({"reasoning": "low"}) is None          # not the documented shape
        assert requested_effort({}) is None

    def test_ollama_never_sees_the_effort_option(self):
        from orchelio_daemon.backend import OllamaBackend
        payload = OllamaBackend()._payload("qwen3:8b", MSGS, {"effort": "high", "num_ctx": 4096}, False)
        assert payload["options"] == {"num_ctx": 4096}
