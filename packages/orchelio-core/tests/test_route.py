"""route(): the text side — static rules, eligibility (installed / target / allow / deny), the Features
handed to the selector, and the plan shape. The selection itself is not in this package; here a stub
selector stands in for the cloud."""

import pytest

from orchelio_core.pool import Pool, model_meta_from_list
from orchelio_core.route import Features, NoCandidates, Plan, eligible_mids, route

MODEL_LIST = [
    {"name": "org/Big", "alias": "big", "reason_effort": "", "cost_input": 0.08, "cost_output": 0.40},
    {"name": "org/Mid", "alias": "mid", "reason_effort": "", "cost_input": 0.017, "cost_output": 0.085},
    {"name": "org/Tiny", "alias": "tiny", "reason_effort": "", "cost_input": 0.0027, "cost_output": 0.0135},
]
SPEED = {"org/Big": {"sec_per_in_token": 0.015, "sec_per_out_token": 0.177},
         "org/Mid": {"sec_per_in_token": 0.0035, "sec_per_out_token": 0.048},
         "org/Tiny": {"sec_per_in_token": 0.00086, "sec_per_out_token": 0.0117}}
OUT_TOK = {("org/Big", "mc"): 2, ("org/Mid", "mc"): 2, ("org/Tiny", "mc"): 3,
           ("org/Big", "gen"): 270, ("org/Mid", "gen"): 200, ("org/Tiny", "gen"): 260,
           ("org/Big", "code"): 40, ("org/Mid", "code"): 60, ("org/Tiny", "code"): 70}


def make_pool() -> Pool:
    return Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats={}, speed_by_name=SPEED,
                out_tok_by_task=OUT_TOK, version="t")


class FakeDispatcher:
    def __init__(self, category: str):
        self.category, self.calls, self.seen = category, 0, []

    def predict(self, texts):
        self.calls += 1
        self.seen.extend(texts)
        return [self.category] * len(texts)


class StubSelector:
    """Stands in for the cloud: records the Features it was given and answers with the first candidate."""

    def __init__(self):
        self.seen: list[tuple[Features, int]] = []

    def __call__(self, features: Features, pool: Pool, *, max_alternatives: int) -> Plan:
        self.seen.append((features, max_alternatives))
        if not features.candidates:
            raise NoCandidates("stub: nothing to choose from")
        first = features.candidates[0]
        return Plan(kind="single", steps=[first], single=first, category=features.category,
                    format=features.format, input_tokens=int(features.input_tokens),
                    alternatives=list(features.candidates[1:1 + max_alternatives]),
                    matched_rule=features.matched_rule,
                    rationale=("no classifier installed, assuming "
                               f"{features.category}; " if features.category_assumed else "") + "stub")


class FakeCond:
    """Duck-typed RouteCondition: matches when all given fields equal the request's."""

    def __init__(self, **fields):
        self.fields = fields
        self.category = fields.get("category")
        self.format = fields.get("format")          # describe_when reads the attribute names

    def matches(self, *, priority, input_tokens, last_user_text, format=None, category=None):
        got = {"category": category, "format": format, "speed_min": priority.speed}
        for k, v in self.fields.items():
            if k == "speed_min":
                if got["speed_min"] < v:
                    return False
            elif got.get(k) != v:
                return False
        return True


class FakeRule:
    def __init__(self, when, use):
        self.when, self.use = when, use


class FakeConstraints:
    def __init__(self, allow=None, deny=()):
        self.allow, self.deny = allow, set(deny)

    def permits(self, ref):
        if self.allow is not None and ref.key not in self.allow:
            return False
        return ref.key not in self.deny


class FakeRules:
    def __init__(self, routes=(), fallback="dynamic", constraints=None):
        self.routes, self.fallback = list(routes), fallback
        self.constraints = constraints or FakeConstraints()
        self.models = []


MSGS = [{"role": "user", "content": "What is the capital of France?"}]
Q10 = {"quality": 10, "cost": 0, "speed": 0}


class TestTextSide:
    """What route() computes before the selector sees anything."""

    def test_features_carry_the_text_free_view(self):
        sel = StubSelector()
        plan = route(MSGS, Q10, make_pool(), FakeDispatcher("GENERAL"), selector=sel)
        assert plan.kind == "single" and plan.single == "Big" and plan.alternatives == ["Mid", "Tiny"]
        (f, n), = sel.seen
        assert f.category == "GENERAL" and f.format == "gen" and f.input_tokens > 0 and n == 3
        assert f.candidates == ["Big", "Mid", "Tiny"] and f.priority == Q10
        assert f.tests_available is False and f.conf_scores is None and f.streaming is False
        assert "capital" not in repr(f)                       # never the text (contract §11.2)

    def test_tests_and_streaming_reach_the_selector(self):
        sel = StubSelector()
        route(MSGS, Q10, make_pool(), FakeDispatcher("CODE"), selector=sel, tests=["assert f(1) == 2"],
              streaming=True)
        (f, _), = sel.seen
        assert f.category == "CODE" and f.tests_available is True and f.streaming is True

    def test_precomputed_category_skips_dispatcher(self):
        d = FakeDispatcher("MATH")
        plan = route(MSGS, Q10, make_pool(), d, category="GENERAL", selector=StubSelector())
        assert plan.category == "GENERAL" and d.calls == 0

    def test_dispatcher_sees_user_turns_only(self):
        d = FakeDispatcher("MATH")
        msgs = [{"role": "system", "content": "Answer Yes or No."},
                {"role": "user", "content": "Is 7 prime?"}]
        plan = route(msgs, Q10, make_pool(), d, selector=StubSelector())
        assert d.seen == ["Is 7 prime?"] and plan.category == "MATH"

    def test_default_category_when_no_dispatcher(self):
        # base install (no classifier): the Features say the category was assumed, and from which default
        sel = StubSelector()
        plan = route(MSGS, Q10, make_pool(), None, default_category="GENERAL", selector=sel)
        assert plan.category == "GENERAL" and sel.seen[0][0].category_assumed is True
        assert plan.rationale.startswith("no classifier installed, assuming GENERAL; ")
        # a dispatcher still wins over the default
        plan2 = route(MSGS, Q10, make_pool(), FakeDispatcher("MATH"), default_category="GENERAL",
                      selector=sel)
        assert plan2.category == "MATH" and sel.seen[1][0].category_assumed is False

    def test_no_category_at_all_is_passed_on_as_none(self):
        sel = StubSelector()
        route(MSGS, Q10, make_pool(), None, selector=sel)
        assert sel.seen[0][0].category is None                # the selector decides what that means

    def test_dynamic_without_a_selector_raises(self):
        """The daemon has no selection of its own: a dynamic request with no cloud is the §11.6
        fallback's business, and route() says so instead of choosing."""
        with pytest.raises(NoCandidates, match="selector"):
            route(MSGS, Q10, make_pool(), FakeDispatcher("GENERAL"))


class TestEligibility:
    def test_installed_target_allow_deny(self):
        pool = make_pool()
        assert eligible_mids(pool, None, None, None) == ["Big", "Mid", "Tiny"]
        assert eligible_mids(pool, None, ["Mid", "Tiny", "Ghost"], None) == ["Mid", "Tiny"]
        assert eligible_mids(pool, None, None, ["tiny", "big", "nope"]) == ["Big", "Tiny"]
        cons = FakeConstraints(allow={"ollama/big", "ollama/mid"}, deny={"ollama/mid"})
        assert eligible_mids(pool, FakeRules(constraints=cons), None, None) == ["Big"]

    def test_route_respects_target(self):
        sel = StubSelector()
        plan = route(MSGS, Q10, make_pool(), FakeDispatcher("GENERAL"), target=["mid", "tiny"], selector=sel)
        assert sel.seen[0][0].candidates == ["Mid", "Tiny"]
        assert plan.single == "Mid" and plan.alternatives == ["Tiny"]

    def test_nothing_eligible_raises(self):
        with pytest.raises(NoCandidates):
            route(MSGS, Q10, make_pool(), FakeDispatcher("GENERAL"), installed=[], selector=StubSelector())


class TestStaticRules:
    def test_first_matching_rule_wins_and_dispatcher_only_if_needed(self):
        d = FakeDispatcher("GENERAL")
        rules = FakeRules(routes=[FakeRule(FakeCond(format="gen"), {"model": "tiny"}),
                                  FakeRule(FakeCond(format="gen"), {"model": "big"})],
                          fallback={"model": "mid"})
        plan = route(MSGS, Q10, make_pool(), d, rules=rules)
        assert plan.kind == "single" and plan.single == "Tiny" and plan.matched_rule == 0
        assert d.calls == 0                        # no category condition, fixed fallback → no dispatcher

    def test_rule_decided_plan_carries_runners_up(self):
        """A rule-decided plan lists the other eligible models, biggest first, so the executor can
        fail over when the fixed model fails (without them one failure would be an error)."""
        rules = FakeRules(routes=[FakeRule(FakeCond(format="gen"), {"model": "tiny"})],
                          fallback={"model": "mid"})
        plan = route(MSGS, Q10, make_pool(), FakeDispatcher("GENERAL"), rules=rules)
        assert plan.single == "Tiny" and plan.alternatives == ["Big", "Mid"]
        fb = route(MSGS, Q10, make_pool(), FakeDispatcher("GENERAL"),
                   rules=FakeRules(routes=[], fallback={"model": "mid"}))
        assert fb.single == "Mid" and fb.alternatives == ["Big", "Tiny"]
        only = route(MSGS, Q10, make_pool(), FakeDispatcher("GENERAL"), rules=rules, installed=["Tiny"])
        assert only.single == "Tiny" and only.alternatives == []

    def test_category_rule_consults_dispatcher(self):
        d = FakeDispatcher("CODE")
        rules = FakeRules(routes=[FakeRule(FakeCond(category="CODE"), {"model": "mid"})])
        plan = route(MSGS, Q10, make_pool(), d, rules=rules, selector=StubSelector())
        assert plan.single == "Mid" and d.calls == 1

    def test_use_dynamic_and_fixed_fallback(self):
        rules = FakeRules(routes=[FakeRule(FakeCond(speed_min=5), "dynamic")], fallback={"model": "tiny"})
        q5s5 = {"quality": 5, "cost": 0, "speed": 5}
        d_fast, d_slow = FakeDispatcher("GENERAL"), FakeDispatcher("GENERAL")
        sel = StubSelector()
        fast = route(MSGS, q5s5, make_pool(), d_fast, rules=rules, selector=sel)
        slow = route(MSGS, Q10, make_pool(), d_slow, rules=rules, selector=sel)
        assert fast.matched_rule == 0 and fast.category == "GENERAL" and d_fast.calls == 1
        assert sel.seen[0][0].matched_rule == 0               # the selector is told which rule sent it
        assert slow.matched_rule is None and slow.single == "Tiny"    # fallback fixed
        assert d_slow.calls == 1   # a `use: dynamic` rule exists, so the category was computed up front
        assert len(sel.seen) == 1                             # the fixed fallback never asks the selector

    def test_static_rationale_names_the_condition(self):
        from orchelio_core.route import describe_when
        rules = FakeRules(routes=[FakeRule(FakeCond(format="gen"), {"model": "tiny"})],
                          fallback={"model": "mid"})
        hit = route(MSGS, Q10, make_pool(), FakeDispatcher("GENERAL"), rules=rules)
        assert hit.rationale == "static rule #1 matched (format=gen) → tiny"
        miss = route(MSGS, Q10, make_pool(), FakeDispatcher("GENERAL"), rules=rules, fmt="code")
        assert miss.rationale == "no static rule matched (1 checked); rules.fallback → mid"

        class Rng:
            def __init__(self, mn=None, mx=None):
                self.min, self.max = mn, mx

        class Pri:
            speed, quality, cost = Rng(5), Rng(None, 8), None

        class When:
            category, format, regex = "MATH", None, r"(?i)translate"
            min_input_tokens, max_input_tokens, priority = 300, None, Pri()

        assert describe_when(When()) == ("category=MATH, regex=(?i)translate, input_tokens>=300, "
                                         "priority.quality<=8, priority.speed>=5")
        assert describe_when({}) == "no conditions"

    def test_rule_pointing_at_denied_model_is_skipped(self):
        rules = FakeRules(routes=[FakeRule(FakeCond(format="gen"), {"model": "tiny"})],
                          constraints=FakeConstraints(deny={"ollama/tiny"}))
        sel = StubSelector()
        plan = route(MSGS, Q10, make_pool(), FakeDispatcher("GENERAL"), rules=rules, selector=sel)
        assert plan.single == "Big" and plan.matched_rule is None    # fell through to dynamic
        assert sel.seen[0][0].candidates == ["Big", "Mid"]           # the denied model never reaches it

    def test_fixed_fallback_not_installed_raises(self):
        rules = FakeRules(fallback={"model": "tiny"})
        with pytest.raises(NoCandidates, match="fallback"):
            route(MSGS, Q10, make_pool(), None, rules=rules, installed=["Big"])

    def test_selector_hook_receives_features_only_for_dynamic(self):
        seen = []

        def selector(features, pool, *, max_alternatives):
            seen.append((features, max_alternatives))
            return Plan(kind="single", steps=["Mid"], single="Mid", category=features.category)

        plan = route(MSGS, Q10, make_pool(), FakeDispatcher("GENERAL"), selector=selector,
                     max_alternatives=2, tests=["assert 1"], installed=["Big", "Mid"])
        assert plan.single == "Mid" and len(seen) == 1
        f, n = seen[0]
        assert n == 2 and f.category == "GENERAL" and f.format == "gen" and f.candidates == ["Big", "Mid"]
        assert f.tests_available is True and f.priority == Q10 and f.matched_rule is None
        # a static rule decides before the selector is consulted
        rules = FakeRules(routes=[FakeRule(FakeCond(format="gen"), {"model": "tiny"})])
        fixed = route(MSGS, Q10, make_pool(), FakeDispatcher("GENERAL"), rules=rules, selector=selector)
        assert fixed.single == "Tiny" and len(seen) == 1


class TestUsableByNameOnly:
    """A row with `"routing": false` is listed and reachable, but nothing chooses it on its own."""

    @staticmethod
    def pool() -> Pool:
        rows = [dict(MODEL_LIST[0], routing=False), *MODEL_LIST[1:]]      # Big: by name only
        return Pool(meta_by_mid=model_meta_from_list(rows), stats={}, speed_by_name=SPEED,
                    out_tok_by_task=OUT_TOK, version="t")

    def test_the_mark_is_read_and_absent_means_routable(self):
        from orchelio_core.pool import routable, routable_mids
        pool = self.pool()
        assert [routable(pool.meta_by_mid[m]) for m in ("Big", "Mid", "Tiny")] == [False, True, True]
        assert routable_mids(pool, ["Big", "Mid", "Tiny", "not-in-the-pool"]) == ["Mid", "Tiny",
                                                                                  "not-in-the-pool"]
        assert routable(None) and routable({})
        assert all(m["routing"] for m in make_pool().meta_by_mid.values())

    def test_it_is_not_a_candidate_of_the_dynamic_selection(self):
        sel = StubSelector()
        plan = route(MSGS, Q10, self.pool(), FakeDispatcher("GENERAL"), selector=sel)
        assert sel.seen[0][0].candidates == ["Mid", "Tiny"]
        assert "Big" not in [plan.single, *plan.alternatives]

    def test_a_rule_that_names_it_is_obeyed(self):
        rules = FakeRules(routes=[FakeRule(FakeCond(format="gen"), {"model": "big"})])
        plan = route(MSGS, Q10, self.pool(), FakeDispatcher("GENERAL"), rules=rules)
        assert plan.single == "Big" and plan.alternatives == ["Mid", "Tiny"]
        fb = route(MSGS, Q10, self.pool(), None, rules=FakeRules(routes=[], fallback={"model": "big"}))
        assert fb.single == "Big"

    def test_it_is_not_a_runner_up_of_another_rule(self):
        rules = FakeRules(routes=[FakeRule(FakeCond(format="gen"), {"model": "tiny"})])
        plan = route(MSGS, Q10, self.pool(), FakeDispatcher("GENERAL"), rules=rules)
        assert plan.single == "Tiny" and plan.alternatives == ["Mid"]

    def test_only_it_installed_leaves_nothing_to_choose(self):
        with pytest.raises(NoCandidates):
            route(MSGS, Q10, self.pool(), FakeDispatcher("GENERAL"), selector=StubSelector(),
                  installed=["Big"])
