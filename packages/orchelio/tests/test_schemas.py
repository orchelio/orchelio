"""Contract v1 rules, pinned as tests (docs/contract_v1.md §2, §3, §5, §7)."""

import pytest
from pydantic import ValidationError

from orchelio.branding import RESERVED_MODEL_ID
from orchelio.schemas import (
    DEFAULT_PRIORITY,
    HTTP_STATUS,
    PRESETS,
    Category,
    ChatExtensions,
    Constraints,
    ErrorCode,
    Message,
    ModelList,
    ModelRef,
    OutputFormat,
    Priority,
    RouteCondition,
    RouteRequest,
    RouteResponse,
    RouteRule,
    RuleModel,
    Rules,
    parse_model_alias,
)

REF_8B = ModelRef(provider="ollama", model="qwen3:8b")
REF_4B = ModelRef(provider="ollama", model="qwen3:4b")
MSGS = [Message(role="user", content="hello")]
P820 = Priority(quality=8, cost=2, speed=0)


class TestPriority:
    def test_sum_ten_ok_and_weights(self):
        assert P820.weights() == (0.8, 0.2, 0.0)

    @pytest.mark.parametrize("q,c,s", [(8, 3, 0), (10, 10, 10), (0, 0, 0), (5, 5, 1)])
    def test_sum_not_ten_rejected(self, q, c, s):
        with pytest.raises(ValidationError, match="must sum to 10"):
            Priority(quality=q, cost=c, speed=s)

    def test_all_three_required_and_integers(self):
        with pytest.raises(ValidationError):
            Priority(quality=8, cost=2)  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            Priority(quality=8.5, cost=1.5, speed=0)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            Priority(quality=11, cost=-1, speed=0)


class TestModelRef:
    def test_model_kept_verbatim(self):
        r = ModelRef(provider="openai", model="GPT-5.5")
        assert r.model == "GPT-5.5" and r.key == "openai/GPT-5.5"

    def test_provider_lowercase_slug(self):
        with pytest.raises(ValidationError):
            ModelRef(provider="OpenAI", model="x")


class TestModelAlias:
    def test_reserved_id_routes_without_priority(self):
        a = parse_model_alias(RESERVED_MODEL_ID)
        assert a.routed and a.priority is None and a.model is None

    def test_alias_with_priority(self):
        a = parse_model_alias(f"{RESERVED_MODEL_ID}:q8c2s0")
        assert a.routed and a.priority == P820

    def test_alias_two_digit(self):
        alias = parse_model_alias(f"{RESERVED_MODEL_ID}:q10c0s0")
        assert alias.priority == Priority(quality=10, cost=0, speed=0)

    def test_presets(self):
        assert parse_model_alias(f"{RESERVED_MODEL_ID}:fast").priority == Priority(quality=5, cost=0, speed=5)
        assert parse_model_alias(f"{RESERVED_MODEL_ID}:balanced").priority == DEFAULT_PRIORITY
        assert set(PRESETS) == {"quality", "balanced", "fast", "frugal"}
        assert all(p.quality + p.cost + p.speed == 10 for p in PRESETS.values())

    @pytest.mark.parametrize("bad", ["q8c3s0", "q8c2", "foo", "Q8C2S0", "q8c2s0x", "Fast"])
    def test_malformed_alias_rejected(self, bad):
        with pytest.raises((ValueError, ValidationError)):
            parse_model_alias(f"{RESERVED_MODEL_ID}:{bad}")

    def test_other_names_pass_through(self):
        a = parse_model_alias("qwen3:8b")
        assert not a.routed and a.model == "qwen3:8b" and a.priority is None


class TestChatExtensions:
    def test_extensions_ignore_openai_fields(self):
        ext = ChatExtensions.model_validate(
            {"model": "x", "messages": [], "stream": True, "priority": {"quality": 5, "cost": 5, "speed": 0},
             "tests": ["assert f(1) == 2"]}
        )
        assert ext.priority == Priority(quality=5, cost=5, speed=0) and ext.tests == ["assert f(1) == 2"]

    def test_extensions_optional(self):
        assert ChatExtensions.model_validate({}).priority is None


class TestRouteRequestResponse:
    def test_minimal_request(self):
        req = RouteRequest(messages=MSGS, priority=P820)
        assert req.max_alternatives == 3 and req.rules is None and req.target is None

    def test_priority_optional_with_builtin_default(self):
        assert RouteRequest(messages=MSGS).priority is None
        assert DEFAULT_PRIORITY.weights() == (0.4, 0.3, 0.3)

    def test_target_bounds(self):
        assert RouteRequest(messages=MSGS, target=["qwen3:4b", "qwen3:8b"]).target == ["qwen3:4b", "qwen3:8b"]
        with pytest.raises(ValidationError):
            RouteRequest(messages=MSGS, target=[])
        with pytest.raises(ValidationError):
            RouteRequest(messages=MSGS, target=[f"m{i}" for i in range(11)])
        assert ChatExtensions.model_validate({"target": ["qwen3:4b"]}).target == ["qwen3:4b"]

    def test_messages_required_non_empty(self):
        with pytest.raises(ValidationError):
            RouteRequest(messages=[], priority=P820)

    def test_unknown_field_rejected(self):
        with pytest.raises(ValidationError):
            RouteRequest.model_validate(
                {"messages": [{"role": "user", "content": "x"}],
                 "priority": {"quality": 10, "cost": 0, "speed": 0}, "foo": 1}
            )

    def test_response_ignores_unknown_fields(self):
        resp = RouteResponse.model_validate(
            {"request_id": "req_1", "model": {"provider": "ollama", "model": "qwen3:4b"},
             "alternatives": [{"provider": "ollama", "model": "qwen3:8b"}], "plan": {"future": True}}
        )
        assert resp.model == REF_4B and resp.alternatives == [REF_8B]


class TestRules:
    def test_allow_deny_patterns(self):
        c = Constraints(allow=["ollama/qwen3:*", "openai/gpt-5*"], deny=["ollama/qwen3:4b"])
        assert c.permits(REF_8B)
        assert not c.permits(REF_4B)
        assert c.permits(ModelRef(provider="openai", model="gpt-5.5"))
        assert not c.permits(ModelRef(provider="anthropic", model="claude-opus-4-7"))

    def test_bad_pattern_rejected(self):
        with pytest.raises(ValidationError, match="invalid model pattern"):
            Constraints(deny=["*"])

    def test_user_model_requires_quality(self):
        with pytest.raises(ValidationError):
            RuleModel(ref=REF_8B)  # type: ignore[call-arg]

    def test_duplicate_models_rejected(self):
        with pytest.raises(ValidationError, match="duplicate"):
            Rules(models=[RuleModel(ref=REF_8B, quality=7), RuleModel(ref=REF_8B, quality=8)])


REF_CODER = ModelRef(provider="ollama", model="qwen2.5-coder:3b")
REF_GEMMA = ModelRef(provider="ollama", model="gemma3:4b")


def _match(cond: RouteCondition, **kw) -> bool:
    base = {"priority": P820, "input_tokens": 100, "last_user_text": "hello"}
    base.update(kw)
    return cond.matches(**base)


def _use(model: str) -> dict:
    return {"provider": "ollama", "model": model}


class TestRoutes:
    def test_yaml_shaped_rules_parse(self):
        rules = Rules.model_validate(
            {
                "routes": [
                    {"when": {"category": "CODE"}, "use": _use("qwen2.5-coder:3b")},
                    {"when": {"format": "mc"}, "use": _use("qwen3:4b")},
                    {"when": {"regex": "(?i)translate|翻訳"}, "use": _use("gemma3:4b")},
                    {"when": {"min_input_tokens": 4000}, "use": _use("qwen3:8b")},
                    {"when": {"priority": {"speed": {"min": 5}}}, "use": "dynamic"},
                ],
                "fallback": "dynamic",
            }
        )
        assert len(rules.routes) == 5 and rules.routes[4].use == "dynamic" and rules.needs_brain

    def test_condition_needs_at_least_one_field(self):
        with pytest.raises(ValidationError, match="at least one field"):
            RouteCondition()

    def test_regex_must_compile(self):
        with pytest.raises(ValidationError, match="invalid regex"):
            RouteCondition(regex="(unclosed")

    def test_and_semantics(self):
        cond = RouteCondition(category=Category.CODE, min_input_tokens=50)
        assert _match(cond, category=Category.CODE, input_tokens=60)
        assert not _match(cond, category=Category.CODE, input_tokens=10)
        assert not _match(cond, category=Category.MATH, input_tokens=60)
        assert not _match(cond, category=None, input_tokens=60)  # brain not consulted → no match

    def test_format_regex_tokens_priority(self):
        assert _match(RouteCondition(format=OutputFormat.MC), format=OutputFormat.MC)
        assert not _match(RouteCondition(format=OutputFormat.MC), format=OutputFormat.GEN)
        jp = RouteCondition(regex="(?i)translate|翻訳")
        assert _match(jp, last_user_text="これを翻訳して")
        assert not _match(RouteCondition(regex="(?i)translate"), last_user_text="summarize")
        assert _match(RouteCondition(min_input_tokens=100, max_input_tokens=200), input_tokens=200)
        assert not _match(RouteCondition(min_input_tokens=100, max_input_tokens=200), input_tokens=201)
        fast = RouteCondition(priority={"speed": {"min": 5}})
        assert _match(fast, priority=Priority(quality=5, cost=0, speed=5))
        assert not _match(fast, priority=P820)

    def test_range_validation(self):
        with pytest.raises(ValidationError, match="min or max"):
            RouteCondition(priority={"speed": {}})
        with pytest.raises(ValidationError, match="min 7 > max 3"):
            RouteCondition(priority={"speed": {"min": 7, "max": 3}})
        with pytest.raises(ValidationError, match="min_input_tokens > max_input_tokens"):
            RouteCondition(min_input_tokens=10, max_input_tokens=5)

    def test_needs_brain(self):
        by_format = RouteRule(when=RouteCondition(format=OutputFormat.CODE), use=REF_CODER)
        by_category = RouteRule(when=RouteCondition(category=Category.CODE), use=REF_CODER)
        assert not Rules(routes=[by_format], fallback=REF_GEMMA).needs_brain
        assert Rules(routes=[by_format]).needs_brain               # fallback dynamic → brain
        assert Rules(routes=[by_category], fallback=REF_GEMMA).needs_brain
        use_dynamic = RouteRule(when=RouteCondition(format=OutputFormat.GEN), use="dynamic")
        assert Rules(routes=[use_dynamic], fallback=REF_GEMMA).needs_brain   # a rule can reach dynamic

    def test_default_fallback_is_dynamic_and_no_overrides_field(self):
        assert Rules().fallback == "dynamic"
        with pytest.raises(ValidationError):
            Constraints.model_validate({"overrides": {"CODE": {"provider": "ollama", "model": "x"}}})


class TestMisc:
    def test_model_list_shape(self):
        ml = ModelList.model_validate(
            {
                "object": "list",
                "data": [
                    {"id": RESERVED_MODEL_ID, "object": "model", "owned_by": RESERVED_MODEL_ID},
                    {"id": "qwen3:8b", "object": "model", "owned_by": "ollama"},
                ],
            }
        )
        assert [m.id for m in ml.data][1] == "qwen3:8b"

    def test_every_error_code_has_http_status(self):
        assert set(HTTP_STATUS) == set(ErrorCode)
