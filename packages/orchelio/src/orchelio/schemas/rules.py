"""Contract §7: rules (same structure as routing_rules.yaml; JSON in requests).

`routes` are static rules evaluated top-down before dynamic routing; `fallback` says what happens when
none matches. `RouteCondition.matches()` is the pure matching function the server uses (kept here so
the contract's semantics are testable without the server).
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .common import Category, ModelRef, OutputFormat, Priority

_PATTERN_RE = re.compile(r"^[a-z][a-z0-9_-]*/(\*|[^/*\s]+\*?)$")


def _check_patterns(patterns: list[str]) -> list[str]:
    for p in patterns:
        if not _PATTERN_RE.match(p):
            raise ValueError(
                f"invalid model pattern {p!r}: use 'provider/model' or 'provider/*' or 'provider/prefix*'"
            )
    return patterns


def pattern_matches(pattern: str, key: str) -> bool:
    """`provider/model` key vs pattern with optional trailing '*' (prefix match)."""
    if pattern.endswith("*"):
        return key.startswith(pattern[:-1])
    return key == pattern


class DeclaredPrice(BaseModel):
    """What a declared commercial model costs, in dollars per million tokens (contract §7).

    Required for a model that is not local: a local model's `cost_*` is a compute proxy the router
    scales, while a commercial model's is real money. Without the real figures the `cost` axis of
    User Priority would be meaningless for that model (it would inherit the pool's median).
    """

    model_config = ConfigDict(extra="forbid")

    input: float = Field(ge=0, description="USD per 1M input tokens")
    output: float = Field(ge=0, description="USD per 1M output tokens")


# Request shapes the daemon can speak to a vendor (orchelio_daemon.commercial.BACKENDS).
BackendKind = Literal["responses", "openai_compat", "messages"]


class RuleModel(BaseModel):
    """One row of `rules.models`: a model that is NOT in the measured DB, with the user's own quality.

    Local (`provider: ollama`) needs only `quality`. A commercial model also needs `price`, and — when
    its vendor is not already in the measured table — `backend` and `base_url`, which is how the daemon
    knows what request shape to send and where (the key comes from `providers set <vendor>`).
    """

    model_config = ConfigDict(extra="forbid")

    ref: ModelRef
    quality: int = Field(ge=1, le=10, description="user-supplied estimate used instead of measured accuracy")
    context_window: int | None = Field(default=None, ge=1)
    price: DeclaredPrice | None = Field(default=None, description="required when provider is not ollama")
    backend: BackendKind | None = Field(default=None, description="request shape for a new vendor")
    base_url: str | None = Field(default=None, description="API base URL for backend=openai_compat")

    @model_validator(mode="after")
    def _commercial_needs_price(self) -> RuleModel:
        local = self.ref.provider == "ollama"
        if not local and self.price is None:
            raise ValueError(f"rules.models: {self.ref.key} is not local, so it needs `price` "
                             "{input: <USD per 1M>, output: <USD per 1M>} — a commercial model's cost is "
                             "real money, not the compute proxy a local model uses")
        if local and self.price is not None:
            raise ValueError(f"rules.models: {self.ref.key} is local, so it must not carry `price` "
                             "(a local model's cost is compute, which the router scales itself)")
        if local and (self.backend or self.base_url):
            raise ValueError(f"rules.models: {self.ref.key} is local, so `backend` / `base_url` do not apply")
        if self.backend == "openai_compat" and not self.base_url:
            raise ValueError(f"rules.models: {self.ref.key} has backend=openai_compat, which needs "
                             "`base_url`")
        if self.base_url and self.backend != "openai_compat":
            raise ValueError(f"rules.models: {self.ref.key} has `base_url`, which only applies to "
                             "backend=openai_compat")
        return self


class Range(BaseModel):
    """Inclusive [min, max] on a 0..10 priority component; either bound may be omitted."""

    model_config = ConfigDict(extra="forbid")

    min: int | None = Field(default=None, ge=0, le=10)
    max: int | None = Field(default=None, ge=0, le=10)

    @model_validator(mode="after")
    def _ordered(self) -> Range:
        if self.min is None and self.max is None:
            raise ValueError("range needs min or max")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"range min {self.min} > max {self.max}")
        return self

    def contains(self, v: int) -> bool:
        return (self.min is None or v >= self.min) and (self.max is None or v <= self.max)


class PriorityCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quality: Range | None = None
    cost: Range | None = None
    speed: Range | None = None

    @model_validator(mode="after")
    def _non_empty(self) -> PriorityCondition:
        if self.quality is None and self.cost is None and self.speed is None:
            raise ValueError("priority condition needs at least one of quality / cost / speed")
        return self

    def matches(self, p: Priority) -> bool:
        return (
            (self.quality is None or self.quality.contains(p.quality))
            and (self.cost is None or self.cost.contains(p.cost))
            and (self.speed is None or self.speed.contains(p.speed))
        )


class RouteCondition(BaseModel):
    """`when` of a route: every present field must hold (AND). At least one field is required."""

    model_config = ConfigDict(extra="forbid")

    category: Category | None = None
    format: OutputFormat | None = None
    regex: str | None = None
    min_input_tokens: int | None = Field(default=None, ge=0)
    max_input_tokens: int | None = Field(default=None, ge=0)
    priority: PriorityCondition | None = None

    @field_validator("regex")
    @classmethod
    def _compiles(cls, v: str | None) -> str | None:
        if v is not None:
            try:
                re.compile(v)
            except re.error as e:
                raise ValueError(f"invalid regex {v!r}: {e}") from e
        return v

    @model_validator(mode="after")
    def _non_empty_and_ordered(self) -> RouteCondition:
        if all(
            getattr(self, f) is None
            for f in ("category", "format", "regex", "min_input_tokens", "max_input_tokens", "priority")
        ):
            raise ValueError("route condition needs at least one field")
        if (
            self.min_input_tokens is not None
            and self.max_input_tokens is not None
            and self.min_input_tokens > self.max_input_tokens
        ):
            raise ValueError("min_input_tokens > max_input_tokens")
        return self

    @property
    def needs_brain(self) -> bool:
        """True when evaluating this condition requires the Dispatcher (category)."""
        return self.category is not None

    def matches(
        self,
        *,
        priority: Priority,
        input_tokens: int,
        last_user_text: str,
        format: OutputFormat | None = None,
        category: Category | None = None,
    ) -> bool:
        """Pure evaluation. `category` may be None when the brain was not consulted;
        a condition that needs it then does not match."""
        if self.category is not None and self.category != category:
            return False
        if self.format is not None and self.format != format:
            return False
        if self.regex is not None and re.search(self.regex, last_user_text) is None:
            return False
        if self.min_input_tokens is not None and input_tokens < self.min_input_tokens:
            return False
        if self.max_input_tokens is not None and input_tokens > self.max_input_tokens:
            return False
        return self.priority is None or self.priority.matches(priority)


Dynamic = Literal["dynamic"]


class RouteRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    when: RouteCondition
    use: ModelRef | Dynamic


class Constraints(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allow: list[str] | None = Field(default=None, description="None = allow all")
    deny: list[str] = Field(default_factory=list)

    @field_validator("allow", "deny")
    @classmethod
    def _valid_patterns(cls, v: list[str] | None) -> list[str] | None:
        return None if v is None else _check_patterns(v)

    def permits(self, ref: ModelRef) -> bool:
        """allow → deny order (contract §7)."""
        key = ref.key
        if self.allow is not None and not any(pattern_matches(p, key) for p in self.allow):
            return False
        return not any(pattern_matches(p, key) for p in self.deny)


class Rules(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[RuleModel] = Field(default_factory=list)
    routes: list[RouteRule] = Field(default_factory=list)
    fallback: ModelRef | Dynamic = "dynamic"
    constraints: Constraints = Field(default_factory=Constraints)
    default_priority: Priority | None = None

    @field_validator("models")
    @classmethod
    def _unique_refs(cls, v: list[RuleModel]) -> list[RuleModel]:
        seen: set[str] = set()
        for m in v:
            if m.ref.key in seen:
                raise ValueError(f"duplicate model in rules.models: {m.ref.key}")
            seen.add(m.ref.key)
        return v

    @property
    def needs_brain(self) -> bool:
        """False when the rules run without the Dispatcher: no `category` condition, no `use: dynamic`
        rule, and a fixed fallback (anything that can reach dynamic routing needs the category)."""
        if self.fallback == "dynamic":
            return True
        return any(r.when.needs_brain or r.use == "dynamic" for r in self.routes)
