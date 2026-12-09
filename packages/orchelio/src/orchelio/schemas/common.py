"""Contract §2: shared types."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ._compat import StrEnum

CONTRACT_VERSION = "1.0"


class Provider(StrEnum):
    """Known providers."""

    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    XAI = "xai"
    DEEPSEEK = "deepseek"


class ModelRef(BaseModel):
    """(provider, model) — `model` is the provider's own spelling, never rewritten."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_-]*$")
    model: str = Field(min_length=1, max_length=200)

    @property
    def key(self) -> str:
        """Canonical `provider/model` string used by allow/deny patterns (contract §7)."""
        return f"{self.provider}/{self.model}"


class Priority(BaseModel):
    """Contract §2: three required integers in 0..10 summing to exactly 10."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    quality: int = Field(ge=0, le=10)
    cost: int = Field(ge=0, le=10)
    speed: int = Field(ge=0, le=10)

    @model_validator(mode="after")
    def _sum_is_ten(self) -> Priority:
        total = self.quality + self.cost + self.speed
        if total != 10:
            raise ValueError(
                "priority must sum to 10 "
                f"(got quality={self.quality}, cost={self.cost}, speed={self.speed} -> {total})"
            )
        return self

    def weights(self) -> tuple[float, float, float]:
        """Normalized (w_quality, w_cost, w_speed) as used by the router core."""
        return self.quality / 10, self.cost / 10, self.speed / 10


# Built-in default when neither the request nor the rules file gives a priority (contract §3).
DEFAULT_PRIORITY = Priority(quality=4, cost=3, speed=3)


Role = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Role
    content: str


class Category(StrEnum):
    """Dispatcher categories; used in rules.routes[].when.category (contract §7)."""

    MATH = "MATH"
    CODE = "CODE"
    SCIENCE = "SCIENCE"
    NLP = "NLP"
    GENERAL = "GENERAL"


class OutputFormat(StrEnum):
    """Output format inferred from the final prompt by regex; used in routes[].when.format (contract §7)."""

    MC = "mc"      # multiple choice
    CLS = "cls"    # classification (Yes/No, labels)
    GEN = "gen"    # free-form generation
    CODE = "code"  # code generation
