"""Contract §5: POST /v1/route (recommendation only, no execution)."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from .common import Message, ModelRef, Priority
from .rules import Rules


class RouteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[Message] = Field(min_length=1)
    priority: Priority | None = None  # None → rules.default_priority → DEFAULT_PRIORITY
    rules: Rules | None = None
    target: Annotated[list[str], Field(min_length=1, max_length=10)] | None = None
    max_alternatives: int = Field(default=3, ge=0, le=10)


class RouteResponse(BaseModel):
    """`model` = the one model to call if you call only one; `alternatives` = runners-up in utility order."""

    model_config = ConfigDict(extra="ignore")

    request_id: str
    model: ModelRef
    alternatives: list[ModelRef] = Field(default_factory=list)
