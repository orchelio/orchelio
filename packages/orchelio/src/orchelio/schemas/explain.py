"""Contract §6: GET /v1/explain/{request_id}."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ExplainResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    request_id: str
    summary: str = Field(description="human-readable account of what the router did")
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="debugging data; NOT covered by the compatibility promise (shape may change per version)",
    )
