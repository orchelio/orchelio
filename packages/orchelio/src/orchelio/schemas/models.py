"""Contract §4: GET /v1/models (OpenAI-compatible list)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class ModelObject(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    object: Literal["model"] = "model"
    owned_by: str


class ModelList(BaseModel):
    model_config = ConfigDict(extra="ignore")

    object: Literal["list"] = "list"
    data: list[ModelObject]
