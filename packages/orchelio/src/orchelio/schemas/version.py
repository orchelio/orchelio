"""Contract §9: GET /version and GET /healthz.

Operator endpoints: they sit at the root, not under /v1. The /v1 prefix is the OpenAI-compatible
namespace that tools append to their base URL; it is not the product version.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class VersionResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    version: str            # the product (= package) version, e.g. "1.0.0"
    contract_version: str  # the API contract, moves only when the contract changes
    product: str
    pool_version: str


class BackendStatus(BaseModel):
    model_config = ConfigDict(extra="ignore")

    url: str
    reachable: bool
    models: int


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: str
    backend: BackendStatus
