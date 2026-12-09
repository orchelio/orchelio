"""Contract §8: error envelope (also used by the OpenAI-compatible endpoint)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ._compat import StrEnum


class ErrorCode(StrEnum):
    INVALID_REQUEST = "invalid_request"
    INVALID_PRIORITY = "invalid_priority"
    UNAUTHORIZED = "unauthorized"
    PAYMENT_REQUIRED = "payment_required"
    MODEL_NOT_FOUND = "model_not_found"
    REQUEST_NOT_FOUND = "request_not_found"
    NO_CANDIDATES = "no_candidates"
    BACKEND_UNAVAILABLE = "backend_unavailable"
    INTERNAL = "internal"


HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.INVALID_REQUEST: 400,
    ErrorCode.INVALID_PRIORITY: 400,
    ErrorCode.UNAUTHORIZED: 401,
    ErrorCode.PAYMENT_REQUIRED: 402,
    ErrorCode.MODEL_NOT_FOUND: 404,
    ErrorCode.REQUEST_NOT_FOUND: 404,
    ErrorCode.NO_CANDIDATES: 422,
    ErrorCode.BACKEND_UNAVAILABLE: 502,
    ErrorCode.INTERNAL: 500,
}


class ErrorBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    code: ErrorCode
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    error: ErrorBody
