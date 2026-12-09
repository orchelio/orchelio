"""Contract v1 types (docs/contract_v1.md is the source of truth; keep this in sync).

Conventions
- Requests: `extra="forbid"` — unknown fields are rejected (contract §0).
- Responses: `extra="ignore"` — clients tolerate fields added later (contract §0).
- Only what the contract exposes lives here: model refs, priority, rules, route request/response,
  OpenAI-compatible model list, explain, version, errors. Router internals (plan kinds, expected
  values) are NOT part of the contract and do not appear in this package.
"""

from .chat import PRESETS, ChatExtensions, ModelAlias, parse_model_alias
from .common import (
    CONTRACT_VERSION,
    DEFAULT_PRIORITY,
    Category,
    Message,
    ModelRef,
    OutputFormat,
    Priority,
    Provider,
    Role,
)
from .errors import HTTP_STATUS, ErrorBody, ErrorCode, ErrorResponse
from .explain import ExplainResponse
from .models import ModelList, ModelObject
from .route import RouteRequest, RouteResponse
from .rules import (
    Constraints,
    PriorityCondition,
    Range,
    RouteCondition,
    RouteRule,
    RuleModel,
    Rules,
    pattern_matches,
)
from .version import HealthResponse, VersionResponse

__all__ = [
    "CONTRACT_VERSION",
    "DEFAULT_PRIORITY",
    "HTTP_STATUS",
    "PRESETS",
    "Category",
    "ChatExtensions",
    "Constraints",
    "ErrorBody",
    "ErrorCode",
    "ErrorResponse",
    "ExplainResponse",
    "HealthResponse",
    "Message",
    "ModelAlias",
    "ModelList",
    "ModelObject",
    "ModelRef",
    "OutputFormat",
    "Priority",
    "PriorityCondition",
    "Provider",
    "Range",
    "Role",
    "RouteCondition",
    "RouteRequest",
    "RouteResponse",
    "RouteRule",
    "RuleModel",
    "Rules",
    "VersionResponse",
    "parse_model_alias",
    "pattern_matches",
]
