"""Contract §3: the daemon's extensions to OpenAI Chat Completions.

Only the two extension fields and the model-alias grammar are typed here. The OpenAI request/response
bodies themselves are passed through as-is (the server validates them against the OpenAI schema).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from ..branding import RESERVED_MODEL_ID
from .common import Priority

# "<reserved>:q8c2s0" — all three letters required, any order not allowed (fixed q, c, s), digits 0..10
_ALIAS_RE = re.compile(rf"^{re.escape(RESERVED_MODEL_ID)}:q(\d{{1,2}})c(\d{{1,2}})s(\d{{1,2}})$")

# "<reserved>:<preset>" — named presets (contract §2)
PRESETS: dict[str, Priority] = {
    "quality": Priority(quality=10, cost=0, speed=0),
    "balanced": Priority(quality=4, cost=3, speed=3),
    "fast": Priority(quality=5, cost=0, speed=5),
    "frugal": Priority(quality=5, cost=5, speed=0),
}


class ChatExtensions(BaseModel):
    """Extra top-level fields accepted by POST /v1/chat/completions (contract §3)."""

    model_config = ConfigDict(extra="ignore")  # the rest of the body is OpenAI's, validated elsewhere

    priority: Priority | None = None
    tests: list[str] | None = Field(default=None, description="visible tests; enables code cascades")
    # restrict candidates to these model names for this request only
    target: Annotated[list[str], Field(min_length=1, max_length=10)] | None = None


@dataclass(frozen=True)
class ModelAlias:
    """Result of parsing the `model` field of a chat completion request."""

    routed: bool                 # True: route + execute; False: pass the named model through
    priority: Priority | None    # embedded priority when the alias carries one
    model: str | None            # the pass-through model name when routed is False


def parse_model_alias(model: str) -> ModelAlias:
    """Contract §3 `model` grammar.

    - "<reserved>"          → routed, no embedded priority
    - "<reserved>:q8c2s0"   → routed, priority(8, 2, 0)
    - "<reserved>:fast"     → routed, preset priority (PRESETS)
    - anything else         → pass-through to that model (existence is checked by the server)

    Raises ValueError for a malformed alias (e.g. "<reserved>:q8c3s0", "<reserved>:foo").
    """
    if model == RESERVED_MODEL_ID:
        return ModelAlias(routed=True, priority=None, model=None)
    if model.startswith(RESERVED_MODEL_ID + ":"):
        preset = PRESETS.get(model[len(RESERVED_MODEL_ID) + 1 :])
        if preset is not None:
            return ModelAlias(routed=True, priority=preset, model=None)
        m = _ALIAS_RE.match(model)
        if not m:
            raise ValueError(
                f"malformed model alias {model!r}: "
                f"expected {RESERVED_MODEL_ID}:q<0-10>c<0-10>s<0-10> summing to 10, "
                f"or one of {', '.join(PRESETS)}"
            )
        q, c, s = (int(g) for g in m.groups())
        return ModelAlias(routed=True, priority=Priority(quality=q, cost=c, speed=s), model=None)
    return ModelAlias(routed=False, priority=None, model=model)
