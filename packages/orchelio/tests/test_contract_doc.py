"""The contract document and the types must agree: every JSON / YAML example in
docs/contract_v1.md validates against a contract type, the error table matches ErrorCode / HTTP_STATUS,
and the preset table matches PRESETS."""

import json
import re
from pathlib import Path

import pytest
import yaml

from orchelio.branding import RESERVED_MODEL_ID
from orchelio.schemas import (
    HTTP_STATUS,
    PRESETS,
    ErrorCode,
    ErrorResponse,
    ExplainResponse,
    HealthResponse,
    ModelList,
    ModelRef,
    Priority,
    RouteResponse,
    Rules,
    VersionResponse,
)

DOC = Path(__file__).resolve().parents[3] / "docs" / "contract_v1.md"
FENCE = re.compile(r"```(json|yaml)\n(.*?)```", re.S)
CANDIDATES = [ErrorResponse, RouteResponse, ModelList, VersionResponse, HealthResponse, ExplainResponse,
              ModelRef, Priority]


def _blocks(lang: str) -> list[str]:
    text = DOC.read_text(encoding="utf-8")
    return [body for lg, body in FENCE.findall(text) if lg == lang]


@pytest.mark.skipif(not DOC.exists(), reason="contract document not checked out")
class TestContractDocument:
    def test_every_json_example_validates_against_a_contract_type(self):
        blocks = _blocks("json")
        assert len(blocks) >= 8
        for body in blocks:
            body = body.replace("{{PRODUCT_NAME}}", "X")
            data = json.loads(body)
            if isinstance(data, dict) and "object" in data and data["object"] == "chat.completion":
                continue    # OpenAI's own shape, not typed here
            matched = [m.__name__ for m in CANDIDATES if _validates(m, data)]
            assert matched, f"no contract type accepts this example:\n{body}"

    def test_yaml_rules_example_validates(self):
        blocks = _blocks("yaml")
        assert blocks, "the contract must contain the rules example"
        for body in blocks:
            rules = Rules.model_validate(yaml.safe_load(body))
            assert rules.routes and rules.fallback == "dynamic"
            assert any(r.use == "dynamic" for r in rules.routes)

    def test_error_table_matches_types(self):
        text = DOC.read_text(encoding="utf-8")
        rows = re.findall(r"^\| (\d{3}) \| `([a-z_]+)` \|", text, re.M)
        table = {code: int(status) for status, code in rows}
        assert table == {c.value: s for c, s in HTTP_STATUS.items()}
        assert set(table) == {c.value for c in ErrorCode}

    def test_preset_table_matches_presets(self):
        text = DOC.read_text(encoding="utf-8")
        rows = re.findall(rf"^\| `{RESERVED_MODEL_ID}:([a-z]+)` \| (\d+) / (\d+) / (\d+)[^|]*\|", text, re.M)
        table = {name: Priority(quality=int(q), cost=int(c), speed=int(s)) for name, q, c, s in rows}
        assert table == PRESETS


def _validates(model, data) -> bool:
    try:
        model.model_validate(data)
        return True
    except Exception:  # noqa: BLE001 - validation failure of any kind means "not this type"
        return False
