"""Shared helpers for the consumer-driven contract (contracts/frontend-api.json)."""
import json
from pathlib import Path

import pytest

CONTRACT_PATH = Path(__file__).resolve().parents[2] / "contracts" / "frontend-api.json"
CONTRACT = json.loads(CONTRACT_PATH.read_text())
INTERACTIONS = {i["id"]: i for i in CONTRACT["interactions"]}


def json_type(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return {str: "string", list: "array", dict: "object"}[type(value)]


def mismatches(example, actual, nullable=(), values=None, path="") -> list:
    """Where `actual` breaks the type contract given by `example` (empty = ok)."""
    values = values or {}
    if actual is None and path in nullable:
        return []
    if json_type(example) != json_type(actual):
        return [f"{path or '<body>'}: expected {json_type(example)}, got {json_type(actual)!s} ({actual!r:.60})"]
    if path in values and actual not in values[path]:
        return [f"{path}: {actual!r} is not one of {values[path]}"]
    problems = []
    if isinstance(example, dict):
        for key, sub in example.items():
            child = f"{path}.{key}" if path else key
            if key not in actual:
                problems.append(f"{child}: missing")
            else:
                problems += mismatches(sub, actual[key], nullable, values, child)
    elif isinstance(example, list) and example:
        for item in actual:
            problems += mismatches(example[0], item, nullable, values, f"{path}[]")
    return problems


def with_nulls(body: dict, nullable) -> dict:
    """The example body with every nullable field set to null."""
    body = json.loads(json.dumps(body))
    for path in nullable:
        head, field = path.split("[].")
        for row in body[head]:
            row[field] = None
    return body


@pytest.fixture
def contract():
    return CONTRACT
