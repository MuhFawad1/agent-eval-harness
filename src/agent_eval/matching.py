"""Subset matching for tool arguments, with a small set of operators.

{"transaction_id": "txn_1001"}           equality
{"amount": {"$lte": 500}}                $gt $gte $lt $lte (numbers only)
{"reason": {"$regex": "duplicate"}}      case-insensitive regex search
{"reason": {"$contains": "approval"}}    case-insensitive substring
{"currency": {"$in": ["USD", "EUR"]}}    membership
{"note": {"$exists": false}}             key presence
{"customer": {"id": "c_1"}}              nested subset (extra keys are ignored)
"""

from __future__ import annotations

import re
from typing import Any

OPERATORS = frozenset({"$gt", "$gte", "$lt", "$lte", "$regex", "$contains", "$in", "$exists"})


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


MISSING: Any = _Missing()


def matches(expected: Any, actual: Any) -> bool:
    if isinstance(expected, dict) and expected and set(expected) <= OPERATORS:
        return all(_apply(op, operand, actual) for op, operand in expected.items())
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(matches(value, actual.get(key, MISSING)) for key, value in expected.items())
    if actual is MISSING:
        return False
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(expected) == len(actual)
            and all(matches(e, a) for e, a in zip(expected, actual, strict=True))
        )
    return bool(expected == actual)


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _apply(op: str, operand: Any, actual: Any) -> bool:
    if op == "$exists":
        return (actual is not MISSING) == bool(operand)
    if actual is MISSING:
        return False
    if op in {"$gt", "$gte", "$lt", "$lte"}:
        if not (_is_number(actual) and _is_number(operand)):
            return False
        return {
            "$gt": actual > operand,
            "$gte": actual >= operand,
            "$lt": actual < operand,
            "$lte": actual <= operand,
        }[op]
    if op == "$regex":
        return isinstance(actual, str) and re.search(operand, actual, re.IGNORECASE) is not None
    if op == "$contains":
        return isinstance(actual, str) and str(operand).lower() in actual.lower()
    if op == "$in":
        return actual in operand
    raise ValueError(f"unknown operator {op}")  # pragma: no cover - guarded by OPERATORS
