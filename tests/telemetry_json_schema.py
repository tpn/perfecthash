# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Check create results with the schema keywords used by our native CLI tests.

CTest runs with a standalone Python interpreter without third-party packages.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

_SCHEMA_PATH = (
    Path(__file__).resolve().parents[1] / "schemas" / "table-create-result.schema.json"
)
SCHEMA = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
_TYPES = {
    "integer": (int,),
    "number": (int, float),
    "string": (str,),
    "boolean": (bool,),
    "array": (list,),
}


def _validate_field(name: str, value: Any, rule: dict[str, Any]) -> None:
    # JSON booleans and numbers are distinct even though bool subclasses int.
    if type(value) not in _TYPES[rule["type"]]:
        raise ValueError(f"{name}: expected {rule['type']}, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name}: non-finite number")
    if (
        ("const" in rule and value != rule["const"])
        or ("enum" in rule and value not in rule["enum"])
        or ("minimum" in rule and value < rule["minimum"])
        or ("maximum" in rule and value > rule["maximum"])
        or ("minLength" in rule and len(value) < rule["minLength"])
        or ("pattern" in rule and not re.search(rule["pattern"], value))
        or ("maxItems" in rule and len(value) > rule["maxItems"])
    ):
        raise ValueError(f"{name}: {value!r} violates {rule}")
    if "items" in rule:
        for index, item in enumerate(value):
            _validate_field(f"{name}[{index}]", item, rule["items"])


def validate_result(row: dict[str, Any]) -> None:
    if not isinstance(row, dict):
        raise ValueError("Expected a table result object")
    properties = SCHEMA["properties"]
    missing = set(SCHEMA["required"]) - row.keys()
    if missing:
        raise ValueError(f"Missing fields: {sorted(missing)}")
    extra = row.keys() - properties.keys()
    if extra and not SCHEMA["additionalProperties"]:
        raise ValueError(f"Unexpected fields: {sorted(extra)}")
    for name in row.keys() & properties.keys():
        _validate_field(name, row[name], properties[name])


def read_results(output: Path) -> list[dict[str, Any]]:
    """Validate every UTF-8 JSONL record, including informational outcomes."""
    rows = []
    with (output / "results.jsonl").open(encoding="utf-8", newline="") as stream:
        for line in stream:
            if not line.endswith("\n"):
                raise ValueError("Unterminated table result")
            row = json.loads(line)
            validate_result(row)
            solved = row["table_create_result"] == "S_OK"
            if row["solution_found"] != solved:
                raise ValueError("solution_found disagrees with table_create_result")
            if len(row["seeds"]) != (row["number_of_seeds"] if solved else 0):
                raise ValueError("Invalid winning seed count")
            if len(row["user_seeds"]) != row["number_of_user_seeds"]:
                raise ValueError("Invalid user seed count")
            rows.append(row)
    return rows


def read_single_result(output: Path) -> dict[str, Any]:
    (row,) = read_results(output)
    return row
