# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Exercise the native JSONL contract with and without an installed CLI."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import pytest

from perfecthash.c_cli import _create_binary_names, run_create_command
from perfecthash.discovery import installed_binary_dirs
from perfecthash.models import CreateRequest

ROOT = Path(__file__).resolve().parents[2]
_HELPER_PATH = ROOT / "tests/telemetry_json_schema.py"
_SCHEMA_PATH = ROOT / "schemas/table-create-result.schema.json"
if not (_HELPER_PATH.is_file() and _SCHEMA_PATH.is_file()):
    pytest.skip("requires full repository checkout", allow_module_level=True)

# Share the dependency-free schema checks used by the standalone CTest scripts.
_checks = runpy.run_path(str(_HELPER_PATH))
SCHEMA = _checks["SCHEMA"]
validate_result = _checks["validate_result"]


@pytest.fixture
def result() -> dict[str, Any]:
    defaults = {"boolean": False, "integer": 0, "number": 0.0, "string": ""}
    row = {
        name: defaults[rule["type"]]
        for name, rule in SCHEMA["properties"].items()
        if rule["type"] != "array"
    }
    row.update(
        schema_version=1,
        type="table_result",
        command="table_create",
        keys_name="Example",
        keys_full_path="/keys/Example.keys",
        table_create_result="S_OK",
        table_create_hresult="0x00000000",
        solution_found=True,
        algorithm="Chm01",
        hash_function="MultiplyShiftR",
        mask_function="And",
        maximum_concurrency=1,
        key_size_in_bytes=4,
        original_key_size_in_bytes=4,
        number_of_keys=4,
        number_of_edges=8,
        number_of_vertices=16,
        first_graph_wins=True,
        best_coverage_type="N/A",
        rng_name="Philox43210",
        number_of_seeds=3,
        seeds=[1, 0xFFFFFFFF, 0],
        user_seeds=[],
        attempts=1,
        number_of_solutions_found=1,
        solutions_found_ratio=1.0,
        first_attempt_solved=1,
    )
    return row


def test_table_results(result: dict[str, Any]) -> None:
    assert SCHEMA["type"] == "object"
    assert SCHEMA["additionalProperties"] is False
    assert set(SCHEMA["required"]) == set(SCHEMA["properties"])
    validate_result(result)
    result.update(
        command="bulk_create",
        table_create_result="PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED",
        table_create_hresult="0x60040082",
        solution_found=False,
        seeds=[],
        failed_attempts=1,
        number_of_solutions_found=0,
        solutions_found_ratio=0.0,
        first_attempt_solved=0,
    )
    validate_result(result)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("unexpected", 0),
        ("schema_version", 2),
        ("type", "other"),
        ("command", "create"),
        ("table_create_hresult", "0xdeadbeef"),
        ("table_create_result", ""),
        ("attempts", -1),
        ("attempts", True),
        ("number_of_keys", "4"),
        ("key_size_in_bytes", 0),
        ("solution_found", "Y"),
        ("best_coverage_value", "0"),
        ("seeds", "1,2,3"),
        ("seeds", [1, -1]),
        ("user_seeds", [2**32]),
        ("seeds", [0] * 9),
    ],
)
def test_invalid_result(result: dict[str, Any], field: str, value: Any) -> None:
    result[field] = value
    with pytest.raises(ValueError, match=field):
        validate_result(result)


def test_missing_result_field(result: dict[str, Any]) -> None:
    del result["number_of_solutions_found"]
    with pytest.raises(ValueError, match="number_of_solutions_found"):
        validate_result(result)


@pytest.mark.parametrize("stdout", [False, True])
def test_installed_create_result(
    tmp_path: Path, capfdbinary: pytest.CaptureFixture[bytes], stdout: bool
) -> None:
    binary = next(
        (
            folder / name
            for folder in installed_binary_dirs()
            for name in _create_binary_names()
            if (folder / name).is_file()
        ),
        None,
    )
    if binary is None:
        pytest.skip("PerfectHashCreate is not installed in a package or prefix")

    keys = tmp_path / "Example.txt"
    keys.write_text("1\n3\n7\n9\n", encoding="utf-8")
    output = tmp_path / "out"
    output.mkdir()
    report = tmp_path / "results.jsonl"
    request = CreateRequest(
        keys_path=keys,
        output_dir=output,
        maximum_concurrency=1,
        json_output="-" if stdout else report,
    )
    run_create_command(request, create_binary=binary).check_returncode()
    data = capfdbinary.readouterr().out if stdout else report.read_bytes()
    assert data.endswith(b"\n") and data.count(b"\n") == 1
    row = json.loads(data.decode("utf-8"))
    validate_result(row)
    assert row["command"] == "table_create"
    assert row["table_create_result"] == "S_OK"
    assert row["solution_found"] is True
    assert row["keys_name"] == keys.stem
    assert row["number_of_keys"] == 4
    assert len(row["seeds"]) == row["number_of_seeds"] > 0
