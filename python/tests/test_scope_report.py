# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check report arithmetic against small captures with known time courses."""

import json
from pathlib import Path

import pytest

from perfecthash.scope.report import diff, summary
from perfecthash.ui.phscope_io import (
    DENSE_U32,
    SPARSE_ORD_COUNT_U32,
    FunctionRecord,
    ModuleRecord,
    ScopeArtifact,
)


def _trace(stride: int = 4096) -> ScopeArtifact:
    return ScopeArtifact(
        [ModuleRecord(0, 16384, "app"), ModuleRecord(1 << 48, 4096, "lib")],
        [
            FunctionRecord(0, 16, 0, "parse"),
            FunctionRecord(stride, 16, 0, "emit"),
            FunctionRecord(1 << 48, 16, 1, "parse"),
        ],
    )


@pytest.mark.parametrize("encoding", [DENSE_U32, SPARSE_ORD_COUNT_U32])
def test_summary(tmp_path: Path, encoding: int) -> None:
    trace = _trace()
    trace.append_epoch({0: 61, 1: 61})
    trace.append_epoch({})
    trace.append_epoch({2: 90}, phase_id=1)
    trace.append_epoch({0: 200, 1: 200}, phase_id=2)
    trace.append_epoch({0: 1}, phase_id=2)
    path = tmp_path / "app.phscope"
    trace.write(path, encoding)
    with ScopeArtifact.open(path) as replay:
        data = summary(replay, 3, "json")
        assert data == summary(replay, 3, "json")
        markdown = summary(replay, 3)

    result = json.loads(data)
    assert result["duration_ns"] == 50_000_000
    assert result["total_events"] == 613
    assert result["mean_entropy_bits"] == 0.4
    assert result["mean_active_pages_4k"] == 1.2
    assert result["mean_ideal_packed_pages_4k"] == 0.8
    assert result["mean_scatter_ratio"] == 1.2
    assert result["p95_scatter_ratio"] == 2
    assert [p["epochs"] for p in result["phases"]] == [2, 1, 2]
    assert [t["epoch"] for t in result["transitions"]] == [2, 3]
    assert result["transitions"][0]["adjacent_cosine"] == 0

    spikes = result["spikes"]
    assert [s["ordinal"] for s in spikes] == [0, 1, 2]
    assert [s["module"] for s in spikes] == ["app", "app", "lib"]
    assert spikes[0]["epoch"] == 3
    assert spikes[0]["prior_ema"] == pytest.approx(2 * (1 - 2 / 61) ** 2)
    assert spikes[0]["delta"] == trace.spikes(3)[0].delta
    assert spikes[2]["entry_va"] == hex(1 << 48)
    assert "50.000 ms" in markdown and "ScatterRatio" in markdown
    assert "parse" in markdown and "Count - EMA" in markdown


def test_unlabeled_cosine_shifts_and_positive_spikes() -> None:
    trace = _trace()
    trace.append_epoch({0: 100})
    trace.append_epoch({0: 1})
    trace.append_epoch({1: 5})
    trace.append_epoch({0: 2, 1: 2})
    report = json.loads(summary(trace, fmt="json"))
    assert [t["epoch"] for t in report["transitions"]] == [2, 3]
    assert all(s["delta"] > 0 for s in report["spikes"])
    assert all(s["epoch"] != 1 for s in report["spikes"])


def test_diff_measures_elapsed_time_and_page_reduction() -> None:
    before, after = _trace(), _trace(16)
    before.append_epoch({0: 1, 1: 1})
    before.append_epoch({0: 1, 1: 1}, start_ns=30_000_000)
    after.append_epoch({0: 1, 1: 1})
    result = json.loads(diff(before, after, "json"))
    assert result["before"]["duration_ns"] == 40_000_000
    assert result["delta"]["duration_ns"] == -30_000_000
    assert result["delta"]["mean_active_pages_4k"] == -1
    assert result["change_pct"]["mean_scatter_ratio"] == -50
    assert result["change_pct"]["p95_active_pages_4k"] == -50
    markdown = diff(before, after)
    assert "40.000 | 10.000 | -30.000 | -75.00%" in markdown
    assert "ScatterRatio" in markdown and "-50.00%" in markdown


def test_empty_and_invalid() -> None:
    trace = ScopeArtifact([], [])
    report = json.loads(summary(trace, fmt="json"))
    assert report["duration_ns"] == report["mean_entropy_bits"] == 0
    assert report["phases"] == report["transitions"] == report["spikes"] == []
    assert json.loads(diff(trace, trace, "json"))["change_pct"]["duration_ns"] is None
    assert "n/a" in diff(trace, trace)
    with pytest.raises(ValueError, match="positive"):
        summary(trace, 0)
    with pytest.raises(ValueError, match="json"):
        summary(trace, fmt="other")
    with pytest.raises(ValueError, match="json"):
        diff(trace, trace, fmt="other")
