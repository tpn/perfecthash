from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import perfecthash
from perfecthash._version import resolve_runtime_version


def test_package_version() -> None:
    assert perfecthash.__version__ == resolve_runtime_version()


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("version", ["*", "v", "v1.02.3", "1.2.3\n", "../1.2.3"])
def test_wheel_rejects_invalid_version(version: str, tmp_path: Path) -> None:
    script = ROOT / "scripts" / "build-python-release.py"
    if not script.is_file():
        pytest.skip("Release tooling requires the repository")
    dist = tmp_path / "dist"
    result = subprocess.run(
        [sys.executable, script, "--version", version, "--dist-dir", dist],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "numeric --version" in result.stderr
    assert not dist.exists()


def test_tag_version_dry_run(tmp_path: Path) -> None:
    script = ROOT / "ci" / "cut-release.sh"
    if (
        sys.platform == "win32"
        or not script.is_file()
        or not shutil.which("git")
        or not shutil.which("bash")
    ):
        pytest.skip("Tag helper requires a POSIX checkout with Git")
    # Use an empty repository so existing release tags cannot affect the test.
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    helper = tmp_path / "ci" / script.name
    helper.parent.mkdir()
    shutil.copyfile(script, helper)
    for version in ("v1.2.0", "v01.2", "v1.02", "v1.2.03"):
        result = subprocess.run(
            ["bash", helper, "--allow-dirty", "--dry-run", "--version", version],
            cwd=tmp_path,
            text=True,
            capture_output=True,
        )
        if version == "v1.2.0":
            assert result.returncode == 0
            assert "tag -a v1.2.0" in result.stdout
        else:
            assert result.returncode != 0
            assert "invalid version" in result.stderr
