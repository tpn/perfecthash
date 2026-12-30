# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import perfecthash
from perfecthash import _version


def test_package_version() -> None:
    assert perfecthash.__version__ == _version.resolve_runtime_version()


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def clean_version_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for variable in (
        "PERFECTHASH_PYTHON_VERSION",
        "PERFECTHASH_VERSION_OVERRIDE",
        "PERFECTHASH_CONDA_VERSION",
    ):
        monkeypatch.delenv(variable, raising=False)
    return monkeypatch


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("v1.0.0rc0", "1.0.0rc0"),
        ("1.0.0-rc.0", "1.0.0rc0"),
        ("v1.0.0-rc12", "1.0.0rc12"),
        ("1.0.0", "1.0.0"),
    ],
)
def test_version_override(
    clean_version_env: pytest.MonkeyPatch, value: str, expected: str
) -> None:
    clean_version_env.setenv("PERFECTHASH_CONDA_VERSION", "0.9.0")
    clean_version_env.setenv("PERFECTHASH_VERSION_OVERRIDE", "0.9.1")
    clean_version_env.setenv("PERFECTHASH_PYTHON_VERSION", value)
    assert _version.resolve_build_version() == expected
    assert _version.resolve_runtime_version() == expected


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("v1.0.0rc0", "1.0.0rc0"),
        ("v1.0.0rc0-2-gabcdef", "1.0.0rc0"),
        ("v1.0.0-rc.7-2-gabcdef", "1.0.0rc7"),
        ("v1.0.0-rc1", "1.0.0rc1"),
        ("v2.0.0-10-g123abcd", "2.0.0"),
        (None, "1.0.0"),
    ],
)
def test_git_version(
    clean_version_env: pytest.MonkeyPatch,
    tmp_path: Path,
    description: str | None,
    expected: str,
) -> None:
    clean_version_env.setattr(_version, "_source_checkout_root", lambda: tmp_path)
    clean_version_env.setattr(_version, "_git_output", lambda *_: description)
    assert _version.resolve_build_version() == expected


def test_installed_release_candidate(clean_version_env: pytest.MonkeyPatch) -> None:
    def installed(name: str) -> str:
        assert name == "tpn-perfecthash"
        return "1.0.0rc0"

    clean_version_env.setattr(_version, "package_version", installed)
    assert _version.resolve_runtime_version() == "1.0.0rc0"


def test_unpacked_sdist_version(
    clean_version_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Recreate the sdist layout without site packages, build overrides or Git.
    clean_version_env.setenv("PATH", "")
    source = tmp_path / "python/perfecthash/_version.py"
    source.parent.mkdir(parents=True)
    shutil.copyfile(_version.__file__, source)
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "PKG-INFO").write_text(
        "Metadata-Version: 2.4\nName: tpn-perfecthash\nVersion: 1.0.0rc0\n\n"
    )
    output = subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            "import runpy, sys; ns = runpy.run_path(sys.argv[1]); "
            "print(ns['resolve_build_version'](), ns['__version__'])",
            source,
        ],
        cwd=tmp_path,
        text=True,
    )
    assert output.strip() == "1.0.0rc0 1.0.0rc0"


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("0.1", "0.1"),
        ("1.0.0rc0", "1.0.0rc0"),
        ("1.0.0rc12", "1.0.0rc12"),
        ("1.0.0-rc.0", "1.0.0rc0"),
        ("1.0.0-rc12", "1.0.0rc12"),
        ("1.0.0", "1.0.0"),
        ("1.2.3.4", "1.2.3.4"),
    ],
)
def test_wheel_accepts_release_versions(version: str, expected: str) -> None:
    script = ROOT / "scripts" / "build-python-release.py"
    if not script.is_file():
        pytest.skip("Release tooling requires the repository")
    release_version = runpy.run_path(str(script))["release_version"]
    for value in (version, f"v{version}"):
        assert release_version(value) == _version._normalize_version(value) == expected


INVALID_VERSIONS = [
    "",
    "*",
    "v",
    "v1.02.3",
    "1.2.3\n",
    "../1.2.3",
    "1",
    "1.2.3.4.5",
    "1.0.0rc",
    "1.0.0rc01",
    "1.0.0-rc.01",
    "1.0.0-rc.",
    "1.0.0rc0-2-gabcdef",
    "1.0.0.dev1",
]


@pytest.mark.parametrize("version", INVALID_VERSIONS)
def test_invalid_override_raises(
    clean_version_env: pytest.MonkeyPatch, version: str
) -> None:
    clean_version_env.setenv("PERFECTHASH_VERSION_OVERRIDE", "1.0.0")
    clean_version_env.setenv("PERFECTHASH_PYTHON_VERSION", version)
    with pytest.raises(ValueError, match="PERFECTHASH_PYTHON_VERSION"):
        _version.resolve_build_version()
    with pytest.raises(ValueError, match="PERFECTHASH_PYTHON_VERSION"):
        _version.resolve_runtime_version()


@pytest.mark.parametrize("version", INVALID_VERSIONS)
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
