# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Exercise the published installers offline with real archives and a curl stub."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

GUIDE = Path(__file__).resolve().parents[1] / "guide"
VERSION = "1.0.0rc1"
pytestmark = pytest.mark.skipif(
    sys.platform not in ("linux", "darwin"), reason="The curl stub uses a POSIX shell"
)


@dataclass
class Installer:
    command: list[str]
    uninstall: str
    target: Path
    launcher: Path
    checksum: Path

    def run(self, *args: str, error: str = "", **env: str) -> None:
        result = subprocess.run(
            [*self.command, *args],
            env={**os.environ, **env},
            cwd=self.checksum.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
        )
        if error:
            assert result.returncode != 0 and error in result.stdout, result.stdout
        else:
            assert result.returncode == 0, result.stdout


@pytest.fixture(params=["bash", "pwsh"])
def installer(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Installer:
    if not shutil.which(request.param):
        pytest.skip(f"{request.param} is unavailable")
    prefix = tmp_path / "SDK root"
    commands = tmp_path / "commands"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PERFECTHASH_INSTALL_DIR", str(prefix))
    monkeypatch.setenv("PERFECTHASH_BIN_DIR", str(commands))
    monkeypatch.setenv("PERFECTHASH_VERSION", VERSION)
    monkeypatch.setenv("PERFECTHASH_BASE_URL", "https://example.invalid/releases")

    if request.param == "pwsh":
        monkeypatch.setenv("OS", "Windows_NT")
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
        monkeypatch.setenv("PROCESSOR_ARCHITECTURE", "AMD64")
        monkeypatch.delenv("PROCESSOR_ARCHITEW6432", raising=False)
        monkeypatch.delenv("PERFECTHASH_ARCH", raising=False)
        command = ["pwsh", "-NoProfile", "-File", str(GUIDE / "install.ps1")]
        uninstall = "-Uninstall"
        tag = "windows-x86_64"
        program = "PerfectHashCreate.exe"
        launcher = commands / "PerfectHashCreate.cmd"
        curl = tmp_path / "curl.exe"
        fmt = "zip"
    else:
        command = ["bash", str(GUIDE / "install.sh")]
        uninstall = "--uninstall"
        system = "macos" if sys.platform == "darwin" else "linux"
        machine = "arm64" if platform.machine() in ("aarch64", "arm64") else "x86_64"
        tag = f"{system}-{machine}"
        program = "PerfectHashCreate"
        launcher = commands / program
        curl = tmp_path / "curl"
        fmt = "gztar"

    name = f"perfecthash-{VERSION}-full-{tag}"
    binary = tmp_path / name / "bin" / program
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"test binary")
    binary.chmod(0o755)
    archive = Path(shutil.make_archive(str(tmp_path / name), fmt, tmp_path, name))
    checksum = Path(f"{archive}.sha256")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    checksum.write_text(f"{digest}  /builder/{archive.name}\n")
    curl.write_text(
        '#!/bin/sh\nset -eu\necho "$@" >> "$HOME/downloads"\n'
        'while [ "$1" != -o ]; do shift; done\ncp "$HOME/${3##*/}" "$2"\n'
    )
    curl.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    return Installer(command, uninstall, prefix / VERSION, launcher, checksum)


def test_install_reuse_and_selective_uninstall(
    installer: Installer, tmp_path: Path
) -> None:
    installer.run()
    assert installer.launcher.is_file()
    downloads = tmp_path / "downloads"
    downloads.unlink()
    installer.launcher.unlink()
    installer.run()
    assert installer.launcher.is_file()
    assert not downloads.exists()
    unrelated = installer.launcher.with_stem("PerfectHashR11")
    unrelated.write_text("user file")
    installer.run(installer.uninstall, PERFECTHASH_VERSION="")
    assert not installer.target.exists()
    assert not os.path.lexists(installer.launcher)
    assert unrelated.read_text() == "user file"


def test_uninstall_requires_matching_platform(installer: Installer) -> None:
    installer.run()
    marker = installer.target / ".perfecthash-install"
    original = installer.launcher.read_bytes()
    system, arch = marker.read_text().strip().split("-")
    other = "x86_64" if arch == "arm64" else "arm64"
    marker.write_text(f"{system}-{other}")
    installer.run(error="Platform mismatch")
    installer.run(installer.uninstall, error="Platform mismatch")
    assert marker.is_file() and installer.launcher.read_bytes() == original
    marker.unlink()
    installer.run(installer.uninstall, error="No managed install")
    assert installer.target.is_dir() and installer.launcher.read_bytes() == original


@pytest.mark.parametrize("installer", ["pwsh"], indirect=True)
def test_uninstall_emulated_sdk_requires_matching_arch(installer: Installer) -> None:
    installer.run("-Arch", "x86_64", PROCESSOR_ARCHITECTURE="ARM64")
    installer.run("-Uninstall", "-Arch", "arm64", error="Platform mismatch")
    installer.run(
        "-Uninstall", PROCESSOR_ARCHITEW6432="ARM64", error="Platform mismatch"
    )
    assert installer.target.is_dir() and installer.launcher.is_file()
    installer.run("-Uninstall", "-Arch", "x86_64", PROCESSOR_ARCHITECTURE="ARM64")
    assert not installer.target.exists() and not installer.launcher.exists()


def test_checksum_mismatch_cleans_staging(installer: Installer) -> None:
    installer.checksum.write_text("0" * 64)
    installer.run(error="SHA-256 mismatch")
    assert not list(installer.target.parent.iterdir())
    assert not os.path.lexists(installer.launcher)


def test_bin_collision_before_download(installer: Installer, tmp_path: Path) -> None:
    installer.run(
        PERFECTHASH_BIN_DIR=str(installer.target / "bin"),
        error="Choose a separate directory",
    )
    assert not (tmp_path / "downloads").exists()
    assert not installer.target.exists()


def test_launchers_inside_another_sdk(installer: Installer, tmp_path: Path) -> None:
    installer.run()
    older = installer.target.rename(installer.target.with_name("1.0.0rc0"))
    commands = older / "local" / "commands"
    downloads = tmp_path / "downloads"
    downloads.unlink()
    installer.run(
        PERFECTHASH_BIN_DIR=str(commands), error="Choose a separate directory"
    )
    assert not downloads.exists()
    assert not installer.target.exists()
    assert not commands.exists()

    # An earlier installer could already have put commands in the old SDK.
    commands.mkdir(parents=True)
    custom = commands / "my-command"
    custom.write_text("keep")
    installer.run(
        installer.uninstall,
        PERFECTHASH_VERSION=older.name,
        PERFECTHASH_BIN_DIR=str(commands),
        error="Choose a separate directory",
    )
    assert custom.read_text() == "keep"


def test_prefix_inside_another_sdk(installer: Installer, tmp_path: Path) -> None:
    installer.run()
    downloads = tmp_path / "downloads"
    downloads.unlink()
    nested = installer.target / "local"
    installer.run(
        PERFECTHASH_INSTALL_DIR=str(nested),
        PERFECTHASH_BIN_DIR=str(tmp_path / "other commands"),
        error="Choose a separate directory",
    )
    assert not downloads.exists()
    assert not nested.exists()
    assert installer.launcher.is_file()


def test_uninstall_preserves_nested_sdk(installer: Installer) -> None:
    installer.run()
    nested = installer.target / "local" / "1.0.0rc0"
    nested.mkdir(parents=True)
    marker = installer.target / ".perfecthash-install"
    shutil.copy(marker, nested)
    installer.run(installer.uninstall, error="nested SDK")
    assert marker.is_file()
    assert (nested / marker.name).is_file()
    assert installer.launcher.is_file()


def test_uninstall_preserves_commands_through_alias(
    installer: Installer, tmp_path: Path
) -> None:
    installer.run()
    commands = installer.target / "bin"
    personal = commands / "personal.cmd"
    personal.write_text("keep")
    alias = tmp_path / "linked commands"
    alias.symlink_to(commands, target_is_directory=True)
    installer.run(
        installer.uninstall,
        PERFECTHASH_BIN_DIR=str(alias),
        error="Choose a separate directory",
    )
    assert personal.read_text() == "keep"
    assert installer.launcher.is_file()


def test_command_dir_is_file(installer: Installer, tmp_path: Path) -> None:
    commands = installer.launcher.parent
    commands.write_text("keep")
    installer.run(error="Not a directory")
    assert not (tmp_path / "downloads").exists()
    assert not installer.target.exists()
    assert commands.read_text() == "keep"


def test_prefix_at_launcher_path(installer: Installer, tmp_path: Path) -> None:
    installer.run(
        PERFECTHASH_INSTALL_DIR=str(installer.launcher),
        error="Choose a separate directory",
    )
    assert not (tmp_path / "downloads").exists()
    assert not installer.launcher.exists()


@pytest.mark.parametrize("installer", ["bash"], indirect=True)
def test_launcher_collision_through_root_alias(
    installer: Installer, tmp_path: Path
) -> None:
    alias = tmp_path / "root"
    alias.symlink_to("/")
    prefix = alias / installer.launcher.relative_to("/")
    installer.run(
        PERFECTHASH_INSTALL_DIR=str(prefix), error="Choose a separate directory"
    )
    assert not (tmp_path / "downloads").exists()
    assert not installer.launcher.exists()


@pytest.mark.parametrize("installer", ["bash"], indirect=True)
def test_piped_installer(installer: Installer, tmp_path: Path) -> None:
    subprocess.run(
        ["bash"],
        input=(GUIDE / "install.sh").read_bytes(),
        cwd=tmp_path,
        check=True,
        timeout=30,
    )
    assert installer.launcher.is_file()


def test_sourcing_preserves_caller() -> None:
    script = """
        trap 'echo original' EXIT
        options=$SHELLOPTS
        source "$1" --help && exit 1
        [[ $SHELLOPTS == "$options" ]] || exit 1
        for name in main fail fetch; do
            if declare -F "$name"; then exit 1; fi
        done
    """
    result = subprocess.run(
        ["bash", "-c", script, "caller", GUIDE / "install.sh"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "original"


@pytest.mark.parametrize("installer", ["bash"], indirect=True)
def test_relative_launcher_inside_sdk(installer: Installer, tmp_path: Path) -> None:
    installer.run(
        "--prefix",
        ".",
        PERFECTHASH_BIN_DIR=f"{VERSION}/commands",
        error="Choose a separate directory",
    )
    assert not (tmp_path / "downloads").exists()
    assert not (tmp_path / VERSION).exists()


@pytest.mark.parametrize("installer", ["bash"], indirect=True)
def test_uninstall_rejects_unrelated_link(installer: Installer) -> None:
    installer.run()
    installer.launcher.unlink()
    relative = Path(VERSION) / "bin" / "PerfectHashCreate"
    installer.launcher.symlink_to(relative)
    installer.run("--uninstall", PERFECTHASH_VERSION="", error="Specify --version")
    assert installer.target.is_dir()
    assert installer.launcher.readlink() == relative


@pytest.mark.parametrize("installer", ["bash"], indirect=True)
def test_missing_parent_cannot_hide_existing_command(installer: Installer) -> None:
    installer.launcher.parent.mkdir()
    installer.launcher.write_text("user file")
    via_sdk = installer.target.parent / ".." / installer.launcher.parent.name
    installer.run(PERFECTHASH_BIN_DIR=str(via_sdk), error="Refusing to replace")
    assert not installer.launcher.is_symlink()
    assert installer.launcher.read_text() == "user file"


@pytest.mark.parametrize("installer", ["bash"], indirect=True)
def test_uninstall_through_regular_file(installer: Installer) -> None:
    installer.run()
    file = installer.target.parent / "file"
    file.touch()
    sentinel = installer.target / "user-data"
    sentinel.write_text("keep")
    installer.run("--prefix", str(file / ".."), "--uninstall", error="Not a directory")
    assert sentinel.read_text() == "keep"
    assert installer.launcher.is_file()


@pytest.mark.parametrize("installer", ["bash"], indirect=True)
def test_uninstall_preserves_newline_in_prefix(installer: Installer) -> None:
    installer.run()
    neighbor = Path(f"{installer.target.parent}\n")
    neighbor.mkdir()
    alias = neighbor.with_name("alias")
    alias.symlink_to(neighbor)
    for prefix in (neighbor, alias):
        installer.run(
            "--prefix", str(prefix), "--uninstall", error="No managed install"
        )
        assert installer.launcher.is_file()


@pytest.mark.parametrize("installer", ["bash"], indirect=True)
@pytest.mark.parametrize(
    "name,symlink", [("current", True), ("1.0.0", True), ("local", False)]
)
def test_preserve_user_launcher(installer: Installer, name: str, symlink: bool) -> None:
    installer.run()
    alias = installer.target.with_name(name)
    if symlink:
        alias.symlink_to(installer.target)
    else:
        shutil.copytree(installer.target, alias)
    pinned = alias / "bin" / installer.launcher.name
    installer.launcher.unlink()
    installer.launcher.symlink_to(pinned)
    installer.run(error="Refusing to replace")
    assert installer.launcher.readlink() == pinned
    installer.run("--uninstall", PERFECTHASH_VERSION="", error="Specify --version")
    assert installer.target.is_dir()
    installer.run("--uninstall")
    assert installer.launcher.readlink() == pinned


@pytest.mark.parametrize("installer", ["bash"], indirect=True)
def test_uninstall_requires_exact_tool_name(installer: Installer) -> None:
    installer.run()
    custom = installer.target / "bin" / "PerfectHashCreate\n"
    custom.write_text("keep")
    installer.launcher.unlink()
    installer.launcher.symlink_to(custom)
    installer.run("--uninstall", PERFECTHASH_VERSION="", error="Specify --version")
    assert installer.launcher.readlink() == custom
    assert custom.read_text() == "keep"


@pytest.mark.parametrize("installer", ["bash"], indirect=True)
def test_symlinked_version_directory(installer: Installer, tmp_path: Path) -> None:
    installer.run()
    physical = installer.target.rename(tmp_path / "physical")
    installer.target.symlink_to(physical)
    installer.run(
        PERFECTHASH_BIN_DIR=str(installer.target / "commands"),
        error="symlink",
    )
    assert not (physical / "commands").exists()
    installer.run("--uninstall", error="symlink")
    assert installer.target.is_symlink()
    assert installer.launcher.is_file()


@pytest.mark.parametrize("installer", ["bash"], indirect=True)
def test_infer_version_from_legacy_launcher(installer: Installer) -> None:
    installer.run()
    # Keep the literal /./ in the old link, which pathlib would normalize.
    legacy = f"{installer.target.parent}/./{VERSION}/bin/{installer.launcher.name}"
    installer.launcher.unlink()
    installer.launcher.symlink_to(legacy)
    assert os.readlink(installer.launcher) == legacy
    installer.run("--uninstall", PERFECTHASH_VERSION="")
    assert not os.path.lexists(installer.launcher)
    assert not installer.target.exists()


@pytest.mark.parametrize("installer", ["bash"], indirect=True)
def test_equivalent_prefix_removes_launcher(
    installer: Installer, tmp_path: Path
) -> None:
    installer.run("--prefix", ".")
    installer.run("--prefix", str(tmp_path), "--uninstall")
    assert not os.path.lexists(installer.launcher)
    assert not (tmp_path / VERSION).exists()


@pytest.mark.parametrize("installer", ["bash"], indirect=True)
def test_launcher_case_on_macos(installer: Installer, tmp_path: Path) -> None:
    if sys.platform != "darwin":
        # Exercise the same pre-download check on the Linux docs runner.
        uname = tmp_path / "uname"
        uname.write_text(
            '#!/bin/sh\nif [ "$1" = -s ]; then echo Darwin; else echo arm64; fi\n'
        )
        uname.chmod(0o755)
    launcher_dir = tmp_path / "sdk root" / VERSION / "commands"
    installer.run(
        PERFECTHASH_BIN_DIR=str(launcher_dir),
        error="Choose a separate directory",
    )
    assert not installer.target.exists()
