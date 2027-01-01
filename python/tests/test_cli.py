# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

import perfecthash
from perfecthash.cli import app, main
from perfecthash.models import BulkCreateRequest, CreateRequest

runner = CliRunner()


def test_main_returns_zero_for_empty_argv() -> None:
    assert main([]) == 0


def test_module_version_output() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "perfecthash", "--version"],
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0
    assert result.stdout.strip() == f"ph {perfecthash.__version__}"


def test_create_help_includes_curated_hash_functions() -> None:
    result = runner.invoke(
        app,
        ["create", "--help"],
        env={"COLUMNS": "160", "NO_COLOR": "1"},
    )

    assert result.exit_code == 0
    assert "MultiplyShiftR" in result.stdout
    assert "MultiplyShiftRX" in result.stdout
    assert "Mulshrolate2RX" in result.stdout
    assert "Mulshrolate4RX" in result.stdout
    assert "XorShiftMultiplyRX" in result.stdout
    assert "MultiplyXorShiftMultiplyRX" in result.stdout
    assert "Mulshrolate1RX" not in result.stdout
    assert "Mulshrolate3RX" not in result.stdout


def test_create_emit_c_argv_preserves_hash_function_name() -> None:
    result = runner.invoke(
        app,
        [
            "create",
            "keys/example.keys",
            "out",
            "--hash-function",
            "MultiplyShiftR",
            "--maximum-concurrency",
            "0",
            "--graph-impl",
            "3",
            "--max-solve-time-in-seconds",
            "20",
            "--do-not-try-use-hash16-impl",
            "--emit-c-argv",
        ],
    )

    assert result.exit_code == 0
    assert result.stdout.strip() == (
        "PerfectHashCreate keys/example.keys out Chm01 MultiplyShiftR "
        "And 0 --DoNotTryUseHash16Impl --UseFastRange --GraphImpl=3 "
        "--MaxSolveTimeInSeconds=20"
    )


@pytest.mark.parametrize("command", ["create", "bulk-create"])
@pytest.mark.parametrize("dest", [None, "-", "results dir/run.jsonl"])
def test_json_output_is_opt_in(command: str, dest: str | None) -> None:
    args = [command, "keys", "out", "--emit-c-argv"]
    if dest is not None:
        args.extend(["--json-output", dest])
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    flags = [
        arg for arg in shlex.split(result.stdout) if arg.startswith("--JsonOutput")
    ]
    assert flags == ([] if dest is None else [f"--JsonOutput={dest}"])


@pytest.mark.parametrize("command", ["create", "bulk-create"])
@pytest.mark.parametrize("dest", ["", "bad\npath", "bad\rpath"])
def test_json_output_rejects_invalid_paths(command: str, dest: str) -> None:
    result = runner.invoke(
        app, [command, "keys", "out", "--emit-c-argv", "--json-output", dest]
    )
    assert result.exit_code == 2
    assert "--json-output" in re.sub(r"\x1b\[[0-9;]*m", "", result.output)


@pytest.mark.parametrize("command", ["create", "bulk-create"])
def test_binary_only_emits_native_flag(command: str) -> None:
    result = runner.invoke(
        app,
        [
            command,
            "keys",
            "out",
            "--hash-function",
            "MultiplyShiftR",
            "--binary-only",
            "--skip-test-after-create",
            "--emit-c-argv",
        ],
    )

    assert result.exit_code == 0
    assert result.stdout.split().count("--BinaryOnly") == 1
    assert result.stdout.split().count("--SkipTestAfterCreate") == 1


@pytest.mark.parametrize("command", ["create", "bulk-create"])
def test_binary_only_rejects_source_compilation(command: str) -> None:
    result = runner.invoke(
        app,
        [
            command,
            "keys",
            "out",
            "--hash-function",
            "MultiplyShiftR",
            "--binary-only",
            "--compile",
            "--emit-c-argv",
        ],
    )

    assert result.exit_code == 2
    assert "cannot be combined" in result.output


@pytest.mark.parametrize("command", ["create", "bulk-create"])
@pytest.mark.parametrize("width", [None, 1, 2, 4, 8])
def test_offline_text_key_options(command: str, width: int | None) -> None:
    source = ["input.TxT"] if command == "create" else ["keys", "--text-keys"]
    result = runner.invoke(
        app,
        [
            command,
            *source,
            "out",
            "--hash-function",
            "MultiplyShiftRX",
            *(["--key-size-bytes", str(width)] if width else []),
            "--disable-implicit-key-downsizing",
            "--emit-c-argv",
        ],
    )
    assert result.exit_code == 0
    args = result.stdout.split()
    assert args[1] == source[0]
    assert ("--TextKeys" in args) == (command == "bulk-create")
    assert [arg for arg in args if arg.startswith("--KeySizeInBytes")] == (
        [f"--KeySizeInBytes={width}"] if width else []
    )
    assert "--DisableImplicitKeyDownsizing" in args


@pytest.mark.parametrize("command", ["create", "bulk-create"])
@pytest.mark.parametrize("width", ["3", "0", "-1", "4294967300", "no", None])
def test_offline_width_rejects_invalid_values(
    command: str, width: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        command,
        "keys",
        "out",
        "--hash-function",
        "MultiplyShiftR",
        "--emit-c-argv",
        "--key-size-bytes",
    ]
    if width is not None:
        args.append(width)
    assert main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    # Typer may style each segment of the option name separately.
    error = re.sub(r"\x1b\[[0-9;]*m", "", captured.err)
    assert "--key-size-bytes" in error
    if width == "no":
        assert "integer" in error
    elif width is not None:
        assert "must be 1, 2, 4 or 8" in error


def test_create_dry_run_renders_resolved_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perfecthash.cli as cli_module

    def fake_render_create_command(*args: object, **kwargs: object) -> list[str]:
        del args, kwargs
        return ["/tmp/PerfectHashCreate", "keys/example.keys", "out"]

    monkeypatch.setattr(
        cli_module,
        "render_create_command",
        fake_render_create_command,
    )

    result = runner.invoke(
        app,
        [
            "create",
            "keys/example.keys",
            "out",
            "--hash-function",
            "MultiplyShiftR",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0
    assert result.stdout.strip() == "/tmp/PerfectHashCreate keys/example.keys out"


def test_create_executes_c_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    import perfecthash.cli as cli_module

    recorded_request: CreateRequest | None = None
    recorded_kwargs: dict[str, object] | None = None

    def fake_run_create_command(
        *args: object, **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        nonlocal recorded_request
        nonlocal recorded_kwargs
        assert isinstance(args[0], CreateRequest)
        recorded_request = args[0]
        recorded_kwargs = dict(kwargs)
        return subprocess.CompletedProcess(args=["fake"], returncode=0)

    monkeypatch.setattr(cli_module, "run_create_command", fake_run_create_command)

    result = runner.invoke(
        app,
        [
            "create",
            "keys/example.keys",
            "out",
            "--hash-function",
            "MultiplyShiftR",
            "--create-binary",
            str(Path("/tmp/PerfectHashCreate")),
        ],
    )

    assert result.exit_code == 0
    assert recorded_request is not None
    assert recorded_kwargs is not None
    request = recorded_request
    assert request.keys_path == Path("keys/example.keys")
    assert request.output_dir == Path("out")
    assert request.hash_function.value == "MultiplyShiftR"
    assert recorded_kwargs == {
        "create_binary": Path("/tmp/PerfectHashCreate"),
    }


def test_bulk_create_emit_c_argv_preserves_hash_function_name() -> None:
    result = runner.invoke(
        app,
        [
            "bulk-create",
            "keys",
            "out",
            "--hash-function",
            "MultiplyShiftR",
            "--quiet",
            "--skip-test-after-create",
            "--emit-c-argv",
        ],
    )

    assert result.exit_code == 0
    assert result.stdout.strip() == (
        "PerfectHashBulkCreate keys out Chm01 MultiplyShiftR And 0 "
        "--SkipTestAfterCreate --Quiet --UseFastRange"
    )


def test_bulk_create_dry_run_renders_resolved_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perfecthash.cli as cli_module

    def fake_render_bulk_create_command(
        *args: object,
        **kwargs: object,
    ) -> list[str]:
        del args, kwargs
        return ["/tmp/PerfectHashBulkCreate", "keys", "out"]

    monkeypatch.setattr(
        cli_module,
        "render_bulk_create_command",
        fake_render_bulk_create_command,
    )

    result = runner.invoke(
        app,
        [
            "bulk-create",
            "keys",
            "out",
            "--hash-function",
            "MultiplyShiftR",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0
    assert result.stdout.strip() == "/tmp/PerfectHashBulkCreate keys out"


def test_bulk_create_executes_c_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    import perfecthash.cli as cli_module

    recorded_request: BulkCreateRequest | None = None
    recorded_kwargs: dict[str, object] | None = None

    def fake_run_bulk_create_command(
        *args: object,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[bytes]:
        nonlocal recorded_request
        nonlocal recorded_kwargs
        assert isinstance(args[0], BulkCreateRequest)
        recorded_request = args[0]
        recorded_kwargs = dict(kwargs)
        return subprocess.CompletedProcess(args=["fake"], returncode=0)

    monkeypatch.setattr(
        cli_module,
        "run_bulk_create_command",
        fake_run_bulk_create_command,
    )

    result = runner.invoke(
        app,
        [
            "bulk-create",
            "keys",
            "out",
            "--hash-function",
            "MultiplyShiftR",
            "--bulk-create-binary",
            str(Path("/tmp/PerfectHashBulkCreate")),
        ],
    )

    assert result.exit_code == 0
    assert recorded_request is not None
    assert recorded_kwargs is not None
    request = recorded_request
    assert request.keys_dir == Path("keys")
    assert request.output_dir == Path("out")
    assert request.hash_function.value == "MultiplyShiftR"
    assert recorded_kwargs == {
        "bulk_create_binary": Path("/tmp/PerfectHashBulkCreate"),
    }


def test_cli_bipartite_fastrange_flags_and_build_online(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    res_fr = runner.invoke(
        app,
        [
            "create",
            "keys/example.keys",
            "out",
            "--hash-function",
            "XorShiftMultiplyRX",
            "--fast-range",
            "--disable-odd-seeds",
            "--emit-c-argv",
        ],
    )
    assert res_fr.exit_code == 0
    assert "--UseFastRange" in res_fr.stdout
    assert "--DisableOddSeeds" in res_fr.stdout

    res_bp = runner.invoke(
        app,
        [
            "bulk-create",
            "keys",
            "out",
            "--hash-function",
            "MultiplyShiftRX",
            "--bipartite",
            "--emit-c-argv",
        ],
    )
    assert res_bp.exit_code == 0
    assert "--UseBipartiteGraph" in res_bp.stdout

    res_both = runner.invoke(
        app,
        [
            "bulk-create",
            "keys",
            "out",
            "--hash-function",
            "MultiplyShiftRX",
            "--bipartite",
            "--fast-range",
            "--emit-c-argv",
        ],
    )
    assert res_both.exit_code == 0
    assert "--UseFastRange" in res_both.stdout
    assert "--UseBipartiteGraph" not in res_both.stdout

    from perfecthash.online.rawdog_jit import find_default_rawdog_jit_library_path

    if find_default_rawdog_jit_library_path() is not None:
        from array import array

        keys_file = tmp_path / "online_pilot.keys"
        keys_arr = array(
            "I",
            [0]
            + [((i * 2654435761) ^ 0x5A5A5A5A) & 0xFFFFFFFF for i in range(1, 2048)],
        )
        keys_file.write_bytes(keys_arr.tobytes())
        res_online = runner.invoke(
            app,
            [
                "build-online",
                str(keys_file),
                "--algorithm",
                "pilot_mphf",
                "--prefetch",
            ],
        )
        assert res_online.exit_code == 0
        assert "algorithm=pilot_mphf" in res_online.stdout
        assert "keys=2048" in res_online.stdout

        res_fr_online = runner.invoke(
            app,
            [
                "build-online",
                str(keys_file),
                "--fast-range",
            ],
        )
        assert res_fr_online.exit_code == 0
        assert "algorithm=chm01" in res_fr_online.stdout

        nonzero_keys_file = tmp_path / "online_chm_nonzero.keys"
        nonzero_keys_file.write_bytes(keys_arr[1:].tobytes())
        res_raw_online = runner.invoke(
            app,
            [
                "build-online",
                str(nonzero_keys_file),
                "--disable-odd-seeds",
            ],
        )
        assert res_raw_online.exit_code == 0
        assert "algorithm=chm01" in res_raw_online.stdout

        res_bad = runner.invoke(
            app,
            [
                "build-online",
                str(keys_file),
                "--algorithm",
                "pilot_mphf",
                "--fast-range",
            ],
        )
        assert res_bad.exit_code == 2

        res_bad_raw = runner.invoke(
            app,
            [
                "build-online",
                str(keys_file),
                "--algorithm",
                "pilot_mphf",
                "--disable-odd-seeds",
            ],
        )
        assert res_bad_raw.exit_code == 2

    from array import array as _arr

    from perfecthash import cli as cli_mod
    from perfecthash.table import TableAlgorithm

    class _FakeOutOfRangePilotTable:
        algorithm = TableAlgorithm.PilotMphf
        key_count = 4
        table_size_bytes = 16
        bits_per_key = 2.5

        def __enter__(self) -> _FakeOutOfRangePilotTable:
            return self

        def __exit__(
            self,
            exc_type: object,
            exc: object,
            tb: object,
        ) -> None:
            del exc_type, exc, tb

        def index_many(self, keys: object) -> list[int]:
            del keys
            return [0, 1, 2, 4]

    captured_kwargs: dict[str, object] = {}

    def _fake_build_table(*args: object, **kwargs: object) -> _FakeOutOfRangePilotTable:
        del args
        captured_kwargs.update(kwargs)
        return _FakeOutOfRangePilotTable()

    oor_keys = tmp_path / "oor_pilot.keys"
    oor_keys.write_bytes(_arr("I", [10, 20, 30, 40]).tobytes())
    monkeypatch.setattr(
        cli_mod,
        "build_table",
        _fake_build_table,
    )
    res_oor = runner.invoke(
        app,
        ["build-online", str(oor_keys), "--algorithm", "pilot_mphf"],
    )
    assert res_oor.exit_code == 1
    assert "out of [0, key_count) range" in res_oor.output
    assert captured_kwargs["prefetch"] is False
    assert captured_kwargs["deep_prefetch_batch"] is False
    assert (
        captured_kwargs["hash_function"]
        == perfecthash.GoodHashFunction.XorShiftMultiplyRX
    )

    captured_kwargs.clear()
    runner.invoke(app, ["build-online", str(oor_keys), "--prefetch"])
    assert captured_kwargs["prefetch"] is True
    assert captured_kwargs["deep_prefetch_batch"] is False

    captured_kwargs.clear()
    runner.invoke(
        app,
        ["build-online", str(oor_keys), "--fast-range"],
    )
    assert captured_kwargs["algorithm"] == TableAlgorithm.Chm01
    assert (
        captured_kwargs["hash_function"]
        == perfecthash.GoodHashFunction.XorShiftMultiplyRX
    )

    for opt_out in ("--no-fast-range", "--disable-fast-range"):
        for flags, expected in (
            ([], TableAlgorithm.PilotMphf),
            (["--algorithm", "pilot_mphf"], TableAlgorithm.PilotMphf),
            (["--algorithm", "PilotMphf"], TableAlgorithm.PilotMphf),
            (["--algorithm", "CompactPilot"], TableAlgorithm.PilotMphf),
            (["--algorithm", "Chm01"], TableAlgorithm.Chm01),
            (["--hash-function", "MultiplyShiftR"], TableAlgorithm.Chm01),
        ):
            captured_kwargs.clear()
            runner.invoke(app, ["build-online", str(oor_keys), *flags, opt_out])
            assert captured_kwargs["algorithm"] == expected
            assert captured_kwargs["fast_range"] is False


@pytest.mark.parametrize("command", ["create", "bulk-create"])
@pytest.mark.parametrize(
    "options,expected_hash,fast_range",
    [
        ("", "XorShiftMultiplyRX", True),
        ("--fast-range", "XorShiftMultiplyRX", True),
        ("--no-fast-range", "XorShiftMultiplyRX", False),
        ("--disable-fast-range --table-elements 128", "XorShiftMultiplyRX", False),
        ("--table-elements 32", "XorShiftMultiplyRX", False),
        ("--table-elements 192", "XorShiftMultiplyRX", True),
        ("--bipartite", "XorShiftMultiplyRX", False),
        ("--graph-impl 2", "XorShiftMultiplyRX", False),
        ("--key-size-bytes 8", "MultiplyShiftRX", True),
        (
            "--key-size-bytes 8 --hash-function XorShiftMultiplyRX",
            "XorShiftMultiplyRX",
            True,
        ),
        (
            "--key-size-bytes 8 --disable-implicit-key-downsizing",
            "MultiplyShiftRX",
            False,
        ),
        ("--tune-best-graph --use-key-delta-pre-filter", "MultiplyShiftRX", False),
        (
            "--tune-best-graph --use-key-delta-pre-filter --fast-range",
            "MultiplyShiftRX",
            True,
        ),
        ("--use-cache-skew", "XorShiftMultiplyRX", True),
    ],
)
def test_offline_defaults(
    command: str, options: str, expected_hash: str, fast_range: bool
) -> None:
    result = runner.invoke(
        app, [command, "keys", "out", *options.split(), "--emit-c-argv"]
    )
    assert result.exit_code == 0, result.output
    args = result.stdout.split()
    assert args[3:6] == ["Chm01", expected_hash, "And"]
    assert ("--UseFastRange" in args) == fast_range
    assert ("--UseBipartiteGraph" in args) == ("--bipartite" in options)


@pytest.mark.parametrize("command", ["create", "bulk-create"])
def test_offline_autodetect_text_width(command: str) -> None:
    source = ["Powers.txt"] if command == "create" else ["keys", "--text-keys"]
    args = [command, *source, "out", "--emit-c-argv"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "Chm01 MultiplyShiftRX And" in result.stdout
    assert "--UseFastRange" in result.stdout
    result = runner.invoke(app, [*args, "--key-size-bytes", "4"])
    assert "Chm01 XorShiftMultiplyRX And" in result.stdout
    assert "--UseFastRange" in result.stdout
    result = runner.invoke(app, [*args, "--disable-implicit-key-downsizing"])
    assert "Chm01 MultiplyShiftRX And" in result.stdout
    assert "--UseFastRange" not in result.stdout


def test_contraction_defaults_and_conflicts() -> None:
    args = [
        "create",
        "keys",
        "out",
        "--algorithm",
        "Chm02",
        "--use-fixed-seed1-contraction",
        "--emit-c-argv",
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "Chm02 MultiplyShiftRX And" in result.stdout
    assert "--UseFastRange" not in result.stdout
    for conflict in (["--fast-range"], ["--hash-function", "XorShiftMultiplyRX"]):
        assert runner.invoke(app, [*args, *conflict]).exit_code == 2


@pytest.mark.parametrize("command", ["create", "bulk-create"])
@pytest.mark.parametrize(
    "options",
    [
        "--fast-range --disable-fast-range",
        "--fast-range --graph-impl 1",
        "--no-fast-range --fast-range-bank1-ratio 1.5",
        "--no-fast-range --fast-range-asymmetry-preset Auto",
        "--no-fast-range --table-elements 192",
        "--key-size-bytes 8 --disable-implicit-key-downsizing "
        "--hash-function XorShiftMultiplyRX",
        "--tune-best-graph --use-key-delta-pre-filter "
        "--hash-function XorShiftMultiplyRX",
    ],
)
def test_explicit_offline_conflicts(command: str, options: str) -> None:
    result = runner.invoke(
        app, [command, "keys", "out", *options.split(), "--emit-c-argv"]
    )
    assert result.exit_code == 2, result.output
    assert not result.stdout


def test_wheel_maintainer_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import importlib

    from perfecthash import cli, discovery

    # An installed wheel may live in a virtual environment inside a checkout.
    (tmp_path / "pyproject.toml").touch()
    package = tmp_path / "python" / "perfecthash"
    package.mkdir(parents=True)
    assert discovery.source_checkout_root(package / "cli.py") == tmp_path
    wheel = tmp_path / ".venv" / "site-packages" / "perfecthash" / "cli.py"
    assert discovery.source_checkout_root(wheel) is None

    try:
        with monkeypatch.context() as patch:
            patch.setattr(discovery, "source_checkout_root", lambda _: None)
            for mode in ("0", "1"):
                patch.setenv("PERFECTHASH_DEV_CLI", mode)
                importlib.reload(cli)
                names = {group.name for group in cli.app.registered_groups}
                assert {"wasm", "bolt", "scope"} <= names
                assert (names & {"dev", "docs"}) == (
                    {"dev", "docs"} if mode == "1" else set()
                )
    finally:
        importlib.reload(cli)


@pytest.mark.parametrize(
    ("source", "output", "extra", "error"),
    [
        ("keys.txt", "sample.mjs", ["--emit-mjs"], "distinct bundle and loader"),
        ("keys.txt", "keys.txt", [], "overwrite an input"),
        ("keys.mjs", "keys.phwasm", ["--emit-mjs"], "overwrite an input"),
    ],
)
def test_wasm_pack_rejects_overwrites_before_writing(
    tmp_path: Path, source: str, output: str, extra: list[str], error: str
) -> None:
    keys = tmp_path / source
    bundle = tmp_path / output
    keys.write_bytes(b"123\n456\n")
    result = runner.invoke(app, ["wasm", "pack", str(keys), "-o", str(bundle), *extra])
    assert result.exit_code == 2, result.output
    assert error in result.output
    assert keys.read_bytes() == b"123\n456\n"
    assert list(tmp_path.iterdir()) == [keys]


@pytest.mark.parametrize("symlink", [True, False])
def test_wasm_pack_rejects_loader_alias(tmp_path: Path, symlink: bool) -> None:
    keys = tmp_path / "keys.txt"
    bundle = tmp_path / "sample.phwasm"
    keys.write_bytes(b"123\n456\n")
    loader = bundle.with_suffix(".mjs")
    try:
        if symlink:
            loader.symlink_to(bundle)  # Neither target exists before packing.
        else:
            bundle.write_bytes(b"original")
            loader.hardlink_to(bundle)
    except OSError as exc:
        pytest.skip(f"Cannot create file link: {exc}")
    result = runner.invoke(
        app, ["wasm", "pack", str(keys), "-o", str(bundle), "--emit-mjs"]
    )
    assert result.exit_code == 2, result.output
    assert "distinct bundle and loader" in result.output
    if symlink:
        assert not bundle.exists()
    else:
        assert bundle.read_bytes() == b"original"


def test_wasm_pack_preserves_directory_input_header(tmp_path: Path) -> None:
    header = tmp_path / "sample_CppHeaderOnly.hpp"
    header.write_bytes(b"original")
    result = runner.invoke(app, ["wasm", "pack", str(tmp_path), "-o", str(header)])
    assert result.exit_code == 2, result.output
    assert "overwrite an input" in result.output
    assert header.read_bytes() == b"original"
