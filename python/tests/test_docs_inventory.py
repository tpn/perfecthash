# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Check source inventories and guide drift against the checkout being documented."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

import perfecthash
from perfecthash.docs import c_headers, inventory, native, site
from perfecthash.docs.research_tooltips import RESEARCH_TOOLTIPS

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    not (ROOT / "src/PerfectHash").is_dir(), reason="Requires the full source checkout"
)
runner = CliRunner()


def _assert_no_checkout_paths(node: Any, root: Path) -> None:
    prefixes = tuple(dict.fromkeys((f"{root}{os.sep}", f"{root.as_posix()}/")))
    exact = {str(root), root.as_posix()}
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"path", "routine_source", "source"} and isinstance(value, str):
                assert not Path(value).is_absolute(), f"{key}={value!r}"
                assert "\\" not in value, f"{key}={value!r}"
            _assert_no_checkout_paths(value, root)
    elif isinstance(node, list):
        for item in node:
            _assert_no_checkout_paths(item, root)
    elif isinstance(node, str):
        assert node not in exact, f"checkout root leaked: {node!r}"
        assert not node.startswith(prefixes), f"checkout path leaked: {node!r}"


@pytest.fixture(scope="module")
def catalog(
    app: typer.Typer,
) -> dict[str, Any]:
    result = runner.invoke(app, ["docs", "inventory"])
    assert result.exit_code == 0, result.output
    data: dict[str, Any] = json.loads(result.stdout)
    assert set(data) == {
        "c_headers",
        "errors",
        "flags",
        "etw",
        "python",
        "wasm",
        "rust",
    }
    _assert_no_checkout_paths(data, ROOT)
    _assert_no_checkout_paths(data, Path("/src"))
    return data


@pytest.mark.parametrize("surface", ["all", *inventory.SURFACES])
def test_inventory_files_match_stdout(
    app: typer.Typer, catalog: dict[str, Any], surface: str, tmp_path: Path
) -> None:
    out = tmp_path / "inventories" / f"{surface}.json"
    result = runner.invoke(
        app, ["docs", "inventory", "--surface", surface, "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    expected = catalog if surface == "all" else catalog[surface]
    assert (
        out.read_bytes()
        == (
            json.dumps(expected, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
        ).encode()
    )


def _named(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {row["name"]: row for row in rows}


def test_cutler_declarations_and_abi(catalog: dict[str, Any]) -> None:
    headers = _named(catalog["c_headers"])
    assert len(headers) == 15
    for name, header in headers.items():
        assert header["module_name"] == name
        assert header["abstract"]
        if name in {
            "PerfectHashOnlineRawdog.h",
            "PerfectHashOnlineJit.h",
            "PerfectHashWasm.h",
            "PhDict.h",
            "PhString.h",
        }:
            declarations = (ROOT / header["path"]).read_text(encoding="utf-8")
            expected = set(re.findall(r"^(Ph\w+)\(", declarations, re.M))
            expected.discard("PhFoldKey128")
            assert expected == {
                f["name"] for f in header["functions"] if f["kind"] == "function"
            }

    api = _named(headers["PerfectHash.h"]["functions"])
    assert api["PerfectHashBootstrap"]["routine_description"]
    create = api["PERFECT_HASH_TABLE_CREATE"]
    assert create["kind"] == "typedef" and create["return_type"] == "HRESULT"
    assert create["arguments"]["Table"].startswith("Supplies")
    assert create["routine_source"].endswith("PerfectHashTableCreate.c")
    assert create["return_value"]
    assert api["PERFECT_HASH_CONTEXT_TABLE_CREATE"]["routine_source"].endswith(
        "PerfectHashContextTableCreate.c"
    )
    assert c_headers._routines(ROOT)["rtlgeneraterandombytes"][
        "routine_source"
    ].endswith("RtlRandom.c")
    for struct in headers["PerfectHash.h"]["structs"]:
        if struct["name"].endswith("_VTBL"):
            for slot in struct["fields"]:
                assert slot["type"][1:] in api
    build = _named(headers["PhDict.h"]["functions"])["PhDictBuild32"]
    assert build["comment"].startswith("Build copies")
    assert build["parameters"][0] == {
        "name": "Keys",
        "type": "const uint32_t *",
        "sal": ["_In_reads_(Count)"],
    }
    jit = headers["PerfectHashOnlineJit.h"]
    lookup = _named(jit["functions"])["PhOnlineJitLookupExact32"]
    assert lookup["parameters"][-1]["sal"] == ["_Out_writes_opt_(NumberOfKeys)"]
    jit_flags = _named(jit["unions"])
    for group, count in (
        ("CREATE", 17),
        ("COMPILE", 3),
        ("CUDA_SOURCE", 2),
        ("BEST_GRAPH", 4),
        ("CUDA_PTX", 6),
        ("CUDA_BUILD", 2),
        ("CPU_AFFINITY", 3),
    ):
        flags = jit_flags[f"PH_ONLINE_JIT_{group}_FLAGS"]
        bits = [field for field in flags["fields"] if "bit_width" in field]
        assert [field["bit_width"] for field in bits] == [1] * count + [32 - count]
        assert all(field["comment"] for field in bits)
    create_flags = jit_flags["PH_ONLINE_JIT_CREATE_FLAGS"]
    assert _named(create_flags["fields"])["SortKeys"]["bit_width"] == 1
    create_jit = _named(jit["functions"])["PhOnlineJitCreateTable32Ex"]
    assert create_jit["parameters"][4] == {
        "name": "Flags",
        "type": "PCPH_ONLINE_JIT_CREATE_FLAGS",
        "sal": ["_In_opt_"],
    }
    ptx = _named(jit["functions"])["PhOnlineJitGetCudaPtxSupportedFlags"]
    assert ptx["parameters"] == [
        {
            "name": "SupportedFlags",
            "type": "PPH_ONLINE_JIT_CUDA_PTX_FLAGS",
            "sal": ["_Out_"],
        }
    ]
    assert "PH_ONLINE_JIT_HASH_FUNCTION" in _named(jit["enums"])
    assert (
        _named(headers["PhString.hpp"]["classes"])["PhPrefix"]["alias_of"] == "PhString"
    )
    rawdog = headers["PerfectHashOnlineRawdog.h"]
    flags = _named(rawdog["unions"])["PH_ONLINE_RAWDOG_CREATE_FLAGS"]
    rawdog_fields = [field for field in flags["fields"] if "bit_width" in field]
    assert [field["bit_width"] for field in rawdog_fields] == [1] * 7 + [25]
    assert all(field["comment"] for field in rawdog_fields)
    create_rawdog = _named(rawdog["functions"])["PhOnlineRawdogCreateTable32Ex"]
    assert create_rawdog["parameters"][4]["type"] == "PCPH_ONLINE_RAWDOG_CREATE_FLAGS"
    strings = headers["PhString.h"]
    flags = _named(strings["unions"])["PH_STRING_CREATE_FLAGS"]
    fields = _named(flags["fields"])
    assert fields["Aes"]["bit_width"] == 1 and fields["Aes"]["comment"]
    assert fields["Unused"]["bit_width"] == 31 and fields["Unused"]["comment"]
    create_ex = _named(strings["functions"])["PhStringCreateEx"]
    assert create_ex["parameters"][-1] == {
        "name": "Flags",
        "type": "PCPH_STRING_CREATE_FLAGS",
        "sal": ["_In_opt_"],
    }
    cuda = _named(headers["PerfectHashCudaDeviceView.cuh"]["classes"])
    assert "lookup_tile" in _named(cuda["static_mphf_ref"]["methods"])
    runtime = headers["PerfectHashOnlineJitCudaRuntime.cuh"]
    assert {"Launch", "Prepare"} <= _named(runtime["functions"]).keys()
    gf2 = _named(headers["PerfectHashGf2Retrieval.cuh"]["classes"])
    assert "LookupGuarded" in _named(gf2["TABLE"]["methods"])


def test_errors_against_message_compiler(catalog: dict[str, Any]) -> None:
    errors = {i["symbol"]: i for i in catalog["errors"]}
    mc = (ROOT / "src/PerfectHash/PerfectHashErrors.mc").read_text(encoding="utf-8")
    assert set(errors) == set(re.findall(r"^SymbolicName=(PH_[SIE]_\w+)", mc, re.M))
    assert len(errors) == len(catalog["errors"]) >= 466
    assert all(e["message"] and e["facility"] == "ITF" for e in errors.values())
    attempt = errors["PH_E_ONLINE_MAXIMUM_SOLVE_ATTEMPTS_REACHED"]
    assert attempt["hex_value"] == "0xE0040082"
    assert attempt["message_id"] == 0x82
    assert attempt["group"] == "Graph & Solving"
    assert errors["PH_S_CU_KERNEL_RUNTIME_TARGET_REACHED"]["severity"] == "Fail"
    assert errors["PH_I_CUDA_OUT_OF_MEMORY"]["severity"] == "Informational"


def test_flag_aliases_and_reserved_slots(catalog: dict[str, Any]) -> None:
    flags = _named(catalog["flags"])
    assert flags["MinAttempts"]["ordinal"] == 4
    for name in ("MinAttempts", "RngSeed", "FileWorkThreadpoolPriority", "Seeds"):
        assert flags[name]["cli"]
    assert flags["JitMaxIsa"]["declarations"][0]["width"] == 3
    assert flags["JitIndex2"]["cli"]
    assert not flags["PreserveKeyOrder"]["cli"]
    assert set(flags["Compile"]["groups"]) == {
        "CONTEXT_BULK_CREATE_FLAGS",
        "CONTEXT_TABLE_CREATE_FLAGS",
    }
    assert "large pages" in flags["TryLargePagesForKeysData"]["description"]
    assert "PH_MSG_PERFECT_HASH_USAGE_CONTINUED_1" in flags["Jit"]["usage_sources"]
    assert "PH_MSG_PERFECT_HASH_USAGE" in flags["Bipartite"]["usage_sources"]
    assert not any(name.startswith(("Unused", "Reserved")) for name in flags)


def test_programmatic_create_parameters(tmp_path: Path) -> None:
    header = tmp_path / "include/PerfectHash/PerfectHash.h"
    header.parent.mkdir(parents=True)
    header.write_text(
        "#define TABLE_CREATE_PARAMETER_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) "
        "FIRST_ENTRY(JsonOutput) ENTRY(ResultsCallback) LAST_ENTRY(OtherCallback)\n",
        encoding="utf-8",
    )
    source = tmp_path / "src/PerfectHash"
    source.mkdir(parents=True)
    for file in (
        "PerfectHashContext.h",
        "PerfectHashTable.h",
        "PerfectHashKeys.h",
        "PerfectHashErrors.mc",
    ):
        (source / file).touch()
    (source / "ExtractArg.c").write_text(
        "if (IS_EQUAL(JsonOutput)) { SET_PARAM_ID(JsonOutput); }\n"
        "if (IS_EQUAL(ResultsCallback)) { return PH_E_INVALID_COMMANDLINE_ARG; }\n"
        "// IS_EQUAL(OtherCallback)\n",
        encoding="utf-8",
    )
    flags = _named(native.flags(tmp_path))
    assert flags["JsonOutput"]["cli"]
    assert not flags["ResultsCallback"]["cli"]
    assert not flags["OtherCallback"]["cli"]


def test_etw_references(catalog: dict[str, Any]) -> None:
    etw = catalog["etw"]
    assert etw["provider"]["guid"] == "{D0B3028E-70A7-410F-AF7E-4D495B4A3C8B}"
    keywords = _named(etw["keywords"])
    tasks = _named(etw["tasks"])
    assert len(keywords) == 10 and len(tasks) == 12
    assert keywords["GRAPH_HASH"]["mask"] == "0x1"
    templates = {t["tid"]: t["fields"] for t in etw["templates"]}
    assert templates["GraphAddKeysTemplate"][0] == {
        "name": "KeysFileName",
        "inType": "win:UnicodeString",
        "outType": "xs:string",
    }
    assert {e["value"] for e in etw["events"]} == set(range(15))
    for event in etw["events"]:
        assert event["task"] in tasks and event["template"] in templates
        assert set(event["keywords"].split()) <= keywords.keys()
        assert event["message"] and "$(string." not in event["message"]
    assert "EVENT_WRITE_GRAPH_ASSIGN_RESULT" in _named(etw["wrappers"])


def test_binding_contracts(catalog: dict[str, Any]) -> None:
    py = catalog["python"]
    assert py["__all__"] == perfecthash.__all__
    assert {"table", "models", "hash_functions", "advisor", "wasm"} == py[
        "modules"
    ].keys()
    assert "index_many" in _named(_named(py["modules"]["table"])["Table"]["members"])
    create = _named(py["commands"])["ph create"]
    assert "--key-size-bytes" in _named(create["options"])["key_size_bytes"]["flags"]
    assert {"ph docs build", "ph dev cfg-rvas scan", "ph wasm pack"} <= _named(
        py["commands"]
    ).keys()
    wasm = catalog["wasm"]
    assert wasm["c_abi"] == _named(catalog["c_headers"])["PerfectHashWasm.h"]
    assert {"PH_WASM_BUNDLE_HEADER", "PH_WASM_TABLE_DESCRIPTOR"} <= _named(
        wasm["c_abi"]["structs"]
    ).keys()
    engine = _named(wasm["modules"]["perfecthash-wasm.mjs"])
    assert "create" in engine["PerfectHashWasmEngine"]["methods"]
    assert engine["compileRawDogWasmJit"]["kind"] == "reexport"
    assert (
        _named(wasm["modules"]["rawdog-wasm-jit.mjs"])["PH_HASH_IDS"]["kind"] == "const"
    )
    rust = {i["qualified_name"]: i for i in catalog["rust"]}
    assert "sealed" in rust["PerfectHashKey"]["doc"]
    assert not rust["Native"]["exported"]
    assert rust["Error::description"]["exported"]
    assert "borrow" in rust["TableBuilder::compile"]["doc"]
    assert "Table64::index_many" in rust and "Table32::index_many" in rust
    assert rust["PhOnlineJitOpen"]["crate"] == "perfecthash-sys"
    assert "PH_ONLINE_JIT_CONTEXT" in rust["PhOnlineJitOpen"]["signature"]


def test_check_api_enforces_complete_identifiers(
    app: typer.Typer, tmp_path: Path
) -> None:
    args = ["docs", "check-api", "--guide-dir", str(tmp_path)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0 and "Warning" in result.stderr
    for option in ("--strict", "--no-allow-missing-api-dir"):
        assert runner.invoke(app, [*args, option]).exit_code == 1
    api = tmp_path / "api"
    api.mkdir()
    empty = runner.invoke(app, [*args, "--allow-missing-api-dir"])
    assert empty.exit_code == 1
    required = inventory.required_symbols()
    assert "Native" not in required
    assert {
        "PhString",
        "PhDict",
        "PhOnlineRawdogOpen",
        "PhOnlineJitOpen",
        "PhWasmGetAbiVersion",
        "PhPrefixLongest",
        "static_mphf_ref",
        "PLAN",
        "WORKSPACE",
        "VIEW",
        "PhDict::Span",
        "build_table",
        "__version__",
        "Table32::index_many",
        "Context::new",
        "Error",
        "PH_S_GRAPH_SOLVED",
        "PH_E_ONLINE_MAXIMUM_SOLVE_ATTEMPTS_REACHED",
    } <= required
    assert required == set(empty.stderr.splitlines()[1:])
    missing = "PhOnlineJitOpen"
    (api / "index.qmd").write_text(
        "\n".join(sorted(required - {missing}))
        + f"\n{missing}Other <!-- {missing} -->",
        encoding="utf-8",
    )
    assert inventory.check_api_coverage(tmp_path) == [missing]
    (api / "c").mkdir()
    (api / "c" / "jit.qmd").write_text(f"# {missing}\n", encoding="utf-8")
    assert runner.invoke(app, [*args, "--strict"]).exit_code == 0


@pytest.mark.parametrize(
    ("page", "prefix", "body_html"),
    [
        ("index.html", "", '<div class="ph-landing"><p>body</p></div>'),
        ("api/c-online-jit/index.html", "../../", "<p>body</p>"),
        ("developer-guide/tools/index.html", "../../", "<p>body</p>"),
        ("advisor/index.html", "../", '<div class="ph-landing"><p>body</p></div>'),
        ("research/index.html", "../", "<div data-ph-research></div><p>body</p>"),
        (
            "benchmarks/index.html",
            "../",
            "<div data-ph-benchmarks-hub></div><p>body</p>",
        ),
        ("demo/index.html", "../", "<p>body</p>"),
    ],
)
def test_html_depth_source_and_idempotence(
    page: str,
    prefix: str,
    body_html: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(site, "GUIDE_DIR", tmp_path)
    rel = Path(page)
    source = rel.with_suffix(".qmd")
    (tmp_path / source).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / source).write_text("# Example", encoding="utf-8")
    title = (
        '<header id="title-block-header"><h1>Example</h1></header>'
        if prefix and page not in {"research/index.html", "advisor/index.html"}
        else ""
    )
    html = (
        "<head><title>Example \u2013 PerfectHash</title>"
        '<link href="assets/ph-tooltips.css">'
        '<script src="assets/ph-url-state.js"></script></head>'
        f'<main class="content">{title}{body_html}'
        f'<a href="{prefix}user-guide/offline-codegen/index.html#sec">Guide</a>'
        "</main>"
        '<footer class="footer"><div class="nav-footer">'
        '<div class="nav-footer-left">'
        '<p>Copyright (c) 2018-2026 <a href="https://trent.me">Trent Nelson</a>'
        " · Apache-2.0</p></div></div></footer>"
    )
    actual = site._prepare_guide_html(html, rel, "https://example.org/guide/")
    assert site._prepare_guide_html(actual, rel, "https://example.org/guide/") == actual
    site._check_guide_html(actual, rel)
    assert f'src="{prefix}assets/ph-url-state.js"' in actual
    assert f'href="{prefix}assets/ph-tooltips.css"' in actual
    assert f'href="{prefix}user-guide/offline-codegen/#sec"' in actual
    raw = "https://raw.githubusercontent.com/tpn/perfecthash/main/docs/guide/"
    assert f'href="{raw}{source.as_posix()}"' in actual.split("</head>")[0]
    assert 'href="https://example.org/guide/llms-full.txt"' in actual
    assert "ph-agent-source-callout" in actual
    assert f'href="{prefix}llms.txt"' in actual
    if page == "research/index.html":
        assert 'href="catalog.json"' in actual
        assert (
            actual.index("<div data-ph-research>")
            < actual.index("ph-agent-source-callout")
            < actual.index("<p>")
        )
    elif page == "benchmarks/index.html":
        assert 'href="data.json"' in actual
        assert (
            actual.index("<div data-ph-benchmarks-hub>")
            < actual.index("ph-agent-source-callout")
            < actual.index("<p>")
        )
    elif page == "advisor/index.html":
        assert f'href="{prefix}advisor-presets.json"' in actual
        assert (
            actual.index('<div class="ph-landing">')
            < actual.index("ph-agent-source-callout")
            < actual.index("<p>")
        )
    else:
        assert (
            actual.index(title or "<main")
            < actual.index("ph-agent-source-callout")
            < actual.index("<p>")
        )
    with pytest.raises(RuntimeError, match="callout"):
        site._check_guide_html(actual.replace("ph-agent-source-callout", "other"), rel)
    with pytest.raises(RuntimeError, match="alternate"):
        site._check_guide_html(actual.replace(raw, "invalid"), rel)
    with pytest.raises(RuntimeError, match="placeholder index <title>"):
        site._check_guide_html(
            actual.replace("Example \u2013 PerfectHash", "index \u2013 PerfectHash"),
            rel,
        )
    with pytest.raises(RuntimeError, match="duplicated PerfectHash"):
        site._check_guide_html(
            actual.replace(
                "Example \u2013 PerfectHash",
                "Example | PerfectHash \u2013 PerfectHash",
            ),
            rel,
        )
    with pytest.raises(RuntimeError, match=re.escape("https://trent.me")):
        site._check_guide_html(
            actual.replace(
                '<a href="https://trent.me">Trent Nelson</a>', "Trent Nelson"
            ),
            rel,
        )
    (tmp_path / source).unlink()
    with pytest.raises(RuntimeError, match="Quarto source"):
        site._check_guide_html(actual, rel)


def test_redirects_viewer_and_exhibits_unchanged() -> None:
    for page, text in [
        ("pdf-viewer/web/viewer.html", "<head></head>"),
        ("research/exhibits/hash.html", "<head></head>"),
        ("documentation/index.html", '<meta http-equiv="refresh">'),
    ]:
        assert site._prepare_guide_html(text, Path(page), "https://example.org") == text
        site._check_guide_html(text, Path(page))


def test_chapter_discovery_and_glossary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(site, "GUIDE_DIR", tmp_path)
    api = tmp_path / "api"
    api.mkdir()
    for name, content in {
        "a": "# Lookup {#sec-lookup}\n\n[Peer](b.qmd) [Index](../llms.txt)",
        "b": '---\ntitle: "Builder"\n---\n\n# Other',
        "c": "---\npagetitle: 'ABI'\n---\n\nDetails",
        "_include": "# Partial",
    }.items():
        (api / f"{name}.qmd").write_text(content, encoding="utf-8")
    index, full = site._build_llms_txt("https://example.org/docs/")
    for title in ("Lookup", "Builder", "ABI"):
        assert f"[{title}]" in index
    assert "[Partial]" not in index
    assert "[Peer](https://example.org/docs/api/b.html)" in full
    assert "[Index](https://example.org/docs/llms.txt)" in full
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/ph-glossary-tips.js").write_text(
        'globalThis.PERFECTHASH_GLOSSARY_TOOLTIPS = {"new-tip": {}};', encoding="utf-8"
    )
    assert "new-tip" in site._tooltip_keys()
    assert set(RESEARCH_TOOLTIPS) <= site._tooltip_keys()
    (tmp_path / "assets/ph-benchmark.js").write_text(
        'const TERM_TOOLTIPS = {\n    "oracle-parity": {}\n  };', encoding="utf-8"
    )
    assert "oracle-parity" in site._tooltip_keys(benchmark=True)
    assert "oracle-parity" not in site._tooltip_keys()


def test_standalone_research_archive_without_third_party_deps(
    tmp_path: Path,
) -> None:
    source = tmp_path / "site"
    (source / "research/papers").mkdir(parents=True)
    (source / "index.html").write_text("page", encoding="utf-8")
    (source / "research/papers/a.pdf").write_bytes(b"%PDF-")
    archive = tmp_path / "archive"
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(ROOT / "python/perfecthash/docs/stage_research_assets.py"),
            "--split-archive",
            str(source),
            str(archive),
        ],
        check=True,
        cwd=tmp_path,
    )
    assert (archive / "index.html").is_file()
    assert not (archive / "research/papers/a.pdf").exists()
    manifest = json.loads(
        (archive / "research-assets.json").read_text(encoding="utf-8")
    )
    assert set(manifest["files"]) == {"research/papers/a.pdf"}

    archive_mod = tmp_path / "archive-mod"
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import runpy, sys; "
                "sys.modules['pydantic'] = None; "
                "sys.modules['typer'] = None; "
                "mod = 'perfecthash.docs.stage_research_assets'; "
                "sys.argv = [mod, *sys.argv[1:]]; "
                "runpy.run_module(mod, run_name='__main__')"
            ),
            "--split-archive",
            str(source),
            str(archive_mod),
        ],
        check=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "python")},
    )
    assert (
        json.loads((archive_mod / "research-assets.json").read_text(encoding="utf-8"))
        == manifest
    )


def test_resolve_repo_root_from_wheel_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from perfecthash import _repo

    fake_wheel_file = (
        tmp_path
        / "venv"
        / "lib"
        / "python3.13"
        / "site-packages"
        / "perfecthash"
        / "_repo.py"
    )
    fake_wheel_file.parent.mkdir(parents=True)
    fake_wheel_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(_repo, "__file__", str(fake_wheel_file))
    monkeypatch.delenv("PERFECTHASH_REPO_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["pytest", "-q", str(ROOT / "python" / "tests")])
    assert _repo.resolve_repo_root() == ROOT
    monkeypatch.setattr(sys, "argv", ["ph", "docs", "inventory"])
    assert _repo.resolve_repo_root(ROOT / "docs" / "guide") == ROOT
    monkeypatch.setenv("PERFECTHASH_REPO_ROOT", str(ROOT))
    assert _repo.resolve_repo_root() == ROOT


def test_generated_diagrams_in_sync_and_mermaid_free() -> None:
    from perfecthash.docs import diagrams

    rendered = diagrams.render_all_diagrams()
    diagrams_dir = ROOT / "docs" / "guide" / "assets" / "diagrams"
    assert set(rendered) == set(diagrams.DIAGRAM_LLM_SUMMARIES)
    for name, expected in rendered.items():
        path = diagrams_dir / name
        assert path.is_file(), f"Missing diagram partial {name}; run `ph docs sync`"
        assert (
            path.read_text(encoding="utf-8") == expected
        ), f"{name} is out of sync; run `ph docs sync`"

    for qmd in (ROOT / "docs" / "guide").rglob("*.qmd"):
        text = qmd.read_text(encoding="utf-8")
        assert "```{mermaid}" not in text, f"Raw Mermaid block found in {qmd}"


def test_quarto_navbar_search_configuration_and_site_validator(
    tmp_path: Path,
) -> None:
    quarto_text = (ROOT / "docs" / "guide" / "_quarto.yml").read_text(encoding="utf-8")
    search_block = re.search(
        r"^  search:\n((?:    .+\n)+)", quarto_text, flags=re.MULTILINE
    )
    assert search_block is not None, "Missing website.search block in _quarto.yml"
    search_kv = dict(
        re.findall(r"^    ([\w-]+):\s*(.+?)\s*$", search_block[1], flags=re.MULTILINE)
    )
    assert search_kv["location"] == "navbar"
    assert search_kv["type"] == "textbox"
    assert search_kv["copy-button"] == "true"
    assert search_kv["show-item-context"] == "true"

    lang_block = re.search(
        r"^language:\n((?:  .+\n)+)", quarto_text, flags=re.MULTILINE
    )
    assert lang_block is not None, "Missing language block in _quarto.yml"
    placeholder_match = re.search(
        r'^  search-text-placeholder:\s*"([^"]+)"\s*$',
        lang_block[1],
        flags=re.MULTILINE,
    )
    assert placeholder_match is not None
    placeholder = placeholder_match[1]
    assert placeholder.strip()

    page = tmp_path / "index.html"
    opts = {
        "location": "navbar",
        "type": "textbox",
        "copy-button": True,
        "show-item-context": True,
        "language": {"search-text-placeholder": placeholder},
    }
    page.write_text(
        '<div id="quarto-search"></div>'
        f'<script id="quarto-search-options" type="application/json">'
        f"{json.dumps(opts)}</script>",
        encoding="utf-8",
    )
    (tmp_path / "search.json").write_text(
        json.dumps([{"href": "./#intro", "title": "Home", "text": "Body"}]),
        encoding="utf-8",
    )
    site._check_search_index_and_widget(tmp_path, [page], {"./"})

    with pytest.raises(RuntimeError, match="missing rendered guide chapters"):
        site._check_search_index_and_widget(tmp_path, [page], {"./", "faqs/"})

    (tmp_path / "search.json").write_text(
        json.dumps([{"href": "index.html#intro", "title": "Home", "text": "Body"}]),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=r"uncleaned index\.html"):
        site._check_search_index_and_widget(tmp_path, [page], {"index.html"})

    (tmp_path / "search.json").write_text(
        json.dumps([{"href": "./#intro", "title": "Home", "text": "Body"}]),
        encoding="utf-8",
    )

    overlay_opts = {**opts, "type": "overlay"}
    page.write_text(
        '<div id="quarto-search"></div>'
        f'<script id="quarto-search-options" type="application/json">'
        f"{json.dumps(overlay_opts)}</script>",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="type='textbox'"):
        site._check_search_index_and_widget(tmp_path, [page], {"./"})

    empty_ph_opts = {**opts, "language": {"search-text-placeholder": "   "}}
    page.write_text(
        '<div id="quarto-search"></div>'
        f'<script id="quarto-search-options" type="application/json">'
        f"{json.dumps(empty_ph_opts)}</script>",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="empty search-text-placeholder"):
        site._check_search_index_and_widget(tmp_path, [page], {"./"})


def test_live_demo_navbar_route() -> None:
    guide_dir = ROOT / "docs" / "guide"
    assert (guide_dir / "demo" / "index.qmd").is_file()
    assert not (guide_dir / "benchmark").exists()
    assert (guide_dir / "benchmarks" / "index.qmd").is_file()

    quarto_text = (guide_dir / "_quarto.yml").read_text(encoding="utf-8")
    left_match = re.search(
        r"^    left:\n((?:      .+\n|        .+\n)+)",
        quarto_text,
        flags=re.MULTILINE,
    )
    right_match = re.search(
        r"^    right:\n((?:      .+\n|        .+\n)+)",
        quarto_text,
        flags=re.MULTILINE,
    )
    footer_match = re.search(
        r"^  page-footer:\n(?:    .+\n)+    right:\n((?:      .+\n|        .+\n)+)",
        quarto_text,
        flags=re.MULTILINE,
    )
    assert (
        left_match is not None and right_match is not None and footer_match is not None
    )
    assert "benchmark/index.qmd" not in left_match[1]
    assert 'text: "Benchmark"' not in left_match[1]
    assert 'text: "Live Demo"' in right_match[1]
    assert "href: demo/index.qmd" in right_match[1]
    assert right_match[1].index('text: "Live Demo"') < right_match[1].index(
        'text: "CLI Builder"'
    )
    assert 'text: "Live Demo"' in footer_match[1]
    assert "href: demo/index.qmd" in footer_match[1]
    assert (
        'left: "Copyright (c) 2018-2026 [Trent Nelson](https://trent.me) · Apache-2.0"'
        in quarto_text
    )

    # Every public guide chapter must declare an explicit human-friendly
    # title/pagetitle so directory-style index.qmd pages never render a
    # placeholder "index" browser tab title.
    for qmd in sorted(guide_dir.rglob("*.qmd")):
        rel_qmd = qmd.relative_to(guide_dir)
        if any(part.startswith((".", "_")) for part in rel_qmd.parts):
            continue
        text = qmd.read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"{rel_qmd} is missing YAML front matter"
        fm = text[4:].partition("\n---")[0]
        assert re.search(
            r"^(?:title|pagetitle):\s*\S+", fm, re.MULTILINE
        ), f"{rel_qmd} must define title or pagetitle in YAML front matter"

    sample_page = (
        '<head></head><header id="quarto-header"><nav class="navbar">'
        '<a class="nav-link" href="index.html">Home</a>'
        '<a class="nav-link" href="index.html#top">Top</a>'
        '<a class="nav-link" href="fooindex.html">Other</a>'
        '<a class="nav-link" href="./demo/index.html">Live Demo</a>'
        '</nav></header><main><div class="ph-landing"><p>body</p></div></main>'
        '<footer><a class="nav-link" href="./demo/index.html">Live Demo</a></footer>'
    )
    prepared = site._prepare_guide_html(
        sample_page, Path("index.html"), "https://example.org"
    )
    assert (
        site._prepare_guide_html(prepared, Path("index.html"), "https://example.org")
        == prepared
    )
    assert 'class="nav-link ph-nav-live-demo"' in prepared
    assert 'href="./"' in prepared
    assert 'href="./#top"' in prepared
    assert 'href="fooindex.html"' in prepared
    assert 'href="./demo/"' in prepared
    assert 'href="index.html"' not in prepared
    assert prepared.count("ph-nav-live-demo") == 1

    for self_href in ("../demo/index.html", "./index.html", "./"):
        demo_self_page = (
            '<head></head><header id="quarto-header"><nav class="navbar">'
            '<a class="nav-link" href="../index.html">'
            '<span class="menu-text">PerfectHash</span></a>'
            f'<a class="nav-link active" href="{self_href}" aria-current="page">'
            '<span class="menu-text">Live Demo</span></a>'
            "</nav></header><main>"
            '<header id="title-block-header"><h1>Live Demo</h1></header><p>body</p>'
            "</main>"
        )
        demo_prepared = site._prepare_guide_html(
            demo_self_page, Path("demo/index.html"), "https://example.org"
        )
        assert (
            site._prepare_guide_html(
                demo_prepared, Path("demo/index.html"), "https://example.org"
            )
            == demo_prepared
        )
        assert 'class="nav-link active ph-nav-live-demo"' in demo_prepared
        assert demo_prepared.count("ph-nav-live-demo") == 1


def test_rebuild_public_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from perfecthash.docs import build_benchmarks_data as builder
    from perfecthash.docs import build_research_catalog as research

    # Start without either set of generated outputs or a companion checkout.
    sources = (
        builder.BENCHMARKS_DATA_JSON_PATH,
        builder.BENCHMARKS_DATA_JS_PATH,
        builder.CATALOG_JSON_PATH,
        research.ASSETS_DIR / "research-data.js",
    )
    for manifest in ("papers.json", "exhibits.json"):
        shutil.copyfile(research.RESEARCH_DIR / manifest, tmp_path / manifest)
    monkeypatch.setattr(research, "RESEARCH_DIR", tmp_path)
    monkeypatch.setattr(research, "ASSETS_DIR", tmp_path)
    monkeypatch.setattr(builder, "DEFAULT_BENCHMARKS_REPO", tmp_path / "missing")
    monkeypatch.setattr(
        builder, "BENCHMARKS_DATA_JSON_PATH", tmp_path / sources[0].name
    )
    monkeypatch.setattr(builder, "BENCHMARKS_DATA_JS_PATH", tmp_path / sources[1].name)
    monkeypatch.setattr(builder, "CATALOG_JSON_PATH", tmp_path / sources[2].name)
    builder.sync_benchmarks_from_repo()
    for source in sources:
        assert (tmp_path / source.name).read_text(encoding="utf-8") == source.read_text(
            encoding="utf-8"
        )


def test_fleet_receipts_and_public_snapshots() -> None:
    from perfecthash.docs import build_benchmarks_data as builder
    from perfecthash.docs.fleet import (
        FORBIDDEN_CATALOG_TERMS,
        RECEIPTS,
        gpu_receipts,
        sota_receipts,
    )
    from perfecthash.docs.hardware_catalog import GPU_NAME_TO_ID, GPU_PROFILES

    data = json.loads(builder.BENCHMARKS_DATA_JSON_PATH.read_text(encoding="utf-8"))
    catalog = json.loads(builder.CATALOG_JSON_PATH.read_text(encoding="utf-8"))
    assert data["sota_matrix"] == catalog["sota_matrix"]
    assert len(data["sota_matrix"]) == data["meta"]["sota_rows"] == 1554
    aliases = {
        (card["kind"], alias.casefold()): card["id"]
        for card in data["hardware_catalog"].values()
        for alias in card["aliases"]
    }
    for row in data["sota_matrix"]:
        kind = "gpu" if row["category_id"] == "gpu_50m_and_probe" else "cpu"
        assert (
            aliases[kind, row["machine_id"].casefold()]
            == aliases[kind, row["hardware"].casefold()]
        )
    assert len(sota_receipts()) == 13
    machines = {item["hw_id"]: item for item in gpu_receipts()}
    assert set(machines) == {*GPU_PROFILES, "nvidia-gb300-workstation"}
    assert len(GPU_PROFILES) == data["meta"]["gpu_count"] == 15
    fleet = data["gpu"]["fleet"]
    assert len(fleet) == len(machines) == 16
    digests = {
        1_000_000: "279d5f7d7120a2c7",
        10_000_000: "4769771e7d9b3986",
        50_000_000: "cf0bc92804dc2925",
    }
    pilots = data["gpu"]["pilot_fleet"]
    assert len(pilots) == 48
    for machine in fleet:
        mid = machine["hw_id"]
        profile = machine["profile_id"]
        assert profile == GPU_NAME_TO_ID[mid] == GPU_NAME_TO_ID[machine["gpu_name"]]
        assert all(machine[k] == v for k, v in machines[mid].items())
        measured = {r["n_keys"]: r for r in pilots if r["machine_id"] == mid}
        assert measured.keys() == digests.keys()
        for source in machine["pilot_mphf"]:
            row = measured[source["n_keys"]]
            assert row["digest_fnv1a"] == digests[source["n_keys"]]
            assert row["hw_id"] == profile
            assert all(row[k] == v for k, v in source.items())
            assert row["build_ms"] > 0 and row["probe_gprobes_s"] > 0
        assert len(machine["link64"]) == 6
        assert len(machine["algebraic_opph"]) == 15
        runtime = machine["runtime_lookups"]
        assert runtime["star_join_100_direct_x"] > 0
        assert runtime["star_join_100_staged_x"] == runtime["star_join_vs_pipeline_x"]
    assert machines["nvidia-v100"]["pilot_persist_keys"][0]["speedup_x"] is None

    # Check both representations, including source receipts outside the site.
    for path in [
        *RECEIPTS.rglob("*.json"),
        builder.BENCHMARKS_DATA_JS_PATH,
        builder.BENCHMARKS_DATA_JSON_PATH,
        builder.CATALOG_JSON_PATH,
        ROOT / "docs/guide/assets/research-data.js",
    ]:
        text = path.read_text(encoding="utf-8")
        assert not FORBIDDEN_CATALOG_TERMS.search(text), path.name
        assert not re.search(
            r"/(?:home|mnt)/|[A-Za-z]:[\\/]+Users[\\/]+|"
            r"\b(?:hostname|gpu_uuid|provenance_private|ssh_target)\b",
            text,
            re.I,
        ), path.name


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required")
def test_benchmark_tabs_render_fleet_and_hardware_links() -> None:
    # Mount the actual browser entry point with the committed JS payload.
    script = r"""
const assert = require("node:assert/strict");
const root = {querySelectorAll: () => [], querySelector: () => null};
const window = global.window = {location: {}, addEventListener() {}};
global.MutationObserver = class { observe() {} };
global.document = {
  body: {classList: {contains: () => false}},
  documentElement: {getAttribute: () => null},
  querySelector: s => s === "[data-ph-benchmarks-hub]" ? root : null,
  addEventListener: (_, fn) => { global.mount = fn; },
};
require("./benchmarks-data.js");
require("./ph-benchmarks.js");
const data = global.PERFECTHASH_BENCHMARKS_DATA;
const cards = data.hardware_catalog;
const fleet = data.gpu.fleet;
for (const tab of ["usecases", "use-cases"]) {
  window.location.hash = "#tab=" + tab;
  mount();
  assert.match(root.innerHTML, /RtlLookupFunctionEntry/);
}
for (const tab of ["solving", "gpu", "sota", "sota&cat=gpu_50m_and_probe"]) {
  window.location.hash = "#tab=" + tab;
  mount();
  const html = root.innerHTML;
  assert.match(html, /<svg class="phb-svg"/);
  assert.doesNotMatch(html, /NaN|undefined|Infinity/);
  const links = new Set([...html.matchAll(/data-hw-jump="([^"]+)"/g)].map(m=>m[1]));
  for (const id of links) assert(cards[id]?.cache_spec, id);
  assert(links.size >= 15, tab);
  if (tab !== "sota") for (const g of fleet) assert(links.has(g.profile_id));
  if (tab === "gpu") {
    assert.match(html, /data-gpu-metric="build_ms"/);
    assert(html.includes("GPU Fleet Summary (Peak per GPU)"));
    const table = html.split('data-table="gpu_fleet"')[1].split("</table>")[0];
    const rows = [...table.matchAll(/<tr data-hw-id="([^"]+)"[^>]*>(.*?)<\/tr>/gs)];
    assert.equal(rows.length, 15);
    assert.equal(new Set(rows.map(m => m[1])).size, 15);
    assert.equal(new Set(rows.map(m => cards[m[1]].short_name)).size, 15);
    assert.equal(data.gpu.pilot_fleet.length, 48);
    for (const [, id, row] of rows) {
      assert(row.includes(`>${cards[id].short_name}</button>`));
      const samples = data.gpu.pilot_fleet.filter(r => r.hw_id === id);
      const peaks = [...row.matchAll(/>([\d.]+)<\/span>\s*<span[^>]*>at (\d+)M/g)];
      assert.equal(peaks.length, 2);
      for (const [i, key] of ["build_mkeys_s", "probe_gprobes_s"].entries()) {
        const best = Math.max(...samples.map(r => r[key]));
        assert.equal(Number(peaks[i][1]), best);
        const size = Number(peaks[i][2]) * 1e6;
        assert(samples.some(r => r[key] === best && r.n_keys === size));
      }
    }
  }
  if (tab === "solving") {
    assert.match(html, /data-fleet="buildPath"/);
    const locality = html.split('data-table="locality"')[1].split("</table>")[0];
    assert.equal((locality.match(/<tr data-hw-id=/g) || []).length, fleet.length);
    assert.equal((locality.match(/Registered staging/g) || []).length, 2);
  }
  if (tab.startsWith("sota")) assert.match(html, /data-sota-machine/);
}
"""
    subprocess.run(
        ["node", "-"],
        input=script,
        text=True,
        check=True,
        cwd=ROOT / "docs/guide/assets",
    )


def test_benchmarks_data_snapshot_and_search_entries() -> None:
    from perfecthash.docs import build_benchmarks_data

    raw_text = build_benchmarks_data.BENCHMARKS_DATA_JSON_PATH.read_text(
        encoding="utf-8"
    )
    assert "paper1" not in raw_text.lower()
    assert "paper2" not in raw_text.lower()
    assert "paper 1" not in raw_text.lower()
    assert "paper 2" not in raw_text.lower()

    data = json.loads(raw_text)
    assert data["schema_version"] == "2.0"
    assert len(data["leaderboard"]) >= 26
    lb_slugs = {r["platform_slug"] for r in data["leaderboard"]}
    assert {
        "amd-ryzen-9-7950x3d-freq",
        "amd-ryzen-9-7950x3d-vcache",
    } <= lb_slugs
    assert {
        "RTX 5090",
        "RTX 5070",
        "RTX A2000 Laptop",
        "RTX N1X",
    } <= {r["gpu"] for r in data["gpu"]["pilot_fleet"]}
    assert len(data["solving"]["b300_multigpu_chm02"]) == 4
    assert len(data["boundaries"]) >= 7
    hw_cat = data["hardware_catalog"]
    assert len(hw_cat) >= 30
    assert {
        "amd-ryzen-9-7950x3d",
        "amd-ryzen-9-7950x3d-freq",
        "amd-ryzen-9-7950x3d-vcache",
        "arm-cortex-x925-n1x",
        "intel-core-i9-11950h",
        "nvidia-rtx-5090",
        "nvidia-rtx-5070",
        "nvidia-rtx-a2000-laptop",
        "nvidia-n1x-gpu",
    } <= set(hw_cat)
    assert hw_cat["amd-ryzen-9-7950x3d"]["best_ns"] is None
    assert hw_cat["amd-ryzen-9-7950x3d-freq"]["best_ns"] is not None
    assert hw_cat["amd-ryzen-9-7950x3d-vcache"]["best_ns"] is not None
    assert "DDR5-6000" in hw_cat["amd-ryzen-9-7950x3d-freq"]["observed_memory"]
    assert "DDR5-6000" in hw_cat["amd-ryzen-9-7950x3d-vcache"]["observed_memory"]
    assert any(h["kind"] == "cpu" and h.get("release_year") for h in hw_cat.values())
    assert any(h["kind"] == "gpu" and h.get("msrp_usd") for h in hw_cat.values())
    cases = {u["id"]: u for u in data["use_cases"]}
    assert len(cases) == len(data["use_cases"]) == data["meta"]["usecase_count"] == 15
    assert (
        cases["windows-unwind-and-unreal-dlls"]["competitor"]
        == "RtlLookupFunctionEntry"
    )
    verdicts = {u["verdict"] for u in data["use_cases"]}
    assert verdicts == {"perfecthash-wins", "crossover", "competitor-wins"}

    entries = build_benchmarks_data.build_benchmarks_search_entries()
    assert len(entries) >= 8
    assert all(e["href"].startswith("benchmarks/") for e in entries)
    md = build_benchmarks_data.render_benchmarks_markdown_for_llms()
    assert "Top CPU 31K Lookup Leaderboard" in md
    assert "Competitor Wins" in md

    # Every SOTA category machine filter must match >=1 sota_matrix row by machine_id
    for cat in data["sota_explorer"]["categories"]:
        cat_rows = [r for r in data["sota_matrix"] if r["category_id"] == cat["id"]]
        assert cat_rows
        for mach in cat.get("machines", []):
            matched = [r for r in cat_rows if r.get("machine_id") == mach["id"]]
            assert matched, f"No sota_matrix rows for {cat['id']}:{mach['id']}"

    # Tier pilot_31k_ns and rawdog_scalar_ns must stay consistent across tabs
    lb_pilot = {
        (r["platform_slug"], r["os"]): r["pilot_31k_ns"]
        for r in data["leaderboard"]
        if r.get("pilot_31k_ns") is not None
    }
    width_x1 = {
        (w["hw_id"], w["os"]): w["rawdog_x1_ns"]
        for w in data["simd_vector"]["width_scaling"]
        if w.get("rawdog_x1_ns") is not None
    }
    for t in data["scalar_jit"]["tiers"]:
        key = (t["platform_slug"], t["os"])
        if key in lb_pilot and t.get("pilot_31k_ns") is not None:
            assert t["pilot_31k_ns"] == lb_pilot[key], (
                f"Inconsistent pilot_31k_ns for {key}: "
                f"{t['pilot_31k_ns']} vs {lb_pilot[key]}"
            )
        if key in width_x1 and t.get("rawdog_scalar_ns") is not None:
            assert t["rawdog_scalar_ns"] == width_x1[key], (
                f"Inconsistent rawdog_scalar_ns for {key}: "
                f"{t['rawdog_scalar_ns']} vs {width_x1[key]}"
            )

    # llms.txt intro must reflect snapshot platform & GPU counts
    llms_idx, _ = site._build_llms_txt("https://example.org")
    assert f"({data['meta']['platform_count']} platforms)" in llms_idx
    assert f"{data['meta']['gpu_count']}-GPU CUDA CompactPilot" in llms_idx

    # Node behavioral check (passed via stdin to avoid Windows 32K CLI limit)
    node = shutil.which("node")
    if node:
        js_src = (ROOT / "docs/guide/assets/ph-benchmarks.js").read_text(
            encoding="utf-8"
        )
        body_match = re.search(
            r"\(function \(\) \{\s*\"use strict\";([\s\S]*?)"
            r"document\.addEventListener\(",
            js_src,
        )
        assert body_match is not None
        script = (
            f"const hw = {json.dumps(hw_cat)};\n"
            f"{body_match[1]}\n"
            "for (const card of Object.values(hw)) {\n"
            "  for (const name of card.aliases) {\n"
            "    if (resolveSotaHwId(name, hw, card.kind) !== card.id)\n"
            "      throw new Error(name);\n"
            "  }\n"
            "}\n"
            "const barExplicit = renderHorizontalBarChart([\n"
            "  { label: 'RTX 5090', hwId: 'nvidia-rtx-5090',\n"
            "    value: 512.4, valueLabel: '512 Mkeys/s' }\n"
            "], { width: 820, padL: 150 });\n"
            "const barLong = renderHorizontalBarChart([\n"
            "  { label: 'NVIDIA Grace V2 (Linux \\u00b7 NEON)',\n"
            "    hwId: 'nvidia-grace-neoverse-v2',\n"
            "    value: 7.72, valueLabel: '7.72 Gk/s' }\n"
            "], { width: 860 });\n"
            "const grouped = renderGroupedBarChart([\n"
            "  { label: 'Cortex-X925 (GB10)',\n"
            "    subLabel: 'Linux \\u00b7 ARM64',\n"
            "    hwId: 'arm-cortex-x925-gb10',\n"
            "    values: { x1: 0.56, x4: 0.5 } }\n"
            "], [\n"
            "  { key: 'x1', label: 'x1', color: '#888' },\n"
            "  { key: 'x4', label: 'x4', color: '#0bf' }\n"
            "], { width: 900 });\n"
            "const scatter = renderScatterChart([\n"
            "  { x: 2.68, y: 12.0, color: '#0bf',\n"
            "    annotate: 'CompactPilot (AMD Zen 4)',\n"
            "    hwId: 'amd-threadripper-pro-7975wx' },\n"
            "  { x: 2.68, y: 12.1, color: '#0bf',\n"
            "    annotate: 'CompactPilot (Cortex-X925)',\n"
            "    hwId: 'arm-cortex-x925-gb10' },\n"
            "  { x: 2.68, y: 12.2, color: '#0bf',\n"
            "    annotate: 'CompactPilot (Xeon 8570)',\n"
            "    hwId: 'intel-xeon-platinum-8570' }\n"
            "], { width: 780, height: 265 });\n"
            'const reY = /class="phb-svg-label phb-svg-hw-label"'
            '[^>]*y="([0-9.]+)"/g;\n'
            "const ys = [...scatter.matchAll(reY)].map(m => Number(m[1]));\n"
            'const reBar = /class="phb-bar" x="([0-9.]+)"/;\n'
            "const out = {\n"
            "  n1xCpu: resolveSotaHwId('RTX N1X', hw, 'cpu'),\n"
            "  n1xGpu: resolveSotaHwId('RTX N1X', hw, 'gpu'),\n"
            "  gb10Cpu: resolveSotaHwId('Cortex-X925 (GB10)', hw, 'cpu'),\n"
            "  gb10Gpu: resolveSotaHwId('GB10', hw, 'gpu'),\n"
            "  m1: resolveSotaHwId('Apple M1', hw, 'cpu'),\n"
            "  m1FalsePos: resolveSotaHwId('system10', hw, 'cpu'),\n"
            "  orinGpu: resolveSotaHwId('Jetson Orin', hw, 'gpu'),\n"
            "  orinCpu: resolveSotaHwId('Jetson Orin', hw, 'cpu'),\n"
            "  x3dSota: resolveSotaHwId('amd-ryzen-9-7950x3d', hw, 'cpu'),\n"
            "  x3dVCache: resolveSotaHwId('7950X3D (V-Cache)', hw, 'cpu'),\n"
            "  x3dFreq: resolveSotaHwId('7950X3D (Freq)', hw, 'cpu'),\n"
            "  explicitPadX: Number((barExplicit.match(reBar) || [])[1]),\n"
            "  longPadX: Number((barLong.match(reBar) || [])[1]),\n"
            "  hasBarHwJump: barExplicit.includes(\n"
            "    'data-hw-jump=\"nvidia-rtx-5090\"'),\n"
            "  hasGroupHwJump: grouped.includes(\n"
            "    'data-hw-jump=\"arm-cortex-x925-gb10\"'),\n"
            "  scatterYs: ys,\n"
            "};\n"
            "process.stdout.write(JSON.stringify(out));"
        )
        proc = subprocess.run(
            [node, "-"],
            input=script,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        res = json.loads(proc.stdout)
        assert res["n1xCpu"] == "arm-cortex-x925-n1x"
        assert res["n1xGpu"] == "nvidia-n1x-gpu"
        assert res["gb10Cpu"] == "arm-cortex-x925-gb10"
        assert res["gb10Gpu"] == "nvidia-gb10"
        assert res["m1"] == "apple-m1"
        assert res["m1FalsePos"] == ""
        assert res["orinGpu"] == "nvidia-jetson-orin"
        assert res["orinCpu"] == "arm-cortex-a78ae-orin"
        assert res["x3dSota"] == "amd-ryzen-9-7950x3d"
        assert res["x3dVCache"] == "amd-ryzen-9-7950x3d-vcache"
        assert res["x3dFreq"] == "amd-ryzen-9-7950x3d-freq"
        assert res["explicitPadX"] == 150
        assert res["longPadX"] >= 205
        assert res["hasBarHwJump"] is True
        assert res["hasGroupHwJump"] is True
        assert len(res["scatterYs"]) == 3
        ys_sorted = sorted(res["scatterYs"])
        assert min(ys_sorted[1] - ys_sorted[0], ys_sorted[2] - ys_sorted[1]) >= 10.0


def test_extract_cpu_run_breakdowns_memory_precedence(tmp_path: Path) -> None:
    from perfecthash.docs import build_benchmarks_data

    cases = [
        (
            "run-summary",
            {"memory_configured_speed_mts": 4800, "memory_type": "DDR5"},
            {"memory_summary": "64 GiB DDR5-6000"},
            "64 GiB DDR5-6000",
        ),
        (
            "run-nested",
            {"memory": {"type": "LPDDR5X", "configured_speed_mts": 8533}},
            {},
            "LPDDR5X 8533 MT/s",
        ),
        (
            "run-flat",
            {"memory_type": "DDR5", "memory_configured_speed_mts": 6000},
            {},
            "DDR5 6000 MT/s",
        ),
    ]
    leaderboard: list[dict[str, object]] = []
    for rel, hw_payload, extra_lb, _ in cases:
        run_dir = tmp_path / rel
        run_dir.mkdir(parents=True)
        (run_dir / "hardware.json").write_text(
            json.dumps(hw_payload),
            encoding="utf-8",
        )
        leaderboard.append(
            {
                "rel_path": rel,
                "platform_slug": f"slug-{rel}",
                "cpu_model": f"CPU {rel}",
                "os": "Linux",
                "arch": "x86_64",
                "best_ns": 0.5,
                "best_gkeys_s": 2.0,
                **extra_lb,
            }
        )

    enriched, _, _, _ = build_benchmarks_data._extract_cpu_run_breakdowns(
        tmp_path,
        leaderboard,
        None,
    )
    assert [row["memory_summary"] for row in enriched] == [c[3] for c in cases]
