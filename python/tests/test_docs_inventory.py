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
from typer.testing import CliRunner

import perfecthash
from perfecthash.cli import app
from perfecthash.docs import inventory, site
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
def catalog() -> dict[str, Any]:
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
    catalog: dict[str, Any], surface: str, tmp_path: Path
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
    assert "PH_ONLINE_JIT_CREATE_FLAG_SORT_KEYS" in _named(jit["macros"])
    assert "PH_ONLINE_JIT_HASH_FUNCTION" in _named(jit["enums"])
    assert (
        _named(headers["PhString.hpp"]["classes"])["PhPrefix"]["alias_of"] == "PhString"
    )
    strings = headers["PhString.h"]
    assert "PH_STRING_CREATE_FLAG_AES" in _named(strings["macros"])
    create_ex = _named(strings["functions"])["PhStringCreateEx"]
    assert create_ex["parameters"][-1] == {
        "name": "Flags",
        "type": "uint32_t",
        "sal": ["_In_"],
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
    assert flags["JitMaxIsa"]["declarations"][0]["width"] == 3
    assert flags["JitIndex2"]["cli"]
    assert not flags["PreserveKeyOrder"]["cli"]
    assert set(flags["Compile"]["groups"]) == {
        "CONTEXT_BULK_CREATE_FLAGS",
        "CONTEXT_TABLE_CREATE_FLAGS",
    }
    assert "large pages" in flags["TryLargePagesForKeysData"]["description"]
    assert "USAGE.txt" in flags["Jit"]["usage_sources"]
    assert "PH_MSG_PERFECT_HASH_USAGE_CONTINUED_1" in flags["Jit"]["usage_sources"]
    assert "PH_MSG_PERFECT_HASH_USAGE" in flags["Bipartite"]["usage_sources"]
    assert not any(name.startswith(("Unused", "Reserved")) for name in flags)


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


def test_check_api_enforces_complete_identifiers(tmp_path: Path) -> None:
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
        ("api/c-online-jit.html", "../", "<p>body</p>"),
        ("dev/tools/index.html", "../../", "<p>body</p>"),
        ("advisor.html", "", '<div class="ph-landing"><p>body</p></div>'),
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
        if prefix and page != "research/index.html"
        else ""
    )
    html = (
        '<head><link href="assets/ph-tooltips.css">'
        '<script src="assets/ph-url-state.js"></script></head>'
        f'<main class="content">{title}{body_html}</main>'
    )
    actual = site._prepare_guide_html(html, rel, "https://example.org/guide/")
    assert site._prepare_guide_html(actual, rel, "https://example.org/guide/") == actual
    site._check_guide_html(actual, rel)
    assert f'src="{prefix}assets/ph-url-state.js"' in actual
    assert f'href="{prefix}assets/ph-tooltips.css"' in actual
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
    elif page == "advisor.html":
        assert 'href="advisor-presets.json"' in actual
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
        "a": "# Lookup {#sec-lookup}\n\n[Peer](b.qmd)",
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
        json.dumps([{"href": "index.html#intro", "title": "Home", "text": "Body"}]),
        encoding="utf-8",
    )
    site._check_search_index_and_widget(tmp_path, [page], {"index.html"})

    with pytest.raises(RuntimeError, match="missing rendered guide chapters"):
        site._check_search_index_and_widget(
            tmp_path, [page], {"index.html", "faqs.html"}
        )

    overlay_opts = {**opts, "type": "overlay"}
    page.write_text(
        '<div id="quarto-search"></div>'
        f'<script id="quarto-search-options" type="application/json">'
        f"{json.dumps(overlay_opts)}</script>",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="type='textbox'"):
        site._check_search_index_and_widget(tmp_path, [page], {"index.html"})

    empty_ph_opts = {**opts, "language": {"search-text-placeholder": "   "}}
    page.write_text(
        '<div id="quarto-search"></div>'
        f'<script id="quarto-search-options" type="application/json">'
        f"{json.dumps(empty_ph_opts)}</script>",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="empty search-text-placeholder"):
        site._check_search_index_and_widget(tmp_path, [page], {"index.html"})


def test_live_demo_navbar_route_and_legacy_benchmark_redirects(
    tmp_path: Path,
) -> None:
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

    for rel_path, target in [
        ("demo.html", "demo/"),
        ("benchmark.html", "demo/"),
        ("benchmark/index.html", "../demo/"),
    ]:
        stub_path = tmp_path / rel_path
        site._write_redirect_stub(stub_path, target, "Live Demo")
        stub_text = stub_path.read_text(encoding="utf-8")
        assert "site-analytics.js" not in stub_text
        assert f'url={target}"' in stub_text
        assert (
            site._prepare_guide_html(stub_text, Path(rel_path), "https://example.org")
            == stub_text
        )
        site._check_guide_html(stub_text, Path(rel_path))

    sample_page = (
        '<head></head><header id="quarto-header"><nav class="navbar">'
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
    assert prepared.count("ph-nav-live-demo") == 1

    for self_href in ("../demo/index.html", "./index.html"):
        demo_self_page = (
            '<head></head><header id="quarto-header"><nav class="navbar">'
            '<a class="nav-link" href="./index.html">'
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

    node = shutil.which("node")
    if node:
        for target_rel, current_url, expected_url in [
            (
                "../demo/",
                "https://example.org/benchmark/?ds=mshtml-37209#how-the-on-device-webassembly-tiers-work",
                "https://example.org/demo/?ds=mshtml-37209#how-the-on-device-webassembly-tiers-work",
            ),
            (
                "when-to-use.html#sec-when-not-to-use",
                "https://example.org/when-not-to-use.html?lang=c#stale",
                "https://example.org/when-to-use.html?lang=c#sec-when-not-to-use",
            ),
        ]:
            js_stub = tmp_path / "redir-check.html"
            site._write_redirect_stub(js_stub, target_rel, "Target")
            script_match = re.search(
                r"<script>(.*?)</script>",
                js_stub.read_text(encoding="utf-8"),
                flags=re.DOTALL,
            )
            assert script_match is not None
            proc = subprocess.run(
                [
                    node,
                    "-e",
                    (
                        "const u = new URL(process.argv[1]);"
                        "let out = '';"
                        "globalThis.location = {"
                        "  href: u.href, search: u.search, hash: u.hash,"
                        "  replace: (v) => { out = v; }"
                        "};"
                        f"{script_match[1]}\n"
                        "process.stdout.write(out);"
                    ),
                    current_url,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            assert proc.stdout == expected_url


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
    assert data["schema_version"] == "1.1"
    assert len(data["leaderboard"]) >= 18
    assert len(data["gpu"]["pilot_fleet"]) >= 12
    assert len(data["solving"]["b300_multigpu_chm02"]) == 4
    assert len(data["sota_matrix"]) >= 60
    assert len(data["boundaries"]) >= 7
    hw_cat = data["hardware_catalog"]
    assert len(hw_cat) >= 20
    assert any(h["kind"] == "cpu" and h.get("release_year") for h in hw_cat.values())
    assert any(h["kind"] == "gpu" and h.get("msrp_usd") for h in hw_cat.values())
    verdicts = {u["verdict"] for u in data["use_cases"]}
    assert verdicts == {"perfecthash-wins", "crossover", "competitor-wins"}

    entries = build_benchmarks_data.build_benchmarks_search_entries()
    assert len(entries) >= 8
    assert all(e["href"].startswith("benchmarks/index.html") for e in entries)
    md = build_benchmarks_data.render_benchmarks_markdown_for_llms()
    assert "Top CPU 31K Lookup Leaderboard" in md
    assert "Competitor Wins" in md
