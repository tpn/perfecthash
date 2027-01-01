# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Tests for the static documentation inline source and symbol Code Viewer."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from perfecthash._repo import resolve_repo_root
from perfecthash.docs.code_viewer import (
    GITHUB_REPO_URL,
    RepoCodeIndex,
    SymbolRecord,
    annotate_page_html,
)

ROOT = Path(__file__).resolve().parents[2]
_REQUIRES_FULL_CHECKOUT = pytest.mark.skipif(
    not (ROOT / "src/PerfectHash").is_dir(),
    reason="Requires the full source checkout",
)


@pytest.fixture(scope="module")
def repo_code_index() -> RepoCodeIndex:
    return RepoCodeIndex(resolve_repo_root())


@_REQUIRES_FULL_CHECKOUT
def test_multi_language_symbol_resolution(repo_code_index: RepoCodeIndex) -> None:
    # Cutler C routine + cross-linked header peer (prefers C definition over Rust FFI)
    c_fn = repo_code_index.resolve_symbol(
        "PhOnlineJitCompileTable",
        ("include/PerfectHash/PerfectHashOnlineJit.h", "src/PerfectHash/"),
    )
    assert c_fn is not None
    assert c_fn.kind == "function"
    assert c_fn.path == "src/PerfectHash/PerfectHashOnlineJit.c"
    assert c_fn.is_definition is True
    assert c_fn.decl_path == "include/PerfectHash/PerfectHashOnlineJit.h"
    assert c_fn.line > 0 and c_fn.end_line >= c_fn.line

    rust_ffi_decls = [
        s
        for s in repo_code_index.symbols_by_name.get("PhOnlineJitCompileTable", [])
        if s.path == "rust/perfecthash-sys/src/lib.rs"
    ]
    assert rust_ffi_decls and all(not s.is_definition for s in rust_ffi_decls)

    # Multi-line X-macro span
    xmacro = repo_code_index.resolve_symbol(
        "LEGACY_BEST_COVERAGE_TYPE_TABLE",
        ("src/PerfectHash/", "include/PerfectHash/"),
    )
    assert xmacro is not None
    assert xmacro.kind == "macro"
    assert xmacro.path == "include/PerfectHash/PerfectHash.h"
    assert (xmacro.end_line - xmacro.line) > 50

    # PerfectHash HRESULT macro
    err_sym = repo_code_index.resolve_symbol(
        "PH_E_DUPLICATE_KEYS_DETECTED",
        ("include/PerfectHash/PerfectHashErrors.h",),
    )
    assert err_sym is not None
    assert err_sym.path == "include/PerfectHash/PerfectHashErrors.h"
    assert err_sym.line > 0

    # C++17 & CUDA templates and nested owner::member symbols
    cuda_view = repo_code_index.resolve_symbol(
        "perfecthash::cuda::static_mphf_ref<uint64_t>",
        ("include/PerfectHash/PerfectHashCudaDeviceView.cuh",),
    )
    assert cuda_view is not None
    assert cuda_view.path == "include/PerfectHash/PerfectHashCudaDeviceView.cuh"

    dict_span = repo_code_index.resolve_symbol(
        "PhDict::Span",
        ("include/PerfectHash/PhDict.hpp",),
    )
    assert dict_span is not None
    assert dict_span.path == "include/PerfectHash/PhDict.hpp"
    assert (dict_span.end_line - dict_span.line) <= 6

    # Forward declaration vs implementation in same C file must prefer implementation
    compat_rec = repo_code_index.get_file_record(
        "HEAD", "src/PerfectHash/Chm01Compat.c"
    )
    assert compat_rec is not None
    c_l1, c_l2, c_item = repo_code_index.lookup_symbol_at_rev(
        compat_rec, "GraphCallbackChm01Compat"
    )
    assert c_item is not None
    assert c_item["is_definition"] is True
    assert c_l1 > 500 and c_l2 >= c_l1

    # Unresolvable explicit historical commit SHA returns None instead of HEAD
    assert (
        repo_code_index.get_file_record(
            "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
            "include/PerfectHash/PerfectHash.h",
        )
        is None
    )

    # MASM procedure
    asm_proc = repo_code_index.resolve_symbol(
        "PhWinHookEntryThunk",
        ("src/PhTelemetry/",),
    )
    assert asm_proc is not None
    assert asm_proc.kind == "proc"
    assert asm_proc.path.endswith(".asm")

    # Rust type-alias method forwarding (`Table32::index_many` -> `Table::index_many`)
    rust_fn = repo_code_index.resolve_symbol(
        "Table32::index_many",
        ("rust/perfecthash/", "rust/"),
    )
    assert rust_fn is not None
    assert rust_fn.path.startswith("rust/perfecthash/")
    assert rust_fn.kind == "function"

    # Python class/function & WASM ESM export
    py_cls = repo_code_index.resolve_symbol(
        "BuildTableOptions",
        ("python/perfecthash/",),
    )
    assert py_cls is not None
    assert py_cls.path == "python/perfecthash/table.py"

    wasm_fn = repo_code_index.resolve_symbol(
        "compileRawDogWasmJit",
        ("wasm/js/",),
    )
    assert wasm_fn is not None
    assert wasm_fn.path == "wasm/js/rawdog-wasm-jit.mjs"

    wasm_cat = repo_code_index.resolve_symbol(
        "HASH_CATALOG",
        ("wasm/js/",),
    )
    assert wasm_cat is not None
    assert wasm_cat.path == "wasm/js/perfecthash-wasm.mjs"
    assert (wasm_cat.end_line - wasm_cat.line) >= 20

    # Form-feed `\f` in C files must not skew Python vs JS/GitHub line counts
    strtod_rec = repo_code_index.get_file_record("HEAD", "src/PerfectHash/_strtod.c")
    if strtod_rec is not None:
        js_lines = strtod_rec.content.replace("\r\n", "\n").split("\n")
        if js_lines and js_lines[-1] == "":
            js_lines.pop()
        assert strtod_rec.line_count == len(js_lines)


@_REQUIRES_FULL_CHECKOUT
def test_path_example_and_false_positive_suppression(
    repo_code_index: RepoCodeIndex,
) -> None:
    # Example directory resolves to primary source file
    ex_primary = repo_code_index.resolve_path(
        "examples/sqlite-online-jit",
        ("examples/", "include/PerfectHash/", "src/"),
    )
    assert ex_primary == "examples/sqlite-online-jit/src/main.cpp"

    # Message compiler file resolves cleanly
    mc_path = repo_code_index.resolve_path(
        "src/PerfectHash/PerfectHashErrors.mc",
        ("include/PerfectHash/PerfectHashErrors.h", "src/PerfectHash/"),
    )
    assert mc_path == "src/PerfectHash/PerfectHashErrors.mc"

    # Bare `CMakeLists.txt` without a line reference is suppressed, while `#L1` resolves
    assert repo_code_index.resolve_path("CMakeLists.txt", has_line_ref=False) is None
    assert (
        repo_code_index.resolve_path("CMakeLists.txt", has_line_ref=True)
        == "CMakeLists.txt"
    )

    # Generic primitives, OS APIs, and dotted prose identifiers must never auto-link
    for token in ("ULONG", "VirtualAlloc2", "Header.Length", "S_OK", "Table"):
        assert (
            repo_code_index.resolve_symbol(
                token, ("include/PerfectHash/", "src/", "python/perfecthash/")
            )
            is None
        )


@_REQUIRES_FULL_CHECKOUT
def test_annotate_page_html_preserves_protected_dom_and_emits_bundles(
    tmp_path: Path,
) -> None:
    index = RepoCodeIndex(resolve_repo_root())
    blob_url = (
        f"{GITHUB_REPO_URL}/blob/main/src/PerfectHash/PerfectHashFileWork.h#L10-L25"
    )
    sample_html = (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n  <meta charset="utf-8" />\n'
        "  <title>Sample Guide Chapter</title>\n</head>\n<body>\n"
        '<main id="quarto-document-content" class="content">\n'
        '  <h2 id="sec-demo"><code>PhOnlineJitCompileTable</code> Heading</h2>\n'
        '  <div class="ph-agent-source-callout">'
        "<code>PhOnlineJitCompileTable</code></div>\n"
        "  <p>\n"
        "    Inspect <code>PhOnlineJitCompileTable</code>,\n"
        "    <code>examples/sqlite-online-jit</code>,\n"
        "    <code>include/PerfectHash/PerfectHashOnlineJit.h</code> at\n"
        f'    <code>#L1-L20</code>, or <a href="{blob_url}">file work</a>.\n'
        "  </p>\n"
        "  <p>\n"
        '    Keep <span class="ph-term-tip" data-ph-tip="hresult">'
        "<code>HRESULT</code></span>,\n"
        '    <code class="ph-hresult-code">0xE0040211</code>,\n'
        '    <code>ULONG</code>, and <button type="button">'
        "<code>PhOnlineJitClose</code></button>\n"
        "    untouched.\n"
        "  </p>\n"
        '  <pre class="sourceCode c">'
        '<code class="sourceCode c">PhOnlineJitCompileTable();</code></pre>\n'
        "</main>\n</body>\n</html>\n"
    )
    annotated, count = annotate_page_html(
        sample_html,
        Path("api/c-online-jit/index.html"),
        index,
        asset_prefix="../../",
    )
    assert count == 5
    assert 'href="../../assets/ph-code-viewer.css"' in annotated
    assert 'data-ph-code-root="../../assets/code-viewer"' in annotated

    # Protected elements must not be wrapped or produce nested anchors
    assert (
        '<h2 id="sec-demo"><code>PhOnlineJitCompileTable</code> Heading</h2>'
        in annotated
    )
    assert '<button type="button"><code>PhOnlineJitClose</code></button>' in annotated
    assert '<code class="ph-hresult-code">0xE0040211</code>' in annotated
    assert (
        '<pre class="sourceCode c">'
        '<code class="sourceCode c">PhOnlineJitCompileTable();</code></pre>'
        in annotated
    )
    assert "<code>ULONG</code>" in annotated
    assert "<a " not in annotated.split("<a ")[1].split("</a>")[0]

    # Contextual bare `#L1-L20` resolves against preceding `PerfectHashOnlineJit.h`
    assert (
        'data-ph-code-path="include/PerfectHash/PerfectHashOnlineJit.h" '
        'data-ph-code-rev="' in annotated
    )
    assert 'data-ph-code-lines="1-20"' in annotated

    manifest_path = index.write_bundles(tmp_path)
    assert manifest_path.is_file()
    manifest_text = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    assert manifest["schema_version"] == 1
    assert len(manifest["files"]) >= 3
    repo_root_str = str(index.repo_root)
    repo_root_posix = index.repo_root.as_posix()
    repo_prefixes = (
        f"{repo_root_str}/",
        f"{repo_root_str}\\",
        f"{repo_root_posix}/",
    )

    def _assert_no_host_root(payload: object) -> None:
        if isinstance(payload, dict):
            for key, value in payload.items():
                assert not key.startswith(("/", "\\", *repo_prefixes))
                assert key not in {repo_root_str, repo_root_posix}
                _assert_no_host_root(value)
        elif isinstance(payload, list):
            for item in payload:
                _assert_no_host_root(item)
        elif isinstance(payload, str) and not payload.startswith(
            ("http://", "https://")
        ):
            assert not payload.startswith(repo_prefixes)
            assert payload not in {repo_root_str, repo_root_posix}

    _assert_no_host_root(manifest)
    if len(index.repo_root.parts) > 2:
        assert repo_root_str not in manifest_text

    for entry in manifest["files"]:
        assert not entry["path"].startswith(("/", "\\"))
        blob_file = (
            tmp_path / "assets" / "code-viewer" / "blobs" / f"{entry['blob_id']}.json"
        )
        assert blob_file.is_file()
        blob_text = blob_file.read_text(encoding="utf-8")
        blob_data = json.loads(blob_text)
        assert blob_data["path"] == entry["path"]
        assert blob_data["line_count"] > 0
        _assert_no_host_root({k: v for k, v in blob_data.items() if k != "lines"})
        if len(index.repo_root.parts) > 2:
            assert repo_root_str not in blob_text


def test_non_git_archive_tree_indexing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='ph'\n", encoding="utf-8")
    (tmp_path / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    inc = tmp_path / "include" / "PerfectHash"
    src = tmp_path / "src" / "PerfectHash"
    inc.mkdir(parents=True)
    src.mkdir(parents=True)
    (inc / "Demo.h").write_text(
        "int32_t\nPhDemoLookup(\n    uint32_t Key\n    );\n",
        encoding="utf-8",
    )
    (src / "Demo.c").write_text(
        "int32_t\nPhDemoLookup(\n    uint32_t Key\n    )\n"
        "{\n    return (int32_t)Key;\n}\n",
        encoding="utf-8",
    )
    (src / "Other.c").write_text(
        "int32_t\nPhOtherLookup(\n    uint32_t Key\n    )\n"
        "{\n    return (int32_t)Key;\n}\n",
        encoding="utf-8",
    )

    # Simulate missing `git` executable (`FileNotFoundError`)
    import subprocess as _sp

    def _no_git(*_args: object, **_kwargs: object) -> object:
        raise FileNotFoundError("git not installed")

    monkeypatch.setattr(_sp, "run", _no_git)

    idx = RepoCodeIndex(tmp_path)
    sym = idx.resolve_symbol("PhDemoLookup", ("include/PerfectHash/", "src/"))
    assert sym is not None
    assert sym.path == "src/PerfectHash/Demo.c"
    assert sym.decl_path == "include/PerfectHash/Demo.h"

    # Intervening bare `#L1-L4` between two linked files must bind to the FIRST file,
    # and Markdown GitHub blob links must remain ordinary links.
    first_url = f"{GITHUB_REPO_URL}/blob/main/include/PerfectHash/Demo.h"
    later_url = f"{GITHUB_REPO_URL}/blob/main/src/PerfectHash/Other.c"
    md_url = f"{GITHUB_REPO_URL}/blob/main/README.md"
    html_doc = (
        "<html><head></head><body><main>"
        f'<p><a href="{first_url}">Demo.h</a> then <code>#L1-L4</code> '
        f'before <a href="{later_url}">Other.c</a> and '
        f'<a href="{md_url}">README</a>.</p>'
        "</main></body></html>"
    )
    out_html, cnt = annotate_page_html(
        html_doc, Path("faqs/index.html"), idx, asset_prefix="../"
    )
    assert cnt == 3
    expected_attr = (
        'data-ph-code-path="include/PerfectHash/Demo.h" '
        'data-ph-code-rev="main" data-ph-code-lines="1-4"'
    )
    assert expected_attr in out_html
    assert f'<a href="{md_url}">README</a>' in out_html


@_REQUIRES_FULL_CHECKOUT
def test_prefers_real_implementations_over_stubs_and_prototypes(
    tmp_path: Path,
) -> None:
    index = RepoCodeIndex(resolve_repo_root())
    default_affinity = (
        "include/PerfectHash/",
        "src/",
        "python/perfecthash/",
        "rust/",
    )

    # 1. Separate *Stub.c / fallback stubs must lose to actual implementations.
    table_create_c = "src/PerfectHash/PerfectHashContextTableCreate.c"
    bulk_create_c = "src/PerfectHash/PerfectHashContextBulkCreate.c"
    expected_impls = {
        "PerfectHashContextTableCreate": table_create_c,
        "PerfectHashContextTableCreateArgvW": table_create_c,
        "PerfectHashContextTableCreateArgvA": table_create_c,
        "PerfectHashContextExtractTableCreateArgsFromArgvW": table_create_c,
        "PerfectHashContextBulkCreate": bulk_create_c,
        "FileWorkCallbackChm01": "src/PerfectHash/Chm01FileWork.c",
        "FileWorkItemCallbackChm01": "src/PerfectHash/Chm01FileWork.c",
        "PerfectHashTableCompileJit": "src/PerfectHash/ChmOnline01.c",
        "PerfectHashTableCompileHashJit": "src/PerfectHash/ChmOnline01.c",
        "CreatePerfectHashTableImplChm02": "src/PerfectHash/Chm02.c",
        "LoadPerfectHashTableImplChm02": "src/PerfectHash/Chm02Shared.c",
        "ThreadpoolTryAddWork": "src/PerfectHash/bsthreadpool.cpp",
        "PerfectHashPrintError": "src/PerfectHash/PerfectHashErrorHandling.c",
        "RtlPrintSysError": "src/PerfectHash/RtlErrorHandling.c",
        "EnableLockMemoryPrivilege": "src/PerfectHash/RtlPrivilege.c",
        "PhCompileTable": "src/PhTelemetry/Index.c",
    }
    for sym_name, expected_path in expected_impls.items():
        sym = index.resolve_symbol(sym_name, default_affinity)
        assert sym is not None, sym_name
        assert sym.path == expected_path, f"{sym_name} resolved to {sym.path}"
        assert sym.is_definition is True
        assert sym.is_stub is False

    def _span_text(sym_rec: SymbolRecord) -> str:
        lines = (ROOT / sym_rec.path).read_text(encoding="utf-8").splitlines()
        return "\n".join(lines[sym_rec.line - 1 : sym_rec.end_line])

    # 2. Same-file `#ifdef PH_ONLINE_ONLY` / `#else` stubs must lose to the real
    #    body and must never merge across unrelated functions in between.
    keys_load = index.resolve_symbol("PerfectHashKeysLoad", default_affinity)
    assert keys_load is not None
    assert keys_load.path == "src/PerfectHash/PerfectHashKeysLoad.c"
    assert keys_load.is_stub is False
    assert "PH_E_NOT_IMPLEMENTED" not in _span_text(keys_load)

    table_load = index.resolve_symbol("PerfectHashTableLoad", default_affinity)
    assert table_load is not None
    assert table_load.path == "src/PerfectHash/PerfectHashTableLoad.c"
    assert table_load.is_stub is False
    assert "PH_E_NOT_IMPLEMENTED" not in _span_text(table_load)

    stop_hook = index.resolve_symbol(
        "PhTelemetryStopWinLiveHookCapture",
        ("include/PerfectHash/PhTelemetry.h", "src/PhTelemetry/"),
    )
    assert stop_hook is not None
    assert stop_hook.path == "src/PhTelemetry/WinInject.c"
    assert stop_hook.is_stub is False
    stop_hook_body = _span_text(stop_hook)
    assert "PH_TELEMETRY_NOT_IMPLEMENTED" not in stop_hook_body
    assert "PhTelemetryPollWinLiveHookCapture" not in stop_hook_body

    # 3. Full internal struct definitions (`_Struct_size_bytes_` and leading-`_`
    #    tags) must win over 3-line COM `Vtbl` (or `Vtbl` + `Lock`) and Rust
    #    `_private` opaque wrappers.
    expected_structs = {
        "PERFECT_HASH_CONTEXT": "src/PerfectHash/PerfectHashContext.h",
        "PERFECT_HASH_KEYS": "src/PerfectHash/PerfectHashKeys.h",
        "PERFECT_HASH_PATH": "src/PerfectHash/PerfectHashPath.h",
        "PERFECT_HASH_DIRECTORY": "src/PerfectHash/PerfectHashDirectory.h",
        "GRAPH": "src/PerfectHash/Graph.h",
        "TABLE_INFO_ON_DISK": "src/PerfectHash/PerfectHashPrivate.h",
        "PH_ONLINE_JIT_TABLE": "src/PerfectHash/PerfectHashOnlineJitPrivate.h",
        "PH_DICT": "src/PhDict/PhDictInternal.h",
    }
    for struct_name, expected_path in expected_structs.items():
        st = index.resolve_symbol(struct_name, default_affinity)
        assert st is not None, struct_name
        assert st.path == expected_path, f"{struct_name} resolved to {st.path}"
        assert st.is_stub is False
        st_body = _span_text(st)
        assert "_private: [u8; 0]" not in st_body
        assert st_body.count(";") >= 3

    # 4. Preceding header mention must not hijack functions away from C/CUDA
    #    implementations, SAL tokens must not auto-link to empty fallback macros,
    #    and manifest symbol jumps (including historical revisions) must resolve
    #    to real implementations.
    doc = (
        "<html><head></head><body><main>"
        "<p>Declared in <code>include/PerfectHash/PerfectHashOnlineJit.h</code> "
        "and <code>include/PerfectHash/no_sal2.h</code>: "
        "<code>PhOnlineJitCompileTableEx</code>, "
        "<code>PhOnlineJitCreateTableFromDeviceKeys32Ex</code>, "
        "<code>_Out_opt_</code>, <code>_Outptr_result_maybenull_</code>, and "
        "<code>__drv_freesMem</code>.</p>"
        "<p>Trace <code>PerfectHashContextTableCreate</code>, "
        "<code>PerfectHashKeysLoad</code>, "
        "<code>3ab4d964:include/PerfectHash/PerfectHash.h</code>, and "
        "<code>src/PerfectHash/PerfectHashCompat.c</code>.</p>"
        "</main></body></html>"
    )
    annotated, _ = annotate_page_html(
        doc,
        Path("user-guide/online-jit/index.html"),
        index,
        asset_prefix="../../",
    )
    assert "<code>_Out_opt_</code></a>" not in annotated
    assert "<code>_Outptr_result_maybenull_</code></a>" not in annotated
    assert "<code>__drv_freesMem</code></a>" not in annotated
    assert 'data-ph-code-path="src/PerfectHash/PerfectHashOnlineJit.c"' in annotated
    assert 'data-ph-code-path="src/PerfectHashCuda/PilotMphfCuda.cu"' in annotated
    assert (
        'data-ph-code-path="src/PerfectHash/PerfectHashContextTableCreate.c"'
        in annotated
    )
    assert "PerfectHashContextCreateStub.c" not in annotated

    manifest = json.loads(index.write_bundles(tmp_path).read_text(encoding="utf-8"))
    syms = manifest["symbols"]
    assert "_Outptr_result_maybenull_" not in syms
    assert "__drv_freesMem" not in syms
    assert (
        syms["PerfectHashContextTableCreate"]["path"]
        == "src/PerfectHash/PerfectHashContextTableCreate.c"
    )
    assert syms["PerfectHashKeysLoad"]["line"] == keys_load.line
    assert syms["EnableLockMemoryPrivilege"]["path"] == "src/PerfectHash/RtlPrivilege.c"
    assert syms["RtlPrintSysError"]["path"] == "src/PerfectHash/RtlErrorHandling.c"
    hist_syms = manifest["symbols_by_rev"].get("3ab4d964", {})
    if (
        shutil.which("git") is not None
        and subprocess.run(
            ["git", "-C", str(ROOT), "cat-file", "-e", "3ab4d964^{commit}"],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    ):
        assert "PERFECT_HASH_DIRECTORY" in hist_syms
        assert (
            hist_syms["PERFECT_HASH_DIRECTORY"]["path"]
            == "src/PerfectHash/PerfectHashDirectory.h"
        )
        assert hist_syms["PERFECT_HASH_DIRECTORY"]["is_stub"] is False


def test_historical_bundle_stub_falls_back_to_rev_and_head_impl(
    tmp_path: Path,
) -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git not installed")
    repo = tmp_path / "repo"
    (repo / "include").mkdir(parents=True)
    (repo / "src").mkdir(parents=True)

    def _git(*args: str) -> str:
        return subprocess.run(
            [git, "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    _git("init")
    _git("config", "user.email", "test@example.com")
    _git("config", "user.name", "Test")

    # Commit 1 (historical): Pub.h has 1-field Vtbl stubs for FooComp and
    # HeadOnlyComp; src/Foo.h already has FooComp's real struct, whereas
    # HeadOnlyComp has no real struct until HEAD.
    (repo / "include" / "Pub.h").write_text(
        "typedef struct _FOO_COMP {\n    PFOO_VTBL Vtbl;\n} FOO_COMP;\n"
        "typedef struct _HEAD_ONLY_COMP {\n    PHEAD_VTBL Vtbl;\n} HEAD_ONLY_COMP;\n",
        encoding="utf-8",
    )
    (repo / "src" / "Foo.h").write_text(
        "typedef struct _FOO_COMP {\n"
        "    PFOO_VTBL Vtbl;\n"
        "    ULONG Flags;\n"
        "    PVOID State;\n"
        "} FOO_COMP;\n",
        encoding="utf-8",
    )
    _git("add", ".")
    _git("commit", "-m", "rev1")
    rev1_full = _git("rev-parse", "HEAD")
    rev1_short = rev1_full[:8]

    # Commit 2 (HEAD): adds real definition for HEAD_ONLY_COMP in src/HeadOnly.h.
    (repo / "src" / "HeadOnly.h").write_text(
        "typedef struct _HEAD_ONLY_COMP {\n"
        "    PHEAD_VTBL Vtbl;\n"
        "    ULONG Count;\n"
        "    PVOID Buffer;\n"
        "} HEAD_ONLY_COMP;\n",
        encoding="utf-8",
    )
    _git("add", ".")
    _git("commit", "-m", "rev2")
    head_short = _git("rev-parse", "HEAD")[:8]

    idx = RepoCodeIndex(repo)
    idx.get_file_record(rev1_full, "include/Pub.h", mark_used=True)
    site_dir = tmp_path / "site"
    manifest = json.loads(idx.write_bundles(site_dir).read_text(encoding="utf-8"))
    rev1_syms = manifest["symbols_by_rev"][rev1_short]

    # FooComp existed at rev1 -> resolved from rev1's src/Foo.h
    assert rev1_syms["FOO_COMP"]["path"] == "src/Foo.h"
    assert rev1_syms["FOO_COMP"]["rev"] == rev1_short
    assert rev1_syms["FOO_COMP"]["is_stub"] is False

    # HeadOnlyComp only existed as a stub at rev1 -> upgraded to HEAD's src/HeadOnly.h
    assert rev1_syms["HEAD_ONLY_COMP"]["path"] == "src/HeadOnly.h"
    assert rev1_syms["HEAD_ONLY_COMP"]["rev"] == head_short
    assert rev1_syms["HEAD_ONLY_COMP"]["is_stub"] is False


def test_stub_detector_preserves_short_real_getters() -> None:
    from perfecthash.docs.code_viewer import _is_c_stub_function

    getter = ["int", "GetZero(void)", "{", "    return 0;", "}"]
    assert _is_c_stub_function(getter, 1, len(getter), "src/Foo.c") is False

    void_call = [
        "int32_t",
        "PhCompileTable(PH_TABLE *Table)",
        "{",
        "    (void)PhOnlineJitCompileTableEx(Table, 0);",
        "    return 0;",
        "}",
    ]
    assert _is_c_stub_function(void_call, 1, len(void_call), "src/Index.c") is False

    unref_stub = [
        "HRESULT",
        "Foo(int Bar)",
        "{",
        "    UNREFERENCED_PARAMETER(Bar);",
        "    return S_OK;",
        "}",
    ]
    assert _is_c_stub_function(unref_stub, 1, len(unref_stub), "src/Foo.c") is True

    not_impl = ["HRESULT", "Foo(void)", "{", "    return PH_E_NOT_IMPLEMENTED;", "}"]
    assert _is_c_stub_function(not_impl, 1, len(not_impl), "src/Foo.c") is True


def test_code_viewer_js_portrait_and_stale_stub_url_restore() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    js_path = (
        Path(__file__).resolve().parents[2]
        / "docs"
        / "guide"
        / "assets"
        / "ph-code-viewer.js"
    )
    if not js_path.is_file():
        pytest.skip("docs viewer asset not present in sdist")
    script = """
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

class FakeClassList {
  constructor() { this.set = new Set(); }
  add(...ns) { ns.forEach((n) => n && this.set.add(n)); }
  remove(...ns) { ns.forEach((n) => this.set.delete(n)); }
  contains(n) { return this.set.has(n); }
  toggle(n, force) {
    const on = force === undefined ? !this.set.has(n) : Boolean(force);
    if (on) this.set.add(n); else this.set.delete(n);
    return on;
  }
}

class FakeEl extends EventTarget {
  constructor(tag = "DIV") {
    super();
    this.tagName = tag.toUpperCase();
    this.attrs = new Map();
    this.dataset = {};
    this.style = { setProperty() {}, removeProperty() {} };
    this.classList = new FakeClassList();
    this.children = [];
    this.parentElement = null;
    this.parentNode = null;
    this.hidden = false;
    this._innerHTML = "";
    this.textContent = "";
    this.value = "";
    this.href = "";
    this.scrollTop = 0;
    this.clientHeight = 600;
  }
  set innerHTML(html) {
    this._innerHTML = String(html);
    this.children = [];
    const re = /data-(cv-[a-z-]+)(?:="([^"]*)")?/g;
    let m;
    while ((m = re.exec(this._innerHTML)) !== null) {
      const child = new FakeEl("DIV");
      child.setAttribute("data-" + m[1], m[2] || "");
      child.parentElement = this;
      child.parentNode = this;
      this.children.push(child);
    }
  }
  get innerHTML() { return this._innerHTML; }
  setAttribute(k, v) { this.attrs.set(k, String(v)); }
  getAttribute(k) { return this.attrs.has(k) ? this.attrs.get(k) : null; }
  removeAttribute(k) { this.attrs.delete(k); }
  hasAttribute(k) { return this.attrs.has(k); }
  appendChild(c) {
    c.parentElement = this;
    c.parentNode = this;
    this.children.push(c);
    return c;
  }
  insertAdjacentElement(_, c) { return this.appendChild(c); }
  remove() {}
  focus() {}
  select() {}
  getBoundingClientRect() { return { top: 0, height: 40, width: 800 }; }
  closest() { return null; }
  contains(t) {
    for (let p = t; p; p = p.parentElement) if (p === this) return true;
    return false;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  querySelectorAll(sel) {
    const out = [];
    const attrM = sel.match(/^(?:[a-z]+)?\\[([a-z0-9_-]+)(?:="([^"]*)")?\\]$/i);
    const visit = (node) => {
      for (const ch of node.children) {
        if (
          attrM &&
          ch.hasAttribute(attrM[1]) &&
          (attrM[2] === undefined || ch.getAttribute(attrM[1]) === attrM[2])
        ) {
          out.push(ch);
        } else if (sel === "main" && ch.tagName === "MAIN") {
          out.push(ch);
        }
        visit(ch);
      }
    };
    visit(this);
    return out;
  }
}

(async () => {
  const src = fs.readFileSync(process.argv[1], "utf8");
  const manifest = {
    head_rev: "7e1e1fe0",
    files: [
      {
        blob_id: "histkeys00000000",
        path: "src/PerfectHash/PerfectHashKeysLoad.c",
        rev: "045bdaf6",
      },
      {
        blob_id: "headkeys87654321",
        path: "src/PerfectHash/PerfectHashKeysLoad.c",
        rev: "7e1e1fe0",
      },
      {
        blob_id: "realblob12345678",
        path: "src/PerfectHash/PerfectHashContextTableCreate.c",
        rev: "7e1e1fe0",
      },
    ],
    symbols: {
      PerfectHashContextTableCreate: {
        blob: "realblob12345678",
        path: "src/PerfectHash/PerfectHashContextTableCreate.c",
        rev: "7e1e1fe0",
        line: 57,
        end: 632,
        kind: "function",
        is_def: true,
        is_stub: false,
      },
      PerfectHashKeysLoad: {
        blob: "headkeys87654321",
        path: "src/PerfectHash/PerfectHashKeysLoad.c",
        rev: "7e1e1fe0",
        line: 300,
        end: 624,
        kind: "function",
        is_def: true,
        is_stub: false,
      },
    },
    symbols_by_rev: {},
  };
  const blobs = {
    realblob12345678: {
      blob_id: "realblob12345678",
      path: "src/PerfectHash/PerfectHashContextTableCreate.c",
      rev: "7e1e1fe0",
      rev_full: "7e1e1fe088f2cc7f422eddc904d63cf4fb4badb7",
      language: "c",
      lang_label: "Cutler C",
      line_count: 640,
      content: Array.from({ length: 640 }, (_, i) => `/* line ${i + 1} */`).join("\\n"),
      outline: [],
    },
    headkeys87654321: {
      blob_id: "headkeys87654321",
      path: "src/PerfectHash/PerfectHashKeysLoad.c",
      rev: "7e1e1fe0",
      rev_full: "7e1e1fe088f2cc7f422eddc904d63cf4fb4badb7",
      language: "c",
      lang_label: "Cutler C",
      line_count: 640,
      content: Array.from({ length: 640 }, (_, i) => `/* line ${i + 1} */`).join("\\n"),
      outline: [],
    },
  };

  function boot(urlStr, { portrait = false, manifestPromise = null } = {}) {
    const doc = new FakeEl("DOCUMENT");
    doc.readyState = "complete";
    doc.documentElement = new FakeEl("HTML");
    doc.body = new FakeEl("BODY");
    const quartoContent = new FakeEl("DIV");
    const main = new FakeEl("MAIN");
    const anchor = new FakeEl("A");
    anchor.setAttribute("data-ph-code-blob", "realblob12345678");
    anchor.setAttribute(
      "data-ph-code-path",
      "src/PerfectHash/PerfectHashContextTableCreate.c"
    );
    anchor.setAttribute("data-ph-code-rev", "7e1e1fe0");
    main.appendChild(anchor);
    quartoContent.appendChild(main);
    const scriptEl = new FakeEl("SCRIPT");
    scriptEl.setAttribute("data-ph-code-root", "/assets/code-viewer");
    doc.body.appendChild(quartoContent);
    doc.body.appendChild(scriptEl);
    doc.appendChild(doc.documentElement);
    doc.appendChild(doc.body);
    doc.createElement = (t) => new FakeEl(t);
    doc.createDocumentFragment = () => new FakeEl("FRAGMENT");
    doc.createTextNode = (txt) => {
      const n = new FakeEl("TEXT");
      n.textContent = txt;
      return n;
    };
    doc.getElementById = (id) => {
      if (id === "quarto-content") return quartoContent;
      if (id === "quarto-document-content") return main;
      return null;
    };
    doc.querySelector = (sel) => {
      if (sel === "script[data-ph-code-root]") return scriptEl;
      return doc.body.querySelector(sel);
    };
    doc.querySelectorAll = (sel) => doc.body.querySelectorAll(sel);

    const loc = new URL(urlStr);
    const win = new FakeEl("WINDOW");
    win.innerWidth = portrait ? 390 : 1440;
    win.innerHeight = portrait ? 844 : 900;
    win.scrollY = 0;
    win.location = loc;
    win.history = {
      state: null,
      pushState(_, __, href) { loc.href = new URL(href, loc).href; },
      replaceState(_, __, href) { loc.href = new URL(href, loc).href; },
    };
    win.matchMedia = () => ({
      matches:
        win.innerWidth < 620 ||
        (win.innerWidth < 900 && win.innerHeight >= win.innerWidth),
    });
    win.getComputedStyle = () => ({ display: "block", height: "56px" });
    win.requestAnimationFrame = (cb) => { cb(); return 1; };
    win.scrollTo = () => {};

    const fetchMock = async (u) => ({
      ok: true,
      json: () => {
        const s = String(u);
        if (s.endsWith("manifest.json")) {
          return manifestPromise || Promise.resolve(manifest);
        }
        const id = s.split("/").pop().replace(".json", "");
        return Promise.resolve(blobs[id]);
      },
    });
    const ctx = vm.createContext({
      window: win,
      document: doc,
      URL,
      URLSearchParams,
      Event,
      fetch: fetchMock,
      localStorage: { getItem: () => null, setItem() {} },
      navigator: { clipboard: { writeText: async () => {} } },
      CSS: { escape: (s) => s },
      performance: { now: () => 0 },
      requestAnimationFrame: win.requestAnimationFrame,
      setTimeout,
      clearTimeout,
    });
    ctx.globalThis = ctx;
    vm.runInContext(src, ctx);
    return { ctx, doc, win };
  }

  // Case A: Portrait restore of removed *Stub.c URL + landscape rotation.
  const a = boot(
    "https://perfecthash.trent.me/developer-guide/?code=src%2FPerfectHash%2FPerfectHashContextCreateStub.c&lines=23-52&symbol=PerfectHashContextTableCreate",
    { portrait: true }
  );
  await new Promise((r) => setTimeout(r, 20));
  let st = a.ctx.PerfectHashCodeViewer.getState();
  assert.equal(st.open, false);
  assert.equal(st.pendingPortraitTarget.blobId, "realblob12345678");
  assert.equal(st.pendingPortraitTarget.startLine, 57);
  assert.equal(st.pendingPortraitTarget.endLine, 632);
  a.win.innerWidth = 844;
  a.win.innerHeight = 390;
  a.win.dispatchEvent(new Event("resize"));
  await new Promise((r) => setTimeout(r, 20));
  st = a.ctx.PerfectHashCodeViewer.getState();
  assert.equal(st.open, true);
  assert.equal(st.activeBlobId, "realblob12345678");
  assert.equal(st.focusStart, 57);
  assert.equal(st.focusEnd, 632);

  // Case B: Desktop restore without `rev` prefers `head_rev` over earlier
  // historical entry and redirects stale same-file stub lines (66-81 -> 300-624).
  const b = boot(
    "https://perfecthash.trent.me/developer-guide/?code=src%2FPerfectHash%2FPerfectHashKeysLoad.c&lines=66-81&symbol=PerfectHashKeysLoad",
    { portrait: false }
  );
  await new Promise((r) => setTimeout(r, 20));
  st = b.ctx.PerfectHashCodeViewer.getState();
  assert.equal(st.open, true);
  assert.equal(st.activeBlobId, "headkeys87654321");
  assert.equal(st.activeRev, "7e1e1fe0");
  assert.equal(st.focusStart, 300);
  assert.equal(st.focusEnd, 624);

  // Case C: Delayed bootstrap manifest does not overwrite dismissed portrait toast.
  let resolveMf;
  const delayed = new Promise((r) => { resolveMf = r; });
  const c = boot(
    "https://perfecthash.trent.me/developer-guide/?code=src%2FPerfectHash%2FPerfectHashContextCreateStub.c&lines=23-52&symbol=PerfectHashContextTableCreate",
    { portrait: true, manifestPromise: delayed }
  );
  c.doc.body.querySelector("[data-cv-toast-close]").dispatchEvent(new Event("click"));
  resolveMf(manifest);
  await new Promise((r) => setTimeout(r, 20));
  st = c.ctx.PerfectHashCodeViewer.getState();
  assert.equal(st.pendingPortraitTarget, null);
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        [node, "-e", script, str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
