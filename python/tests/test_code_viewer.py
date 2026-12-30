# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Tests for the static documentation inline source and symbol Code Viewer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from perfecthash._repo import resolve_repo_root
from perfecthash.docs.code_viewer import (
    GITHUB_REPO_URL,
    RepoCodeIndex,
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
        "BULK_CREATE_BEST_CSV_ROW_TABLE",
        ("src/PerfectHash/", "include/PerfectHash/"),
    )
    assert xmacro is not None
    assert xmacro.kind == "macro"
    assert xmacro.path == "src/PerfectHash/BulkCreateBestCsv.h"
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
        f"{GITHUB_REPO_URL}/blob/main/src/PerfectHash/BulkCreateBestCsv.h#L10-L25"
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
        f'    <code>#L1-L20</code>, or <a href="{blob_url}">CSV table</a>.\n'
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
    }
    for sym_name, expected_path in expected_impls.items():
        sym = index.resolve_symbol(sym_name, default_affinity)
        assert sym is not None, sym_name
        assert sym.path == expected_path, f"{sym_name} resolved to {sym.path}"
        assert sym.is_definition is True
        assert sym.is_stub is False

    # 2. Same-file `#ifdef PH_ONLINE_ONLY` / `#else` stubs must lose to the real
    #    body and must never merge across unrelated functions in between.
    keys_load = index.resolve_symbol("PerfectHashKeysLoad", default_affinity)
    assert keys_load is not None
    assert keys_load.path == "src/PerfectHash/PerfectHashKeysLoad.c"
    assert keys_load.line >= 250 and keys_load.is_stub is False

    table_load = index.resolve_symbol("PerfectHashTableLoad", default_affinity)
    assert table_load is not None
    assert table_load.path == "src/PerfectHash/PerfectHashTableLoad.c"
    assert table_load.line >= 100 and table_load.is_stub is False

    stop_hook = index.resolve_symbol(
        "PhTelemetryStopWinLiveHookCapture",
        ("include/PerfectHash/PhTelemetry.h", "src/PhTelemetry/"),
    )
    assert stop_hook is not None
    assert stop_hook.path == "src/PhTelemetry/WinInject.c"
    assert (stop_hook.end_line - stop_hook.line) < 40

    # 3. Full internal struct definitions (`_Struct_size_bytes_` and leading-`_`
    #    tags) must win over 3-line COM `Vtbl` or Rust `_private` opaque wrappers.
    expected_structs = {
        "PERFECT_HASH_CONTEXT": ("src/PerfectHash/PerfectHashContext.h", 50),
        "PERFECT_HASH_KEYS": ("src/PerfectHash/PerfectHashKeys.h", 30),
        "GRAPH": ("src/PerfectHash/Graph.h", 100),
        "TABLE_INFO_ON_DISK": ("src/PerfectHash/PerfectHashPrivate.h", 50),
        "PH_ONLINE_JIT_TABLE": ("src/PerfectHash/PerfectHashOnlineJitPrivate.h", 10),
        "PH_DICT": ("src/PhDict/PhDictInternal.h", 10),
    }
    for struct_name, (expected_path, min_span) in expected_structs.items():
        st = index.resolve_symbol(struct_name, default_affinity)
        assert st is not None, struct_name
        assert st.path == expected_path, f"{struct_name} resolved to {st.path}"
        assert (st.end_line - st.line) >= min_span

    # 4. Preceding header mention must not hijack functions away from C/CUDA
    #    implementations, SAL tokens must not auto-link to empty fallback macros,
    #    and manifest symbol jumps must resolve to real implementations.
    doc = (
        "<html><head></head><body><main>"
        "<p>Declared in <code>include/PerfectHash/PerfectHashOnlineJit.h</code>: "
        "<code>PhOnlineJitCompileTableEx</code>, "
        "<code>PhOnlineJitCreateTableFromDeviceKeys32Ex</code>, and "
        "<code>_Out_opt_</code>.</p>"
        "<p>Trace <code>PerfectHashContextTableCreate</code>, "
        "<code>PerfectHashKeysLoad</code>, and "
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
    assert 'data-ph-code-path="src/PerfectHash/PerfectHashOnlineJit.c"' in annotated
    assert 'data-ph-code-path="src/PerfectHashCuda/PilotMphfCuda.cu"' in annotated
    assert (
        'data-ph-code-path="src/PerfectHash/PerfectHashContextTableCreate.c"'
        in annotated
    )
    assert "PerfectHashContextCreateStub.c" not in annotated

    manifest = json.loads(index.write_bundles(tmp_path).read_text(encoding="utf-8"))
    syms = manifest["symbols"]
    assert (
        syms["PerfectHashContextTableCreate"]["path"]
        == "src/PerfectHash/PerfectHashContextTableCreate.c"
    )
    assert syms["PerfectHashKeysLoad"]["line"] >= 250
    assert syms["EnableLockMemoryPrivilege"]["path"] == "src/PerfectHash/RtlPrivilege.c"
    assert syms["RtlPrintSysError"]["path"] == "src/PerfectHash/RtlErrorHandling.c"
