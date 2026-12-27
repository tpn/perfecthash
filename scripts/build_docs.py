#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Sync advisor assets, render the PerfectHash Quarto User Guide, and verify outputs."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GUIDE_DIR = REPO_ROOT / "docs" / "guide"
PYTHON_SRC = REPO_ROOT / "python"
SCRIPTS_DIR = REPO_ROOT / "scripts"

if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_research_catalog import (  # noqa: E402
    FORBIDDEN_PUBLIC_TERMS,
    render_research_markdown_for_llms,
    sync_research_catalog_files,
)
from build_wasm import build_wasm_assets  # noqa: E402
from stage_research_assets import (  # noqa: E402
    EXHIBITS_MANIFEST_PATH,
    load_papers_manifest,
    stage_all_research_assets,
)

from perfecthash.advisor import (  # noqa: E402
    advise_configuration,
    load_advisor_catalog,
    load_advisor_raw_dict,
)


def sync_advisor_assets() -> Path:
    """Write advisor-data.js from python/perfecthash/advisor_data.json."""
    raw = load_advisor_raw_dict()
    assets_dir = GUIDE_DIR / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    target = assets_dir / "advisor-data.js"
    payload = json.dumps(raw, indent=2, sort_keys=False)
    content = (
        "// Auto-generated from advisor_data.json by scripts/build_docs.py.\n"
        "// Run `python3 scripts/build_docs.py --sync-only` after updates.\n"
        f"globalThis.PERFECTHASH_ADVISOR_CATALOG = {payload};\n"
    )
    target.write_text(content, encoding="utf-8")
    return target


_RAW_HTML_BLOCK_RE = re.compile(r"```\{=html\}\n.*?\n```\n?", re.DOTALL)
_QUARTO_DIV_RE = re.compile(r"^:::+.*$", re.MULTILINE)
_REL_QMD_LINK_RE = re.compile(r"\]\(([A-Za-z0-9_.-]+)\.qmd(#[^)]+)?\)")
_REL_HTML_LINK_RE = re.compile(r"\]\(([A-Za-z0-9_.-]+\.html(?:[?#][^)]+)?)\)")


def _clean_qmd_for_llm(text: str, base_url: str) -> str:
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            text = text[end + 5 :]
    text = _RAW_HTML_BLOCK_RE.sub("", text)
    text = _QUARTO_DIV_RE.sub("", text)
    text = _REL_QMD_LINK_RE.sub(
        lambda m: f"]({base_url}/{m.group(1)}.html{m.group(2) or ''})",
        text,
    )
    text = _REL_HTML_LINK_RE.sub(
        lambda m: f"]({base_url}/{m.group(1)})",
        text,
    )
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _build_llms_txt(site_url: str) -> tuple[str, str]:
    catalog = load_advisor_catalog()
    base = site_url.rstrip("/")

    chapters = [
        ("index.html", "Home & Execution Model Overview", GUIDE_DIR / "index.qmd"),
        ("install.html", "Install and Build Profiles", GUIDE_DIR / "install.qmd"),
        ("quickstart.html", "Five-Minute Quickstart", GUIDE_DIR / "quickstart.qmd"),
        (
            "advisor.html",
            "Interactive Configuration Advisor",
            GUIDE_DIR / "advisor.qmd",
        ),
        (
            "benchmark/",
            "Interactive Mobile & WebAssembly Benchmark Lab",
            GUIDE_DIR / "benchmark" / "index.qmd",
        ),
        (
            "research/",
            "Research, Lineage & Novel Contributions Hub (1960-2026)",
            GUIDE_DIR / "research" / "index.qmd",
        ),
        (
            "when-to-use.html",
            "When & When Not to Use PerfectHash (SOTA Wins & Alternatives)",
            GUIDE_DIR / "when-to-use.qmd",
        ),
        (
            "algorithms.html",
            "Algorithms and Table Layouts (CHM01, CHM02, FastRange, CompactPilot)",
            GUIDE_DIR / "algorithms.qmd",
        ),
        (
            "hash-functions.html",
            "Curated Hash Functions and Odd Seed Rules",
            GUIDE_DIR / "hash-functions.qmd",
        ),
        (
            "key-widths.html",
            "Key Widths and Injective 64/128-bit Downsizing",
            GUIDE_DIR / "key-widths.qmd",
        ),
        (
            "checked-lookups.html",
            "Pure Perfect Hash vs. Exact Membership Verification",
            GUIDE_DIR / "checked-lookups.qmd",
        ),
        (
            "cache-locality.html",
            "Cache-Locality Search (--FindBestGraph)",
            GUIDE_DIR / "cache-locality.qmd",
        ),
        (
            "offline-codegen.html",
            "Offline CLI and Generated C/C++17/Rust/Binary Artifacts",
            GUIDE_DIR / "offline-codegen.qmd",
        ),
        (
            "online-jit.html",
            "Online Runtime and RawDog / LLVM JIT (C & C++17)",
            GUIDE_DIR / "online-jit.qmd",
        ),
        (
            "python-guide.html",
            "Python CLI (ph) and Programmatic API (build_table)",
            GUIDE_DIR / "python-guide.qmd",
        ),
        (
            "cuda-gpu.html",
            "CUDA GPU Solving and Device Lookups",
            GUIDE_DIR / "cuda-gpu.qmd",
        ),
        (
            "strings-and-prefixes.html",
            "Byte Strings and Prefix Matching (PhString & PhPrefix)",
            GUIDE_DIR / "strings-and-prefixes.qmd",
        ),
        (
            "playbooks.html",
            "Examples Overview & 18-Workload Matrix",
            GUIDE_DIR / "playbooks.qmd",
        ),
        (
            "examples-databases.html",
            "Examples: Databases & GPU Joins",
            GUIDE_DIR / "examples-databases.qmd",
        ),
        (
            "examples-ai-llm.html",
            "Examples: LLM Tokenizers & Inference Kernels",
            GUIDE_DIR / "examples-ai-llm.qmd",
        ),
        (
            "examples-net-hft.html",
            "Examples: Networking (IPv6/XDP), HFT & FPGA RTL",
            GUIDE_DIR / "examples-net-hft.qmd",
        ),
        (
            "examples-hpc-systems.html",
            "Examples: HPC Sparse/k-mers, Game Engines & Persistent Mmap",
            GUIDE_DIR / "examples-hpc-systems.qmd",
        ),
        (
            "agent-guide.html",
            "Agent & Automation Integration",
            GUIDE_DIR / "agent-guide.qmd",
        ),
        (
            "reference.html",
            "CLI Flag, Header, and Error Reference",
            GUIDE_DIR / "reference.qmd",
        ),
        (
            "glossary.html",
            "Glossary of Terms, Metrics (K*, bpk, II), and SOTA Notation",
            GUIDE_DIR / "glossary.qmd",
        ),
    ]

    llms_lines = [
        "# PerfectHash User Guide & Configuration Advisor",
        "",
        (
            "> High-performance static, online-JIT (RawDog & LLVM), "
            "persistent-mmap, and CUDA GPU perfect hashing library for "
            "32-bit, 64-bit, 128-bit, and byte-string/prefix key sets."
        ),
        "",
        "## Machine-Readable Agent Endpoints",
        (
            f"- [Advisor Schema & Decision Tree JSON]({base}/advisor-schema.json): "
            "Full 9-question decision tree, SOTA exit-ramps, pipeline stages, "
            "and 12 presets."
        ),
        (
            f"- [Preset Recommendations JSON]({base}/advisor-presets.json): "
            "Complete recommendations, footprints, CLI flags, and code snippets."
        ),
        (
            f"- [Full Single-File Documentation Corpus]({base}/llms-full.txt): "
            "Concatenated user guide text for LLM context ingestion."
        ),
        (
            "- Local CLI equivalent: `ph advise --schema` or "
            "`ph advise --preset <id> --format json`"
        ),
        "",
        "## Task Router & 6-Stage Architecture",
        (
            "- When & when not to use PerfectHash (SOTA wins, crossover K*, and "
            "exit-ramps for mutable sets, dense IDs, one-shot joins, IPv6 LPM, "
            "3D voxels, boolean filters): `ph advise --workload-fit ...` "
            f"([When & When Not to Use PerfectHash]({base}/when-to-use.html))"
        ),
        (
            "- Ahead-of-time C/C++17/Rust/binary/RTL codegen: "
            "`PerfectHashCreate` / `ph create` "
            f"([Offline CLI & Codegen]({base}/offline-codegen.html))"
        ),
        (
            "- Runtime in-memory x86-64/ARM64 RawDog or LLVM JIT: "
            "`PerfectHashOnlineJit.h` "
            f"([Online Runtime & JIT]({base}/online-jit.html))"
        ),
        (
            "- Python in-process native tables: `perfecthash.build_table()` "
            f"([Python CLI & API]({base}/python-guide.html))"
        ),
        (
            "- ~2.68 bits/key minimal perfect hashing & full-entropy 64-bit keys: "
            "`CompactPilot` / `pilot_mphf` "
            f"([Algorithms & Table Layouts]({base}/algorithms.html))"
        ),
        (
            "- Smooth ~2.10N sizing without 4x power-of-two cliffs (zero-key safe): "
            "`--UseFastRange` "
            f"([Algorithms & Table Layouts]({base}/algorithms.html))"
        ),
        (
            "- Rejecting non-member queries (`UINT32_MAX` on miss): slot-ordered "
            "`OrderedKeys` & `PhOnlineJitLookupExact32/64` "
            f"([Exact Membership]({base}/checked-lookups.html))"
        ),
        (
            "- 64-bit & 128-bit UUID/IPv6/GUID projection: `PhDownsizeKeys128` "
            f"([Key Widths & Downsizing]({base}/key-widths.html))"
        ),
        (
            "- Byte strings & longest-prefix BPE tokenizers: `PhString` / `PhPrefix` "
            f"([Strings & Prefixes]({base}/strings-and-prefixes.html))"
        ),
        (
            "- GPU solving (`Chm02`) & zero-copy CUDA device tables: "
            "`PerfectHashCudaDeviceView.cuh` "
            f"([CUDA GPU Solving & Lookup]({base}/cuda-gpu.html))"
        ),
        (
            "- Cache-line & GPU-sector graph search: `--FindBestGraph` "
            f"([Cache-Locality Search]({base}/cache-locality.html))"
        ),
        (
            "- Definitions of K* (break-even pass count), bpk, CHM peeling, "
            "CompactPilot, RawDog JIT, and SOTA baselines: "
            f"[Glossary & Notation]({base}/glossary.html)"
        ),
        (
            "- 1960-2026 perfect hashing & fast hash function literature, "
            "80 primary PDFs, CMPH/nbperf code autopsies, SOTA benchmarks, "
            "and 8 novel PerfectHash contributions: "
            f"[Research, Lineage & Novel Contributions]({base}/research/)"
        ),
        "",
        "## Guide Chapters",
    ]
    for href, title, _ in chapters:
        llms_lines.append(f"- [{title}]({base}/{href})")

    llms_lines.extend(
        ["", "## Workload Presets (`ph advise --preset <id> --format json`)"]
    )
    for p in catalog.presets:
        llms_lines.append(
            f"- `{p.id}` ({p.title}, ~{p.key_count:,} keys): {p.summary} "
            f"[Preset link]({base}/advisor.html?preset={p.id})"
        )

    full_lines = [*llms_lines, "", "---", ""]
    for href, title, qmd_path in chapters:
        if href == "index.html":
            continue
        if href == "research/":
            body = render_research_markdown_for_llms(base)
            full_lines.extend([f"# {title} ({base}/{href})", "", body, "", "---", ""])
            continue
        if qmd_path.is_file():
            body = _clean_qmd_for_llm(qmd_path.read_text(encoding="utf-8"), base)
            full_lines.extend([f"# {title} ({base}/{href})", "", body, "", "---", ""])

    return "\n".join(llms_lines) + "\n", "\n".join(full_lines) + "\n"


def _write_redirect_stub(dest: Path, target_rel: str, title: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    safe_target = html.escape(target_rel, quote=True)
    safe_title = html.escape(title)
    dest.write_text(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Redirecting to {safe_title}</title>
  <meta http-equiv="refresh" content="0; url={safe_target}" />
  <link rel="canonical" href="{safe_target}" />
  <script>location.replace({json.dumps(target_rel)});</script>
</head>
<body>
  <p>Redirecting to <a href="{safe_target}">{safe_title}</a>...</p>
</body>
</html>
""",
        encoding="utf-8",
    )


def _validate_safe_output_dir(output_abs: Path) -> None:
    """Refuse to delete repository source directories or unrelated non-empty paths."""
    protected = (REPO_ROOT.resolve(), GUIDE_DIR.resolve(), PYTHON_SRC.resolve())
    for p in protected:
        if output_abs == p or p.is_relative_to(output_abs):
            msg = f"Refusing unsafe output overlapping source tree: {output_abs}"
            raise ValueError(msg)
    if (output_abs / ".git").exists() or (output_abs / "_quarto.yml").exists():
        msg = (
            f"Refusing to overwrite repository or Quarto source directory: {output_abs}"
        )
        raise ValueError(msg)
    if output_abs.exists():
        if not output_abs.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {output_abs}")
        entries = list(output_abs.iterdir())
        has_site_marker = (
            (output_abs / ".nojekyll").is_file()
            or (output_abs / "advisor-schema.json").is_file()
            or (output_abs / "search.json").is_file()
        )
        if entries and not has_site_marker:
            msg = (
                f"Refusing to delete non-empty directory without docs build markers: "
                f"{output_abs}"
            )
            raise ValueError(msg)


def build_site(output_dir: Path, *, site_url: str, cname: str | None) -> None:
    output_abs = output_dir.resolve()
    _validate_safe_output_dir(output_abs)
    sync_advisor_assets()
    sync_research_catalog_files()
    wasm_dir = GUIDE_DIR / "assets" / "wasm"
    build_wasm_assets(wasm_dir, verify=True)
    quarto_bin = shutil.which("quarto")
    if not quarto_bin:
        raise RuntimeError("quarto CLI not found on PATH.")

    if output_abs.exists():
        shutil.rmtree(output_abs)
    output_abs.parent.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)

    cmd = [
        quarto_bin,
        "render",
        str(GUIDE_DIR),
        "--output-dir",
        str(output_abs),
    ]
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)

    # Emit machine-readable agent endpoints
    raw_catalog = load_advisor_raw_dict()
    (output_abs / "advisor-schema.json").write_text(
        json.dumps(raw_catalog, indent=2) + "\n",
        encoding="utf-8",
    )

    catalog = load_advisor_catalog()
    preset_bundle = {
        "schema_version": catalog.schema_version,
        "presets": [
            advise_configuration(preset=p.id).model_dump() for p in catalog.presets
        ],
    }
    (output_abs / "advisor-presets.json").write_text(
        json.dumps(preset_bundle, indent=2) + "\n",
        encoding="utf-8",
    )

    llms_txt, llms_full_txt = _build_llms_txt(site_url)
    (output_abs / "llms.txt").write_text(llms_txt, encoding="utf-8")
    (output_abs / "llms-full.txt").write_text(llms_full_txt, encoding="utf-8")

    # GitHub Pages markers & legacy route redirects
    (output_abs / ".nojekyll").write_text("", encoding="utf-8")
    if cname:
        (output_abs / "CNAME").write_text(f"{cname.strip()}\n", encoding="utf-8")

    _write_redirect_stub(
        output_abs / "documentation" / "index.html",
        "../index.html",
        "PerfectHash User Guide",
    )
    _write_redirect_stub(
        output_abs / "functions" / "index.html",
        "../hash-functions.html",
        "Curated Hash Functions",
    )
    _write_redirect_stub(
        output_abs / "when-not-to-use.html",
        "when-to-use.html#sec-when-not-to-use",
        "When & When Not to Use PerfectHash",
    )
    _write_redirect_stub(
        output_abs / "benchmark.html",
        "benchmark/",
        "Mobile & WebAssembly Benchmark",
    )
    _write_redirect_stub(
        output_abs / "research.html",
        "research/",
        "Research, Lineage & Novel Contributions",
    )

    for sub_index in (
        output_abs / "benchmark" / "index.html",
        output_abs / "research" / "index.html",
    ):
        if sub_index.is_file():
            sub_html = sub_index.read_text(encoding="utf-8")
            sub_html = sub_html.replace(
                'src="assets/site-analytics.js"',
                'src="../assets/site-analytics.js"',
            )
            sub_index.write_text(sub_html, encoding="utf-8")

    stage_all_research_assets(output_abs)


def check_site(output_dir: Path) -> None:
    """Validate rendered HTML chapters, internal relative links, and JSON endpoints."""
    output_abs = output_dir.resolve()
    required_files = [
        "index.html",
        "install.html",
        "quickstart.html",
        "advisor.html",
        "benchmark/index.html",
        "benchmark.html",
        "research/index.html",
        "research.html",
        "when-to-use.html",
        "when-not-to-use.html",
        "algorithms.html",
        "hash-functions.html",
        "key-widths.html",
        "checked-lookups.html",
        "cache-locality.html",
        "offline-codegen.html",
        "online-jit.html",
        "python-guide.html",
        "cuda-gpu.html",
        "strings-and-prefixes.html",
        "playbooks.html",
        "examples-databases.html",
        "examples-ai-llm.html",
        "examples-net-hft.html",
        "examples-hpc-systems.html",
        "agent-guide.html",
        "reference.html",
        "glossary.html",
        "advisor-schema.json",
        "advisor-presets.json",
        "llms.txt",
        "llms-full.txt",
        ".nojekyll",
        "assets/advisor-data.js",
        "assets/comic-mono.css",
        "assets/fonts/ComicMonoNerdFontComplete.woff2",
        "assets/fonts/ComicMonoBoldNerdFontComplete.woff2",
        "assets/fonts/ComicMonoNerdFontComplete.ttf",
        "assets/fonts/ComicMonoBoldNerdFontComplete.ttf",
        "assets/fonts/ibm-plex-sans-latin-wght-normal.woff2",
        "assets/ph-advisor.js",
        "assets/ph-advisor.css",
        "assets/ph-benchmark.js",
        "assets/ph-benchmark.css",
        "assets/ph-tooltips.css",
        "assets/ph-tooltips.js",
        "assets/ph-research.css",
        "assets/ph-research.js",
        "assets/research-data.js",
        "pdf-viewer/web/viewer.html",
        "pdf-viewer/web/local-config.js",
        "pdf-viewer/build/pdf.mjs",
        "pdf-viewer/build/pdf.worker.mjs",
        "assets/wasm/perfecthash-core.wasm",
        "assets/wasm/perfecthash-aot-fixtures.wasm",
        "assets/wasm/perfecthash-wasm.mjs",
        "assets/wasm/rawdog-wasm-jit.mjs",
        "assets/wasm/benchmark-worker.mjs",
        "assets/wasm/fixtures/manifest.json",
        "assets/wasm/fixtures/HologramWorld-31016.keys",
        "assets/wasm/fixtures/mshtml-37209.keys",
        "assets/site-analytics.js",
    ]
    missing = [rel for rel in required_files if not (output_abs / rel).is_file()]
    if missing:
        raise RuntimeError(f"Rendered site is missing required artifacts: {missing}")

    # Validate JSON endpoints
    schema = json.loads(
        (output_abs / "advisor-schema.json").read_text(encoding="utf-8")
    )
    presets = json.loads(
        (output_abs / "advisor-presets.json").read_text(encoding="utf-8")
    )
    if len(schema.get("questions", [])) != 9:
        raise RuntimeError("advisor-schema.json does not contain 9 questions.")
    if len(presets.get("presets", [])) < 12:
        raise RuntimeError(
            "advisor-presets.json has fewer than 12 preset recommendations."
        )

    # Validate advisor and benchmark host mount markers
    advisor_html = (output_abs / "advisor.html").read_text(encoding="utf-8")
    if "data-ph-advisor" not in advisor_html:
        raise RuntimeError("advisor.html is missing data-ph-advisor mount container.")
    bench_page_html = (output_abs / "benchmark" / "index.html").read_text(
        encoding="utf-8"
    )
    if "data-ph-benchmark" not in bench_page_html:
        raise RuntimeError(
            "benchmark/index.html is missing data-ph-benchmark mount container."
        )
    research_page_html = (output_abs / "research" / "index.html").read_text(
        encoding="utf-8"
    )
    if "data-ph-research" not in research_page_html:
        raise RuntimeError(
            "research/index.html is missing data-ph-research mount container."
        )

    # Validate hardened PDF.js viewer overlay, staged primary PDFs, and code exhibits
    viewer_html = (output_abs / "pdf-viewer" / "web" / "viewer.html").read_text(
        encoding="utf-8"
    )
    if 'src="local-config.js"' not in viewer_html:
        raise RuntimeError("pdf-viewer/web/viewer.html is missing local-config.js.")
    if "connect-src 'self' blob: data:;" not in viewer_html:
        raise RuntimeError(
            "pdf-viewer/web/viewer.html is missing self-only connect-src CSP."
        )

    papers_manifest = load_papers_manifest()
    for paper_id in sorted(papers_manifest.get("papers", {})):
        pdf_file = output_abs / "research" / "papers" / f"{paper_id}.pdf"
        if not pdf_file.is_file() or not pdf_file.read_bytes()[:5].startswith(b"%PDF-"):
            raise RuntimeError(f"Missing or invalid staged research PDF: {pdf_file}")

    exhibits_raw = json.loads(EXHIBITS_MANIFEST_PATH.read_text(encoding="utf-8"))
    exhibit_files: list[Path] = []
    for ex in exhibits_raw.get("exhibits", []):
        ex_file = output_abs / "research" / "exhibits" / f"{ex['id']}.html"
        if not ex_file.is_file():
            raise RuntimeError(f"Missing staged research code exhibit: {ex_file}")
        exhibit_files.append(ex_file)

    # Verify GA4 loader is included once on every guide page and omitted on redirects
    analytics_pattern = re.compile(
        r"""<script\b[^>]*\ssrc=["']([^"']*site-analytics\.js)["']"""
    )
    for ex_file in exhibit_files:
        if analytics_pattern.findall(ex_file.read_text(encoding="utf-8")):
            rel_ex = ex_file.relative_to(output_abs)
            raise RuntimeError(
                f"Standalone iframe exhibit {rel_ex} must not load tracker."
            )

    redirect_files = {
        (output_abs / "when-not-to-use.html").resolve(),
        (output_abs / "benchmark.html").resolve(),
        (output_abs / "research.html").resolve(),
        (output_abs / "documentation" / "index.html").resolve(),
        (output_abs / "functions" / "index.html").resolve(),
    }
    for redir in sorted(redirect_files):
        if not redir.is_file():
            rel_redir = redir.relative_to(output_abs)
            raise RuntimeError(f"Missing redirect stub: {rel_redir}")
        if analytics_pattern.findall(redir.read_text(encoding="utf-8")):
            rel_redir = redir.relative_to(output_abs)
            raise RuntimeError(f"Redirect stub {rel_redir} must not load tracker.")

    # Fail on any unresolved Quarto cross-references and index HTML anchor IDs
    xref_pattern = re.compile(r"\?@(?:sec|tbl|fig|eq)-[A-Za-z0-9_-]+")
    id_pattern = re.compile(r'\bid="([^"]+)"')
    html_ids: dict[Path, set[str]] = {}
    unresolved_xrefs: list[str] = []
    all_html_files = [
        *sorted(output_abs.glob("*.html")),
        output_abs / "benchmark" / "index.html",
        output_abs / "research" / "index.html",
    ]
    for html_file in all_html_files:
        text = html_file.read_text(encoding="utf-8")
        rel_html = html_file.relative_to(output_abs)
        expected_analytics = (
            "../assets/site-analytics.js"
            if len(rel_html.parts) > 1
            else "assets/site-analytics.js"
        )
        if html_file.resolve() not in redirect_files and analytics_pattern.findall(
            text
        ) != [expected_analytics]:
            raise RuntimeError(
                f"{rel_html} must load {expected_analytics} exactly once."
            )
        html_ids[html_file.resolve()] = set(id_pattern.findall(text))
        for xref in xref_pattern.findall(text):
            unresolved_xrefs.append(f"{rel_html}: {xref}")
    if unresolved_xrefs:
        sample = ", ".join(unresolved_xrefs[:10])
        raise RuntimeError(f"Unresolved Quarto cross-references: {sample}")

    # Check internal relative hrefs and #fragment targets across rendered HTML files
    href_pattern = re.compile(r'href="([^"]+)"')
    broken: list[str] = []
    for html_file in all_html_files:
        text = html_file.read_text(encoding="utf-8")
        rel_html = html_file.relative_to(output_abs)
        for match in href_pattern.finditer(text):
            raw_href = match.group(1)
            if raw_href.startswith(
                ("http://", "https://", "mailto:", "javascript:", "data:")
            ):
                continue
            path_and_query, _, frag = raw_href.partition("#")
            href = path_and_query.partition("?")[0]
            # Allow external gh-pages /create/ companion route
            if href.rstrip("/") in {"create", "./create", "/create", "../create"}:
                continue
            resolved = (
                html_file.resolve() if not href else (html_file.parent / href).resolve()
            )
            if resolved.is_dir():
                resolved = (resolved / "index.html").resolve()
            if not resolved.exists():
                broken.append(f"{rel_html} -> {raw_href}")
            elif frag and resolved in html_ids and frag not in html_ids[resolved]:
                broken.append(f"{rel_html} -> {raw_href} (missing #{frag})")

    # Verify advisor_data.json preset doc_path targets as well
    for preset in schema.get("presets", []):
        doc_path = preset.get("doc_path", "")
        if not doc_path:
            continue
        rel_path, _, frag = doc_path.partition("#")
        target = (output_abs / rel_path).resolve()
        if not target.is_file():
            broken.append(f"advisor-schema.json ({preset.get('id')}) -> {doc_path}")
        elif frag and target in html_ids and frag not in html_ids[target]:
            pid = preset.get("id")
            broken.append(
                f"advisor-schema.json ({pid}) -> {doc_path} (missing #{frag})"
            )

    if broken:
        sample = ", ".join(broken[:10])
        raise RuntimeError(
            f"Broken relative links in rendered site ({len(broken)}): {sample}"
        )

    # Public confidentiality firewall across rendered research artifacts and LLM bundles
    public_scan_targets = [
        output_abs / "research" / "index.html",
        output_abs / "assets" / "research-data.js",
        output_abs / "llms.txt",
        output_abs / "llms-full.txt",
        *exhibit_files,
    ]
    for scan_path in public_scan_targets:
        bad = FORBIDDEN_PUBLIC_TERMS.search(scan_path.read_text(encoding="utf-8"))
        if bad:
            rel_scan = scan_path.relative_to(output_abs)
            raise RuntimeError(
                f"Forbidden confidential term {bad.group(0)!r} in {rel_scan}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=GUIDE_DIR / "_site",
        help="Destination directory for rendered HTML site.",
    )
    parser.add_argument(
        "--site-url",
        default="https://perfecthash.trent.me",
        help="Canonical public site URL for llms.txt links.",
    )
    parser.add_argument(
        "--cname",
        default="perfecthash.trent.me",
        help="Custom domain written to CNAME (pass empty string to omit).",
    )
    parser.add_argument(
        "--sync-only",
        action="store_true",
        help="Only regenerate advisor-data.js without rendering Quarto.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only validate an already-rendered output directory.",
    )
    args = parser.parse_args()

    if args.sync_only:
        target = sync_advisor_assets()
        cat_path, js_path = sync_research_catalog_files()
        print(
            f"Synced {target.relative_to(REPO_ROOT)}, "
            f"{cat_path.relative_to(REPO_ROOT)}, and "
            f"{js_path.relative_to(REPO_ROOT)}"
        )
        return 0

    try:
        if not args.check_only:
            build_site(
                args.output,
                site_url=args.site_url,
                cname=args.cname or None,
            )
        check_site(args.output)
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(f"Verified PerfectHash docs site at {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
