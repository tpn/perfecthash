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
from urllib.parse import quote, urljoin

from perfecthash.advisor import (
    advise_configuration,
    load_advisor_catalog,
    load_advisor_raw_dict,
)

from .._repo import resolve_repo_root
from ..dev.wasm_build import build_wasm_assets
from .build_benchmarks_data import (
    build_benchmarks_search_entries,
    render_benchmarks_markdown_for_llms,
    sync_benchmarks_assets,
)
from .build_research_catalog import (
    FORBIDDEN_PUBLIC_TERMS,
    build_research_search_entries,
    render_research_markdown_for_llms,
    sync_research_catalog_files,
)
from .code_viewer import RepoCodeIndex, annotate_page_html
from .diagrams import DIAGRAM_LLM_SUMMARIES, sync_diagram_assets
from .research_tooltips import RESEARCH_TOOLTIPS
from .stage_research_assets import (
    EXHIBITS_MANIFEST_PATH,
    digest_file,
    load_blog_media_manifest,
    load_papers_manifest,
    stage_all_research_assets,
    stage_blog_media,
)

REPO_ROOT = resolve_repo_root()
GUIDE_DIR = REPO_ROOT / "docs" / "guide"
PYTHON_SRC = REPO_ROOT / "python"
DEFAULT_OUTPUT = GUIDE_DIR / "_site"
DEFAULT_SITE_URL = "https://perfecthash.trent.me"
DEFAULT_CNAME = "perfecthash.trent.me"


def sync_advisor_assets() -> Path:
    """Write advisor-data.js from python/perfecthash/advisor_data.json."""
    raw = load_advisor_raw_dict()
    assets_dir = GUIDE_DIR / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    target = assets_dir / "advisor-data.js"
    payload = json.dumps(raw, indent=2, sort_keys=False)
    content = (
        "// Auto-generated from advisor_data.json by perfecthash.docs.site.\n"
        "// Run `ph docs sync` after updates.\n"
        f"globalThis.PERFECTHASH_ADVISOR_CATALOG = {payload};\n"
    )
    target.write_text(content, encoding="utf-8")
    return target


_RAW_HTML_BLOCK_RE = re.compile(r"```\{=html\}\n.*?\n```\n?", re.DOTALL)
_QUARTO_DIV_RE = re.compile(r"^:::+.*$", re.MULTILINE)
_DIAGRAM_INCLUDE_RE = re.compile(
    r"^\{\{<\s*include\s+[^\s>]*diagrams/(_[\w-]+\.qmd)\s*>\}\}\s*$",
    re.MULTILINE,
)
_REL_LINK_RE = re.compile(r"\]\(([\w./-]+)\.(?:qmd|html)([?#][^)]+)?\)")
_REL_DIR_LINK_RE = re.compile(r"\]\(((?:\.\.?/)*[\w.-]+(?:/[\w.-]+)*/)([?#][^)]+)?\)")
_REL_ASSET_LINK_RE = re.compile(
    r"\]\(((?:\.\.?/)*[\w.-]+(?:/[\w.-]+)*\.(?:txt|json))([?#][^)]+)?\)"
)


def _clean_llm_url(base_url: str, rel_target: str, suffix: str) -> str:
    resolved = urljoin(base_url + "/", rel_target + ".html")
    if resolved.endswith("/index.html"):
        resolved = resolved.removesuffix("index.html")
    return f"{resolved}{suffix}"


def _clean_qmd_for_llm(text: str, base_url: str) -> str:
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            text = text[end + 5 :]
    text = _RAW_HTML_BLOCK_RE.sub("", text)
    text = _DIAGRAM_INCLUDE_RE.sub(
        lambda m: DIAGRAM_LLM_SUMMARIES.get(m[1], ""),
        text,
    )
    text = _QUARTO_DIV_RE.sub("", text)
    text = _REL_LINK_RE.sub(
        lambda m: f"]({_clean_llm_url(base_url, m[1], m[2] or '')})",
        text,
    )
    text = _REL_DIR_LINK_RE.sub(
        lambda m: f"]({urljoin(base_url + '/', m[1])}{m[2] or ''})",
        text,
    )
    text = _REL_ASSET_LINK_RE.sub(
        lambda m: f"]({urljoin(base_url + '/', m[1])}{m[2] or ''})",
        text,
    )
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# Preserve the original reading order and task-oriented labels.
_CURATED_TITLES = {
    "index.qmd": "Home & Execution Model Overview",
    "install/index.qmd": "Install and Build Profiles",
    "quickstart/index.qmd": "Five-Minute Quickstart",
    "advisor/index.qmd": "Interactive Configuration Advisor",
    "benchmarks/index.qmd": "Benchmarks & SOTA Performance Explorer",
    "demo/index.qmd": (
        "Live Demo (Interactive WebAssembly Solver & On-Device Benchmark)"
    ),
    "research/index.qmd": "Research, Lineage & Novel Contributions Hub (1960-2026)",
    "blog/index.qmd": "PerfectHash Engineering Blog",
    "user-guide/when-to-use/index.qmd": (
        "When & When Not to Use PerfectHash (SOTA Wins & Alternatives)"
    ),
    "user-guide/algorithms/index.qmd": (
        "Algorithms and Table Layouts (CHM01, CHM02, FastRange, CompactPilot)"
    ),
    "user-guide/hash-functions/index.qmd": "Curated Hash Functions and Odd Seed Rules",
    "user-guide/key-widths/index.qmd": "Key Widths and Injective 64/128-bit Downsizing",
    "user-guide/checked-lookups/index.qmd": (
        "Pure Perfect Hash vs. Exact Membership Verification"
    ),
    "user-guide/cache-locality/index.qmd": "Cache-Locality Search (--FindBestGraph)",
    "user-guide/offline-codegen/index.qmd": (
        "Offline CLI and Generated C/C++17/Rust/Binary Artifacts"
    ),
    "user-guide/online-jit/index.qmd": (
        "Online Runtime and RawDog / LLVM JIT (C & C++17)"
    ),
    "user-guide/python-guide/index.qmd": (
        "Python CLI (ph) and Programmatic API (build_table)"
    ),
    "user-guide/cuda-gpu/index.qmd": "CUDA GPU Solving and Device Lookups",
    "user-guide/strings-and-prefixes/index.qmd": (
        "Byte Strings and Prefix Matching (PhString & PhPrefix)"
    ),
    "user-guide/scope-and-bolt/index.qmd": (
        "Live Execution Waterfalls & Temporal Code Layout (ph scope & ph bolt)"
    ),
    "examples/index.qmd": "Examples Overview & 18-Workload Matrix",
    "examples/databases/index.qmd": "Examples: Databases & GPU Joins",
    "examples/ai-llm/index.qmd": "Examples: LLM Tokenizers & Inference Kernels",
    "examples/net-hft/index.qmd": "Examples: Networking (IPv6/XDP), HFT & FPGA RTL",
    "examples/hpc-systems/index.qmd": (
        "Examples: HPC Sparse/k-mers, Game Engines & Persistent Mmap"
    ),
    "api/agent-guide/index.qmd": "Agent & Automation Integration",
    "api/reference/index.qmd": "CLI Flag, Header, and Error Reference",
    "glossary/index.qmd": "Glossary of Terms, Metrics (K*, bpk, II), and SOTA Notation",
}


def _chapter_title(source: Path) -> str:
    """Read a plain Quarto front-matter title or Markdown level-one heading."""
    text = source.read_text(encoding="utf-8")
    if text.startswith("---\n"):
        meta, _, text = text[4:].partition("\n---")
        for key in ("title", "pagetitle"):
            match = re.search(rf"^{key}:[ \t]*(.+)$", meta, re.MULTILINE)
            if match:
                return match[1].strip().strip("\"'")
    heading = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    if heading:
        return re.sub(r"\s+\{[^}]+\}\s*$", "", heading[1]).strip()
    return source.stem.replace("-", " ").title()


def _chapters() -> list[tuple[str, str, Path]]:
    """Discover source chapters, excluding Quarto partials and build caches."""
    sources = {}
    for source in GUIDE_DIR.rglob("*.qmd"):
        rel = source.relative_to(GUIDE_DIR)
        if not any(part.startswith((".", "_")) for part in rel.parts):
            sources[rel.as_posix()] = source
    chapters = []
    for name in [*_CURATED_TITLES, *sorted(sources.keys() - _CURATED_TITLES.keys())]:
        if name not in sources:
            continue
        source = sources[name]
        title = _CURATED_TITLES.get(name) or _chapter_title(source)
        href = Path(name).with_suffix(".html").as_posix()
        if href == "index.html":
            href = ""
        elif href.endswith("/index.html"):
            href = href.removesuffix("index.html")
        chapters.append((href, title, source))
    return chapters


def _build_llms_txt(site_url: str) -> tuple[str, str]:
    catalog = load_advisor_catalog()
    base = site_url.rstrip("/")

    chapters = _chapters()

    plat_cnt = 21
    gpu_cnt = 15
    usecase_cnt = 15
    paper_cnt = len(load_papers_manifest()["papers"])
    bench_json = GUIDE_DIR / "benchmarks" / "data.json"
    if not bench_json.is_file():
        from . import build_benchmarks_data

        bench_json = build_benchmarks_data.BENCHMARKS_DATA_JSON_PATH
    if bench_json.is_file():
        try:
            raw_bench = json.loads(bench_json.read_text(encoding="utf-8"))
            meta = raw_bench.get("meta") if isinstance(raw_bench, dict) else None
            if isinstance(meta, dict):
                plat_cnt = int(meta.get("platform_count") or plat_cnt)
                gpu_cnt = int(meta.get("gpu_count") or gpu_cnt)
                usecase_cnt = int(meta.get("usecase_count") or usecase_cnt)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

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
            f"([When & When Not to Use PerfectHash]({base}/user-guide/when-to-use/))"
        ),
        (
            "- Ahead-of-time C/C++17/Rust/binary/RTL codegen: "
            "`PerfectHashCreate` / `ph create` "
            f"([Offline CLI & Codegen]({base}/user-guide/offline-codegen/))"
        ),
        (
            "- Runtime in-memory x86-64/ARM64 RawDog or LLVM JIT: "
            "`PerfectHashOnlineJit.h` "
            f"([Online Runtime & JIT]({base}/user-guide/online-jit/))"
        ),
        (
            "- Python in-process native tables: `perfecthash.build_table()` "
            f"([Python CLI & API]({base}/user-guide/python-guide/))"
        ),
        (
            "- ~2.68 bits/key minimal perfect hashing & full-entropy 64-bit keys: "
            "`CompactPilot` / `pilot_mphf` "
            f"([Algorithms & Table Layouts]({base}/user-guide/algorithms/))"
        ),
        (
            "- Smooth ~2.10N sizing without 4x power-of-two cliffs (zero-key safe): "
            "`--UseFastRange` "
            f"([Algorithms & Table Layouts]({base}/user-guide/algorithms/))"
        ),
        (
            "- Rejecting non-member queries (`UINT32_MAX` on miss): slot-ordered "
            "`OrderedKeys` & `PhOnlineJitLookupExact32/64` "
            f"([Exact Membership]({base}/user-guide/checked-lookups/))"
        ),
        (
            "- 64-bit & 128-bit UUID/IPv6/GUID projection: `PhDownsizeKeys128` "
            f"([Key Widths & Downsizing]({base}/user-guide/key-widths/))"
        ),
        (
            "- Byte strings & longest-prefix BPE tokenizers: `PhString` / `PhPrefix` "
            f"([Strings & Prefixes]({base}/user-guide/strings-and-prefixes/))"
        ),
        (
            "- GPU solving (`Chm02`) & zero-copy CUDA device tables: "
            "`PerfectHashCudaDeviceView.cuh` "
            f"([CUDA GPU Solving & Lookup]({base}/user-guide/cuda-gpu/))"
        ),
        (
            "- Cache-line & GPU-sector graph search: `--FindBestGraph` "
            f"([Cache-Locality Search]({base}/user-guide/cache-locality/))"
        ),
        (
            "- Definitions of K* (break-even pass count), bpk, CHM peeling, "
            "CompactPilot, RawDog JIT, and SOTA baselines: "
            f"[Glossary & Notation]({base}/glossary/)"
        ),
        (
            "- 1960-2026 perfect hashing & fast hash function literature, "
            f"{paper_cnt} primary PDFs, OpenAlex citation lineage, CMPH/nbperf code "
            "autopsies, heat-mapped SOTA benchmarks, 15 novel PerfectHash "
            "contributions, and candid SOTA engineering boundaries: "
            f"[Research, Lineage & Novel Contributions]({base}/research/)"
        ),
        (
            f"- Cross-architecture CPU leaderboards ({plat_cnt} platforms), "
            "SIMD/HashKeys scaling, multi-core & multi-GPU solving, "
            f"{gpu_cnt}-GPU CUDA CompactPilot vs. cuco::static_map crossovers, "
            "head-to-head SOTA matrices, candid engineering boundaries, and "
            f"{usecase_cnt} workload comparisons including Windows unwind lookup. "
            f"[Benchmarks & SOTA Performance Explorer]({base}/benchmarks/)"
        ),
        (
            "- Engineering dispatches, deep-dive autopsies, and multi-agent "
            "retrospectives: "
            f"[PerfectHash Engineering Blog]({base}/blog/)"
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
            f"[Preset link]({base}/advisor/?preset={p.id})"
        )

    full_lines = [*llms_lines, "", "---", ""]
    for href, title, qmd_path in chapters:
        if href == "research/":
            body = render_research_markdown_for_llms(base)
        elif href == "benchmarks/":
            body = render_benchmarks_markdown_for_llms()
        else:
            chapter_base = (base + "/" + href).rsplit("/", 1)[0]
            body = _clean_qmd_for_llm(
                qmd_path.read_text(encoding="utf-8"), chapter_base
            )
        full_lines.extend([f"# {title} ({base}/{href})", "", body, "", "---", ""])

    return "\n".join(llms_lines) + "\n", "\n".join(full_lines) + "\n"


_RAW_GUIDE = "https://raw.githubusercontent.com/tpn/perfecthash/main/docs/guide/"
_REDIRECT_RE = re.compile(r"""<meta\b[^>]*\bhttp-equiv\s*=\s*["']refresh["']""", re.I)
_ASSET_RE = re.compile(r"""(<[a-z][^<>]*?\s(?:src|href)\s*=\s*["'])assets/""", re.I)
_TITLE_RE = re.compile(
    r"""<header\b[^>]*\bid=["']title-block-header["'][^>]*>.*?</header>""",
    re.DOTALL,
)
_LANDING_OPEN_RE = re.compile(
    r"""<div\b[^>]*\bclass=["'][^"']*\bph-landing\b[^"']*["'][^>]*>"""
)
_RESEARCH_MOUNT_RE = re.compile(r"""<div\b[^>]*\bdata-ph-research\b[^>]*>""")
_BENCHMARKS_MOUNT_RE = re.compile(r"""<div\b[^>]*\bdata-ph-benchmarks-hub\b[^>]*>""")
_SEARCH_OPTIONS_RE = re.compile(
    r"""<script\b[^>]*\bid=["']quarto-search-options["'][^>]*>(.*?)</script>""",
    re.DOTALL,
)
_HEADER_RE = re.compile(
    r"""<header\b[^>]*\bid=["']quarto-header["'][^>]*>.*?</header>""",
    re.DOTALL,
)
_NAV_DEMO_LINK_RE = re.compile(
    r'(<a\b[^>]*\bclass=["\'])'
    r"([^\"']*\bnav-link\b(?![^\"']*\bph-nav-live-demo\b)[^\"']*)"
    r'(["\'][^>]*\bhref=["\'](?:\./|\.\./)*demo/(?:index\.html)?["\'])'
)
_NAV_DEMO_SELF_LINK_RE = re.compile(
    r'(<a\b[^>]*\bclass=["\'])'
    r"([^\"']*\bnav-link\b(?![^\"']*\bph-nav-live-demo\b)[^\"']*)"
    r'(["\'][^>]*\bhref=["\'](?:\./(?:index\.html)?|index\.html)["\'][^>]*>\s*'
    r'<span\b[^>]*\bclass=["\']menu-text["\'][^>]*>Live Demo</span>)'
)
_INDEX_HTML_HREF_RE = re.compile(
    r"""(\bhref=["'])(?!(?:[a-z][a-z0-9+.-]*:|//))"""
    r"""([^"'?#]*?/)?index\.html([?#][^"']*)?(["'])""",
    re.I,
)
_SITEMAP_INDEX_RE = re.compile(r"(?<=/)index\.html(?=</loc>)")
_CALLOUT = '<div class="ph-agent-source-callout"'
_EXCLUDED_CODE_VIEWER_PAGES = frozenset(
    {
        "index.html",
        "advisor/index.html",
        "demo/index.html",
        "benchmarks/index.html",
        "research/index.html",
        "blog/index.html",
    }
)


def _clean_search_href(href: str) -> str:
    path_part, sep, frag = href.partition("#")
    if path_part == "index.html":
        path_part = "./"
    elif path_part.endswith("/index.html"):
        path_part = path_part.removesuffix("index.html")
    return f"{path_part}{sep}{frag}" if sep else path_part


def _strip_index_html_href(match: re.Match[str]) -> str:
    prefix = match.group(2) or "./"
    suffix = match.group(3) or ""
    return f"{match.group(1)}{prefix}{suffix}{match.group(4)}"


def _is_guide_page(text: str, rel_html: Path) -> bool:
    return not (
        rel_html.as_posix().startswith(("pdf-viewer/", "research/exhibits/"))
        or _REDIRECT_RE.search(text)
    )


def _raw_source_url(rel_html: Path) -> str:
    return _RAW_GUIDE + quote(rel_html.with_suffix(".qmd").as_posix())


def _agent_callout_html(rel_posix: str, prefix: str, raw: str) -> str:
    if rel_posix == "research/index.html":
        body = (
            "  <strong>Agents:</strong> For a token-efficient plain-text or "
            "structured version of all four Research sections, read "
            f'<a href="{prefix}llms-full.txt"><code>llms-full.txt</code></a>, '
            f'<a href="{prefix}llms.txt"><code>llms.txt</code></a>, or '
            '<a href="catalog.json"><code>catalog.json</code></a>.\n'
        )
    elif rel_posix == "advisor/index.html":
        body = (
            "  <strong>Agents:</strong> For a token-efficient structured version "
            "of this configuration advisor, fetch "
            f'<a href="{prefix}advisor-presets.json">'
            "<code>advisor-presets.json</code></a>, "
            f'<a href="{prefix}advisor-schema.json">'
            "<code>advisor-schema.json</code></a>, "
            f'or <a href="{prefix}llms.txt"><code>llms.txt</code></a> '
            "(or run <code>ph advise --format json</code>).\n"
        )
    elif rel_posix == "benchmarks/index.html":
        body = (
            "  <strong>Agents:</strong> For a token-efficient plain-text or "
            "structured version of all benchmark tables, CPU/GPU fleets, SOTA "
            "comparisons, and use-case matchups, fetch "
            '<a href="data.json"><code>data.json</code></a>, '
            f'<a href="{prefix}llms-full.txt"><code>llms-full.txt</code></a>, '
            f'or <a href="{prefix}llms.txt"><code>llms.txt</code></a>.\n'
        )
    elif rel_posix == "demo/index.html":
        body = (
            "  <strong>Agents:</strong> For a more token-efficient plain-text "
            f'version of this Live Demo page, fetch the <a href="{raw}">raw '
            f'Quarto source</a> or read <a href="{prefix}llms.txt">'
            f'<code>llms.txt</code></a> and <a href="{prefix}llms-full.txt">'
            "<code>llms-full.txt</code></a>.\n"
        )
    else:
        body = (
            "  <strong>Agents:</strong> For a more token-efficient plain-text "
            f'version of this page, fetch the <a href="{raw}">raw Quarto source</a> '
            f'or read <a href="{prefix}llms.txt"><code>llms.txt</code></a>.\n'
        )
    return (
        f'\n{_CALLOUT} role="note" aria-label="Agent plain-text source">\n'
        f"{body}</div>\n"
    )


def _prepare_guide_html(text: str, rel_html: Path, site_url: str) -> str:
    """Fix nested asset URLs and add source links once, after Quarto renders."""
    if not _is_guide_page(text, rel_html):
        return text
    prefix = "../" * (len(rel_html.parts) - 1)
    if prefix:
        text = _ASSET_RE.sub(lambda m: f"{m[1]}{prefix}assets/", text)

    def _stamp_nav_demo(header_match: re.Match[str]) -> str:
        hdr = _NAV_DEMO_LINK_RE.sub(r"\1\2 ph-nav-live-demo\3", header_match[0])
        if rel_html.as_posix() == "demo/index.html":
            hdr = _NAV_DEMO_SELF_LINK_RE.sub(r"\1\2 ph-nav-live-demo\3", hdr)
        return hdr

    text = _HEADER_RE.sub(_stamp_nav_demo, text, count=1)
    text = _INDEX_HTML_HREF_RE.sub(_strip_index_html_href, text)

    raw = _raw_source_url(rel_html)
    base = html.escape(site_url.rstrip("/"), quote=True)
    links = [
        '<link rel="alternate" type="text/markdown" '
        f'title="Raw Quarto Markdown Source" href="{raw}" />',
        '<link rel="llms-txt" type="text/plain" '
        f'title="PerfectHash LLM Index" href="{base}/llms.txt" />',
        '<link rel="llms-full-txt" type="text/plain" '
        f'title="PerfectHash Full Documentation Corpus" href="{base}/llms-full.txt" />',
    ]
    head, end, rest = text.partition("</head>")
    if not end:
        raise RuntimeError(f"{rel_html} has no closing head tag.")
    text = (
        head + "".join(link + "\n" for link in links if link not in head) + end + rest
    )

    if _CALLOUT in text:
        return text
    main = re.search(r"<main\b[^>]*>", text)
    if not main:
        raise RuntimeError(f"{rel_html} has no main content element.")

    rel_posix = rel_html.as_posix()
    note = _agent_callout_html(rel_posix, prefix, raw)

    if rel_posix == "research/index.html":
        research_mount = _RESEARCH_MOUNT_RE.search(text, main.end())
        if research_mount:
            offset = research_mount.end()
            return text[:offset] + note + text[offset:]

    if rel_posix == "benchmarks/index.html":
        bench_mount = _BENCHMARKS_MOUNT_RE.search(text, main.end())
        if bench_mount:
            offset = bench_mount.end()
            return text[:offset] + note + text[offset:]

    title = _TITLE_RE.search(text, main.end())
    if title:
        offset = title.end()
    else:
        landing = _LANDING_OPEN_RE.search(text, main.end())
        offset = (landing or main).end()
    return text[:offset] + note + text[offset:]


def _check_guide_html(text: str, rel_html: Path) -> None:
    """Verify a chapter's source links against the precise source path."""
    if not _is_guide_page(text, rel_html):
        return
    source = GUIDE_DIR / rel_html.with_suffix(".qmd")
    if not source.is_file():
        raise RuntimeError(f"{rel_html} has no Quarto source at {source}.")
    head = re.search(r"<head\b[^>]*>(.*?)</head>", text, re.DOTALL)
    raw = _raw_source_url(rel_html)
    if not head or re.findall(
        r'<link rel="alternate" type="text/markdown"[^>]* href="([^"]+)"', head[1]
    ) != [raw]:
        raise RuntimeError(f"{rel_html} needs a Markdown alternate link to {raw}.")
    for rel in ("llms-txt", "llms-full-txt"):
        if head[1].count(f'<link rel="{rel}"') != 1:
            raise RuntimeError(f"{rel_html} needs exactly one {rel} link.")
    if text.count(_CALLOUT) != 1:
        raise RuntimeError(f"{rel_html} needs exactly one ph-agent-source-callout.")
    if _INDEX_HTML_HREF_RE.search(text):
        raise RuntimeError(f"{rel_html} still contains an uncleaned index.html href.")
    title_match = re.search(r"<title>(.*?)</title>", head[1], re.DOTALL)
    page_title = html.unescape(title_match[1]).strip() if title_match else ""
    if not page_title:
        raise RuntimeError(f"{rel_html} is missing a non-empty <title>.")
    if re.match(r"^index(?:\s+[\u2013\u2014|-]|$)", page_title, re.I):
        raise RuntimeError(
            f"{rel_html} has a placeholder index <title>: {page_title!r}."
        )
    if re.search(
        r"[|\u2013\u2014-]\s*PerfectHash\s*[|\u2013\u2014-]\s*PerfectHash$",
        page_title,
    ):
        raise RuntimeError(
            f"{rel_html} has a duplicated PerfectHash suffix in <title>: "
            f"{page_title!r}."
        )
    footer_blocks = re.findall(r"<footer\b[^>]*>(.*?)</footer>", text, re.DOTALL)
    if not any(
        '<a href="https://trent.me">Trent Nelson</a>' in block
        for block in footer_blocks
    ):
        raise RuntimeError(
            f"{rel_html} footer is missing the https://trent.me link on Trent Nelson."
        )


def _check_search_index_and_widget(
    output_abs: Path,
    guide_pages: list[Path],
    expected_chapters: set[str] | None = None,
) -> None:
    """Verify Quarto generated search.json and embedded the navbar textbox widget."""
    search_path = output_abs / "search.json"
    if not search_path.is_file():
        raise RuntimeError(f"Missing Quarto search index: {search_path}")
    entries = json.loads(search_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("search.json must be a non-empty JSON array.")
    indexed_pages: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("href"), str):
            raise RuntimeError("search.json contains an entry without a string href.")
        if "title" not in entry or "text" not in entry:
            raise RuntimeError(
                f"search.json entry {entry.get('href')!r} is missing title or text."
            )
        indexed_pages.add(entry["href"].split("#", 1)[0])

    chapters = (
        expected_chapters
        if expected_chapters is not None
        else {
            _clean_search_href(
                source.relative_to(GUIDE_DIR).with_suffix(".html").as_posix()
            )
            for _, _, source in _chapters()
        }
    )
    unindexed = sorted(chapters - indexed_pages)
    if unindexed:
        raise RuntimeError(
            f"search.json is missing rendered guide chapters: {unindexed}"
        )
    uncleaned = sorted(p for p in indexed_pages if p.endswith("index.html"))
    if uncleaned:
        raise RuntimeError(
            f"search.json contains uncleaned index.html hrefs: {uncleaned}"
        )

    for html_file in guide_pages:
        rel_html = html_file.relative_to(output_abs)
        text = html_file.read_text(encoding="utf-8")
        if 'id="quarto-search"' not in text:
            raise RuntimeError(f"{rel_html} is missing #quarto-search navbar mount.")
        opt_match = _SEARCH_OPTIONS_RE.search(text)
        if not opt_match:
            raise RuntimeError(f"{rel_html} is missing #quarto-search-options JSON.")
        opts = json.loads(opt_match.group(1))
        if opts.get("location") != "navbar" or opts.get("type") != "textbox":
            raise RuntimeError(
                f"{rel_html} must configure Quarto search with location='navbar' "
                f"and type='textbox' (got location={opts.get('location')!r}, "
                f"type={opts.get('type')!r})."
            )
        lang = opts.get("language")
        placeholder = (
            lang.get("search-text-placeholder", "").strip()
            if isinstance(lang, dict)
            else ""
        )
        if not placeholder:
            raise RuntimeError(
                f"{rel_html} has an empty search-text-placeholder in Quarto options."
            )


def _tooltip_keys(*, benchmark: bool = False) -> set[str]:
    keys = set(RESEARCH_TOOLTIPS)
    filenames = ["ph-glossary-tips.js"]
    if benchmark:
        # The benchmark registers its own terms only on its app page.
        filenames.append("ph-benchmark.js")
    for name in filenames:
        source = GUIDE_DIR / "assets" / name
        if not source.is_file():
            continue
        text = source.read_text(encoding="utf-8")
        if name == "ph-benchmark.js":
            text = text.partition("const TERM_TOOLTIPS = {")[2].partition("\n  };")[0]
        keys.update(re.findall(r"""["']([\w.-]+)["']\s*:\s*\{""", text))
    return keys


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
    sync_benchmarks_assets()
    sync_diagram_assets(GUIDE_DIR)
    stage_blog_media(GUIDE_DIR)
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

    # Enrich search.json for /research/ and /benchmarks/ with clean URLs
    search_json_path = output_abs / "search.json"
    if search_json_path.is_file():
        raw_entries = json.loads(search_json_path.read_text(encoding="utf-8"))
        if isinstance(raw_entries, list):
            filtered_entries = []
            for entry in raw_entries:
                if not isinstance(entry, dict):
                    continue
                base_href = _clean_search_href(str(entry.get("href", ""))).split(
                    "#", 1
                )[0]
                if base_href in {"research/", "benchmarks/"}:
                    continue
                cleaned = dict(entry)
                if isinstance(cleaned.get("href"), str):
                    cleaned["href"] = _clean_search_href(cleaned["href"])
                if isinstance(cleaned.get("objectID"), str):
                    cleaned["objectID"] = _clean_search_href(cleaned["objectID"])
                filtered_entries.append(cleaned)
            filtered_entries.extend(build_research_search_entries())
            filtered_entries.extend(build_benchmarks_search_entries())
            search_json_path.write_text(
                json.dumps(filtered_entries, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

    # Clean trailing index.html from Quarto sitemap.xml and listings.json
    sitemap_path = output_abs / "sitemap.xml"
    if sitemap_path.is_file():
        sitemap_text = sitemap_path.read_text(encoding="utf-8")
        sitemap_clean = _SITEMAP_INDEX_RE.sub("", sitemap_text)
        if sitemap_clean != sitemap_text:
            sitemap_path.write_text(sitemap_clean, encoding="utf-8")

    listings_path = output_abs / "listings.json"
    if listings_path.is_file():
        listings_raw = json.loads(listings_path.read_text(encoding="utf-8"))
        if isinstance(listings_raw, list):
            for entry in listings_raw:
                if not isinstance(entry, dict):
                    continue
                if isinstance(entry.get("listing"), str):
                    entry["listing"] = _clean_search_href(entry["listing"])
                if isinstance(entry.get("items"), list):
                    entry["items"] = [
                        _clean_search_href(item) if isinstance(item, str) else item
                        for item in entry["items"]
                    ]
            listings_path.write_text(
                json.dumps(listings_raw, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

    # GitHub Pages markers
    (output_abs / ".nojekyll").write_text("", encoding="utf-8")
    if cname:
        (output_abs / "CNAME").write_text(f"{cname.strip()}\n", encoding="utf-8")

    code_index = RepoCodeIndex(REPO_ROOT)
    for page in sorted(output_abs.rglob("*.html")):
        rel_html = page.relative_to(output_abs)
        text = page.read_text(encoding="utf-8")
        updated = _prepare_guide_html(text, rel_html, site_url)
        rel_posix = rel_html.as_posix()
        if _is_guide_page(updated, rel_html):
            prefix = "../" * (len(rel_html.parts) - 1)
            if rel_posix not in _EXCLUDED_CODE_VIEWER_PAGES:
                updated, _ = annotate_page_html(
                    updated, rel_html, code_index, asset_prefix=prefix
                )
            elif rel_posix == "blog/index.html":
                css_tag = (
                    f'<link rel="stylesheet" '
                    f'href="{prefix}assets/ph-code-viewer.css" />'
                )
                if "ph-code-viewer.css" not in updated:
                    h_pre, h_sep, h_tail = updated.partition("</head>")
                    if h_sep:
                        updated = f"{h_pre}{css_tag}\n{h_sep}{h_tail}"
        if updated != text:
            page.write_text(updated, encoding="utf-8")

    code_index.write_bundles(output_abs)
    stage_all_research_assets(output_abs)


def check_site(output_dir: Path) -> None:
    """Validate rendered HTML chapters, internal relative links, and JSON endpoints."""
    output_abs = output_dir.resolve()
    required_files = [
        *(
            source.relative_to(GUIDE_DIR).with_suffix(".html").as_posix()
            for _, _, source in _chapters()
        ),
        "advisor-schema.json",
        "advisor-presets.json",
        "search.json",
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
        "assets/ph-benchmarks.js",
        "assets/ph-benchmarks.css",
        "assets/benchmarks-data.js",
        "benchmarks/data.json",
        "assets/ph-image-lightbox.js",
        "assets/ph-code-viewer.css",
        "assets/ph-code-viewer.js",
        "assets/code-viewer/manifest.json",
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

    # Validate advisor and Live Demo host mount markers
    advisor_html = (output_abs / "advisor" / "index.html").read_text(encoding="utf-8")
    if "data-ph-advisor" not in advisor_html:
        raise RuntimeError(
            "advisor/index.html is missing data-ph-advisor mount container."
        )
    demo_page_html = (output_abs / "demo" / "index.html").read_text(encoding="utf-8")
    if "data-ph-benchmark" not in demo_page_html:
        raise RuntimeError(
            "demo/index.html is missing data-ph-benchmark mount container."
        )
    bench_hub_html = (output_abs / "benchmarks" / "index.html").read_text(
        encoding="utf-8"
    )
    if "data-ph-benchmarks-hub" not in bench_hub_html:
        raise RuntimeError(
            "benchmarks/index.html is missing data-ph-benchmarks-hub mount container."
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

    blog_manifest = load_blog_media_manifest()
    for rel_media, rec in sorted(blog_manifest.get("files", {}).items()):
        media_file = output_abs / rel_media
        if not media_file.is_file() or digest_file(media_file) != rec["sha256"]:
            raise RuntimeError(
                f"Missing or SHA-256 mismatched staged blog media: {media_file}"
            )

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

    # Fail on any unresolved Quarto cross-references and index HTML anchor IDs
    xref_pattern = re.compile(r"\?@(?:sec|tbl|fig|eq)-[A-Za-z0-9_-]+")
    id_pattern = re.compile(r'\bid="([^"]+)"')
    html_ids: dict[Path, set[str]] = {}
    unresolved_xrefs: list[str] = []
    all_html_files = sorted(output_abs.rglob("*.html"))
    link_pages = []
    tip_keys = _tooltip_keys()
    tip_pattern = re.compile(r"""<[^<>]*\sdata-ph-tip\s*=\s*["']([^"']*)["']""")
    for html_file in all_html_files:
        text = html_file.read_text(encoding="utf-8")
        rel_html = html_file.relative_to(output_abs)
        registry = (
            _tooltip_keys(benchmark=True)
            if rel_html.as_posix() == "demo/index.html"
            else tip_keys
        )
        missing_tips = set(tip_pattern.findall(text)) - registry
        if missing_tips:
            raise RuntimeError(
                f"Unknown tooltip keys in {rel_html}: {sorted(missing_tips)}"
            )
        if not _is_guide_page(text, rel_html):
            continue
        link_pages.append(html_file)
        _check_guide_html(text, rel_html)
        expected_analytics = (
            "../" * (len(rel_html.parts) - 1) + "assets/site-analytics.js"
        )
        if analytics_pattern.findall(text) != [expected_analytics]:
            raise RuntimeError(
                f"{rel_html} must load {expected_analytics} exactly once."
            )
        html_ids[html_file.resolve()] = set(id_pattern.findall(text))
        for xref in xref_pattern.findall(text):
            unresolved_xrefs.append(f"{rel_html}: {xref}")
    if unresolved_xrefs:
        sample = ", ".join(unresolved_xrefs[:10])
        raise RuntimeError(f"Unresolved Quarto cross-references: {sample}")

    _check_search_index_and_widget(output_abs, link_pages)

    # Verify sitemap.xml uses clean directory URLs
    sitemap_path = output_abs / "sitemap.xml"
    if sitemap_path.is_file() and _SITEMAP_INDEX_RE.search(
        sitemap_path.read_text(encoding="utf-8")
    ):
        raise RuntimeError("sitemap.xml contains uncleaned index.html URLs.")

    # Check internal relative hrefs and #fragment targets across rendered HTML files
    href_pattern = re.compile(r'href="([^"]+)"')
    broken: list[str] = []
    for html_file in link_pages:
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
        if target.is_dir():
            target = (target / "index.html").resolve()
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

    # All public HTML, including viewer, exhibits, code blobs and redirects.
    code_blob_files = sorted(
        (output_abs / "assets" / "code-viewer" / "blobs").glob("*.json")
    )
    public_scan_targets = [
        *all_html_files,
        *code_blob_files,
        output_abs / "assets" / "code-viewer" / "manifest.json",
        output_abs / "assets" / "research-data.js",
        output_abs / "assets" / "benchmarks-data.js",
        output_abs / "benchmarks" / "data.json",
        output_abs / "search.json",
        output_abs / "llms.txt",
        output_abs / "llms-full.txt",
    ]
    for scan_path in public_scan_targets:
        bad = FORBIDDEN_PUBLIC_TERMS.search(scan_path.read_text(encoding="utf-8"))
        if bad:
            rel_scan = scan_path.relative_to(output_abs)
            raise RuntimeError(
                f"Forbidden confidential term {bad.group(0)!r} in {rel_scan}"
            )

    if (GUIDE_DIR / "api").exists():
        from .inventory import check_api_coverage

        missing_api = check_api_coverage(GUIDE_DIR)
        if missing_api:
            raise RuntimeError(
                f"Undocumented API symbols ({len(missing_api)}): "
                + ", ".join(missing_api)
            )


def sync_assets() -> None:
    target = sync_advisor_assets()
    cat_path, js_path = sync_research_catalog_files()
    b_json, b_js = sync_benchmarks_assets()
    diagrams = sync_diagram_assets(GUIDE_DIR)
    staged_blog = stage_blog_media(GUIDE_DIR)
    print(
        f"Synced {target.relative_to(REPO_ROOT)}, "
        f"{cat_path.relative_to(REPO_ROOT)}, "
        f"{js_path.relative_to(REPO_ROOT)}, "
        f"{b_json.relative_to(REPO_ROOT)}, "
        f"{b_js.relative_to(REPO_ROOT)}, "
        f"{len(diagrams)} diagram partials, and "
        f"{len(staged_blog)} blog media files"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination directory for rendered HTML site.",
    )
    parser.add_argument(
        "--site-url",
        default=DEFAULT_SITE_URL,
        help="Canonical public site URL for llms.txt links.",
    )
    parser.add_argument(
        "--cname",
        default=DEFAULT_CNAME,
        help="Custom domain written to CNAME (pass empty string to omit).",
    )
    parser.add_argument(
        "--sync-only",
        action="store_true",
        help="Regenerate advisor and research data without rendering Quarto.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only validate an already-rendered output directory.",
    )
    args = parser.parse_args()

    if args.sync_only:
        sync_assets()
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
