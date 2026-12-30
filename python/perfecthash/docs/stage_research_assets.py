# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Content-addressed research PDF, PDF.js, and code-exhibit staging for docs.

Follows the cuPhoton documentation asset architecture:
- Keeps large binary PDFs and the Mozilla PDF.js distribution out of both `main`
  and the `gh-pages` Git branch (`research-assets.json` records externalized
  build outputs on `gh-pages`, while GitHub Actions Pages deploys the complete
  assembled tree on the same origin at `https://perfecthash.trent.me/`).
- Authenticates every staged PDF and the PDF.js bundle by exact SHA-256 digest
  before exposing bytes in the rendered site.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any

if __package__:
    from .._repo import resolve_repo_root
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from perfecthash._repo import resolve_repo_root

REPO_ROOT = resolve_repo_root()
GUIDE_DIR = REPO_ROOT / "docs" / "guide"
PAPERS_MANIFEST_PATH = GUIDE_DIR / "research" / "papers.json"
EXHIBITS_MANIFEST_PATH = GUIDE_DIR / "research" / "exhibits.json"
BLOG_MEDIA_MANIFEST_PATH = GUIDE_DIR / "blog" / "media.json"
PDFJS_OVERLAY_DIR = GUIDE_DIR / "assets" / "pdf-viewer-overlay"

PERFECTHASH_REPOSITORY = "tpn/perfecthash"
ASSET_RELEASES = ("docs-research-assets",)
RESEARCH_ARCHIVE_MANIFEST = "research-assets.json"
_RESTORE_MARKER = ".perfecthash-restored.json"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def digest_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _default_cache_dir() -> Path:
    override = os.environ.get("PERFECTHASH_RESEARCH_CACHE")
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".cache" / "perfecthash" / "research-assets").resolve()


def _default_pdfs_dir() -> Path | None:
    override = os.environ.get("PERFECTHASH_PDFS_DIR")
    if override:
        cand = Path(override).expanduser().resolve()
        return cand if cand.is_dir() else None
    cand = (Path.home() / "src" / "pdfs").resolve()
    return cand if cand.is_dir() else None


def _asset_name(digest: str) -> str:
    if not SHA256_RE.fullmatch(digest):
        raise ValueError(f"Expected 64-hex SHA-256 digest, got: {digest!r}")
    return f"sha256-{digest}"


def _curl_download(url: str, destination: Path, *, fresh: bool = False) -> bool:
    target_url = f"{url}?verify={time.time_ns()}" if fresh else url
    result = subprocess.run(
        [
            "curl",
            "--silent",
            "--show-error",
            "--fail",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--retry",
            "3",
            "--connect-timeout",
            "20",
            "--max-time",
            "300",
            "--write-out",
            "%{http_code}",
            "--output",
            str(destination),
            target_url,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 22 and result.stdout.strip() == "404":
        return False
    if result.returncode != 0:
        return False
    return destination.is_file() and destination.stat().st_size > 0


def get_blob(
    digest: str,
    destination: Path,
    *,
    local_candidates: list[Path] | None = None,
    fallback_urls: list[str] | None = None,
) -> None:
    """Authenticate and materialize a content-addressed asset at `destination`."""
    name = _asset_name(digest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if (
        destination.is_file()
        and not destination.is_symlink()
        and digest_file(destination) == digest
    ):
        return

    cache_dir = _default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_blob = cache_dir / name

    for candidate in [*(local_candidates or []), cache_blob]:
        if candidate.is_file() and digest_file(candidate) == digest:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent, delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
            try:
                shutil.copyfile(candidate, tmp_path)
                if candidate != cache_blob and not cache_blob.is_file():
                    with tempfile.NamedTemporaryFile(
                        dir=cache_dir, delete=False
                    ) as ctmp:
                        ctmp_path = Path(ctmp.name)
                    shutil.copyfile(tmp_path, ctmp_path)
                    ctmp_path.replace(cache_blob)
                tmp_path.replace(destination)
                return
            finally:
                tmp_path.unlink(missing_ok=True)

    release_urls = [
        f"https://github.com/{PERFECTHASH_REPOSITORY}/releases/download/{tag}/{name}"
        for tag in reversed(ASSET_RELEASES)
    ]
    all_urls = [*release_urls, *(fallback_urls or [])]

    mismatch_errors: list[str] = []
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        incoming = Path(scratch) / "incoming"
        for url in all_urls:
            if _curl_download(url, incoming) or _curl_download(
                url, incoming, fresh=True
            ):
                actual = digest_file(incoming)
                if actual != digest:
                    incoming.unlink(missing_ok=True)
                    mismatch_errors.append(f"{url} (expected {digest}, got {actual})")
                    continue
                with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as ctmp:
                    ctmp_path = Path(ctmp.name)
                shutil.copyfile(incoming, ctmp_path)
                ctmp_path.replace(cache_blob)
                incoming.replace(destination)
                return

    if mismatch_errors:
        raise ValueError(
            f"SHA-256 mismatch across sources for {name}: {mismatch_errors}"
        )
    raise FileNotFoundError(
        f"Unable to resolve verified research asset {name} from cache or {all_urls}"
    )


def load_papers_manifest(manifest_path: Path = PAPERS_MANIFEST_PATH) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing papers manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"Unsupported papers.json schema in {manifest_path}")
    return data


def load_blog_media_manifest(
    manifest_path: Path = BLOG_MEDIA_MANIFEST_PATH,
) -> dict[str, Any]:
    """Load content-addressed external blog media manifest (`blog/media.json`)."""
    if not manifest_path.is_file():
        return {"schema_version": 1, "files": {}}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"Unsupported blog/media.json schema in {manifest_path}")
    files = data.get("files", {})
    if not isinstance(files, dict):
        raise ValueError(f"Expected 'files' mapping in {manifest_path}")
    return data


def stage_blog_media(
    target_root: Path,
    manifest: dict[str, Any] | None = None,
) -> list[Path]:
    """Materialize SHA-256-verified externalized blog images into `target_root`."""
    blog_manifest = manifest if manifest is not None else load_blog_media_manifest()
    root_abs = target_root.resolve()
    staged: list[Path] = []
    for rel_path, rec in sorted(blog_manifest.get("files", {}).items()):
        rel_obj = Path(rel_path)
        if (
            not rel_path.startswith("blog/")
            or rel_obj.is_absolute()
            or ".." in rel_obj.parts
        ):
            raise ValueError(f"Unsafe blog media path in manifest: {rel_path!r}")
        expected_sha = rec["sha256"]
        dest = (root_abs / rel_obj).resolve()
        if not dest.is_relative_to(root_abs):
            raise ValueError(f"Escaped blog media destination: {dest}")
        local_src = (GUIDE_DIR / rel_obj).resolve()
        local_cands = [local_src] if local_src != dest and local_src.is_file() else []
        get_blob(expected_sha, dest, local_candidates=local_cands)
        staged.append(dest)
    return staged


def _transform_pdfjs_viewer_html(raw_html: str) -> str:
    """Apply hardened local-config and self-only CSP patch to upstream viewer.html."""
    old_title = "<title>PDF.js viewer</title>"
    new_title = (
        "<title>PerfectHash Research Document Viewer</title>\n"
        '    <meta name="robots" content="noindex,nofollow,noarchive" />'
    )
    if old_title not in raw_html:
        raise RuntimeError("Upstream PDF.js viewer.html missing expected <title> tag.")
    patched = raw_html.replace(old_title, new_title, 1)

    old_csp = "connect-src * blob: data:;"
    new_csp = "connect-src 'self' blob: data:;"
    if old_csp not in patched:
        raise RuntimeError(
            "Upstream PDF.js viewer.html missing expected connect-src CSP directive."
        )
    patched = patched.replace(old_csp, new_csp, 1)

    old_viewer_script = '<script src="viewer.mjs" type="module"></script>'
    new_viewer_script = (
        '  <script src="local-config.js"></script>\n'
        '  <script src="viewer.mjs" type="module"></script>'
    )
    if old_viewer_script not in patched:
        raise RuntimeError(
            "Upstream PDF.js viewer.html missing expected viewer.mjs script tag."
        )
    patched = patched.replace(old_viewer_script, new_viewer_script, 1)
    return patched


def stage_pdfjs_viewer(output_abs: Path, manifest: dict[str, Any]) -> list[Path]:
    """Unpack verified Mozilla PDF.js v6.4.299 into `<output_abs>/pdf-viewer/`."""
    pdfjs_meta = manifest["pdfjs"]
    expected_sha = pdfjs_meta["sha256"]
    url = pdfjs_meta["url"]

    cache_zip = _default_cache_dir() / _asset_name(expected_sha)
    get_blob(
        expected_sha,
        cache_zip,
        fallback_urls=[url],
    )

    viewer_root = output_abs / "pdf-viewer"
    if viewer_root.exists():
        shutil.rmtree(viewer_root)
    viewer_root.mkdir(parents=True, exist_ok=True)

    staged_files: list[Path] = []
    with zipfile.ZipFile(cache_zip, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel_name = info.filename.lstrip("/")
            if not rel_name or ".." in Path(rel_name).parts:
                raise ValueError(f"Unsafe path in PDF.js archive: {info.filename}")
            # Omit bulky sourcemaps and upstream sample PDF
            if rel_name.endswith((".map", "compressed.tracemonkey-pldi-09.pdf")):
                continue
            dest = (viewer_root / rel_name).resolve()
            if not dest.is_relative_to(viewer_root.resolve()):
                raise ValueError(f"Escaped destination path: {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            payload = zf.read(info)
            if rel_name == "web/viewer.html":
                patched_text = _transform_pdfjs_viewer_html(payload.decode("utf-8"))
                dest.write_text(patched_text, encoding="utf-8")
            else:
                dest.write_bytes(payload)
            staged_files.append(dest)

    local_cfg_src = PDFJS_OVERLAY_DIR / "web" / "local-config.js"
    if not local_cfg_src.is_file():
        raise FileNotFoundError(
            f"Missing PDF.js local-config.js overlay: {local_cfg_src}"
        )
    local_cfg_dst = viewer_root / "web" / "local-config.js"
    shutil.copyfile(local_cfg_src, local_cfg_dst)
    staged_files.append(local_cfg_dst)
    return staged_files


def stage_research_pdfs(output_abs: Path, manifest: dict[str, Any]) -> list[Path]:
    """Stage all SHA-256-verified PDFs into `<output_abs>/research/papers/<id>.pdf`."""
    pdfs_dir = _default_pdfs_dir()
    pdfs_repo = manifest["pdfs_repository"]
    pdfs_commit = manifest["pdfs_commit"]
    papers_out = output_abs / "research" / "papers"
    papers_out.mkdir(parents=True, exist_ok=True)

    staged: list[Path] = []
    for paper_id, rec in sorted(manifest["papers"].items()):
        if not re.fullmatch(r"[a-z0-9_]+", paper_id):
            raise ValueError(f"Invalid paper id: {paper_id!r}")
        expected_sha = rec["sha256"]
        rel_repo_path = rec["pdfs_repo_path"]
        encoded_path = "/".join(
            urllib.parse.quote(part, safe="") for part in rel_repo_path.split("/")
        )
        raw_url = f"https://raw.githubusercontent.com/{pdfs_repo}/{pdfs_commit}/{encoded_path}"
        local_cands = [pdfs_dir / rel_repo_path] if pdfs_dir is not None else []

        dest = papers_out / f"{paper_id}.pdf"
        get_blob(
            expected_sha,
            dest,
            local_candidates=local_cands,
            fallback_urls=[raw_url],
        )
        if not dest.read_bytes()[:5].startswith(b"%PDF-"):
            raise ValueError(f"Staged file is not a valid PDF: {dest}")
        staged.append(dest)
    return staged


_C_KEYWORDS = frozenset(
    {
        "if",
        "else",
        "for",
        "while",
        "do",
        "switch",
        "case",
        "default",
        "break",
        "continue",
        "return",
        "static",
        "inline",
        "const",
        "extern",
        "typedef",
        "struct",
        "union",
        "enum",
        "sizeof",
        "goto",
        "register",
        "volatile",
        "constexpr",
        "template",
        "typename",
        "namespace",
        "class",
        "public",
        "private",
        "auto",
        "bool",
        "true",
        "false",
        "nullptr",
        "__device__",
        "__global__",
        "__host__",
        "__forceinline__",
        "__shared__",
        "__restrict__",
        "fn",
        "pub",
        "let",
        "mut",
        "impl",
        "use",
        "mod",
        "match",
        "unsafe",
        "where",
        "final",
        "package",
        "import",
        "throws",
        "new",
        "this",
        "super",
    }
)

_C_TYPES = frozenset(
    {
        "void",
        "int",
        "unsigned",
        "long",
        "short",
        "char",
        "float",
        "double",
        "size_t",
        "uintptr_t",
        "int32_t",
        "int64_t",
        "uint8_t",
        "uint16_t",
        "uint32_t",
        "uint64_t",
        "__uint128_t",
        "u8",
        "u16",
        "u32",
        "u64",
        "u128",
        "usize",
        "isize",
        "ULONG",
        "ULONGLONG",
        "USHORT",
        "BYTE",
        "PBYTE",
        "BOOLEAN",
        "HRESULT",
        "VOID",
        "PGRAPH",
        "cmph_uint32",
        "cmph_uint8",
        "__m128i",
        "__m256i",
        "__m512i",
        "uint32x4_t",
        "uint64x2_t",
        "svuint64_t",
    }
)

_TOKEN_RE = re.compile(
    r"/\*[\s\S]*?\*/|//[^\n]*|#[a-zA-Z_]\w*|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'"
    r"|\b0x[0-9a-fA-F]+(?:u|U|ull|ULL|ul|UL)?\b|\b\d+(?:\.\d+)?(?:u|U|ull|ULL|ul|UL)?\b"
    r"|\b[A-Za-z_]\w*\b|[+\-*/%&|^~!<>=?:;,.()[\]{}]+|\s+|."
)


def _highlight_code_html(code: str, start_line: int = 1) -> str:
    lines: list[str] = [""]
    pos = 0
    for match in _TOKEN_RE.finditer(code):
        tok = match.group(0)
        end_idx = match.end()
        cls = ""
        if not tok.isspace():
            if tok.startswith(("//", "/*")):
                cls = "cmt"
            elif tok.startswith("#"):
                cls = "pp"
            elif tok.startswith(('"', "'")):
                cls = "str"
            elif tok[0].isdigit():
                cls = "num"
            elif tok in _C_KEYWORDS:
                cls = "kw"
            elif tok in _C_TYPES:
                cls = "ty"
            elif re.fullmatch(r"[A-Z][A-Z0-9_]{2,}", tok):
                cls = "cn"
            elif tok[0].isalpha() or tok[0] == "_":
                lookahead = code[end_idx : end_idx + 8]
                if re.match(r"^\s*\(", lookahead):
                    cls = "fn"
            else:
                cls = "op"
        parts = tok.split("\n")
        for idx, chunk in enumerate(parts):
            if idx > 0:
                lines.append("")
            if not chunk:
                continue
            esc = html.escape(chunk, quote=False)
            lines[-1] += f'<span class="t-{cls}">{esc}</span>' if cls else esc
        pos = end_idx
    if pos < len(code):
        lines[-1] += html.escape(code[pos:], quote=False)

    rendered = []
    for offset, line_html in enumerate(lines):
        ln = start_line + offset
        rendered.append(
            f'<span class="ex-line"><span class="ex-ln">{ln}</span>{line_html}</span>'
        )
    return "".join(rendered)


def stage_code_exhibits(
    output_abs: Path,
    exhibits_path: Path = EXHIBITS_MANIFEST_PATH,
) -> list[Path]:
    """Render standalone HTML code exhibits under `<output_abs>/research/exhibits/`."""
    if not exhibits_path.is_file():
        return []
    raw = json.loads(exhibits_path.read_text(encoding="utf-8"))
    exhibits = raw.get("exhibits", [])
    exhibits_dir = output_abs / "research" / "exhibits"
    exhibits_dir.mkdir(parents=True, exist_ok=True)

    staged: list[Path] = []
    for ex in exhibits:
        ex_id = ex["id"]
        if not re.fullmatch(r"[a-z0-9_-]+", ex_id):
            raise ValueError(f"Invalid exhibit id: {ex_id!r}")
        title = html.escape(ex["title"])
        eyebrow = html.escape(ex.get("eyebrow", "Forensic Code Exhibit"))
        summary_html = ex.get("summary_html", "")
        repo_url = ex.get("repo_url", "")
        repo_label = html.escape(ex.get("repo_label", "Open Repository on GitHub"))

        blocks_html = []
        for blk in ex.get("blocks", []):
            b_title = html.escape(blk["title"])
            b_meta = html.escape(blk.get("meta", ""))
            b_note = blk.get("note_html", "")
            b_url = blk.get("source_url", "")
            b_start = int(blk.get("start_line", 1))
            b_code_html = _highlight_code_html(
                blk["code"].rstrip("\n"), start_line=b_start
            )
            src_link = (
                f'<a class="ex-src-link" href="{html.escape(b_url, quote=True)}" '
                f'target="_blank" rel="noopener noreferrer">View source &nearr;</a>'
                if b_url
                else ""
            )
            note_div = f'<div class="ex-note">{b_note}</div>' if b_note else ""
            blocks_html.append(f"""<section class="ex-block">
  <header class="ex-block-hdr">
    <div>
      <h2>{b_title}</h2>
      {f'<span class="ex-meta">{b_meta}</span>' if b_meta else ''}
    </div>
    {src_link}
  </header>
  {note_div}
  <pre class="ex-pre"><code>{b_code_html}</code></pre>
</section>""")

        repo_btn = (
            f'<a class="ex-repo-btn" href="{html.escape(repo_url, quote=True)}" '
            f'target="_blank" rel="noopener noreferrer">{repo_label} &nearr;</a>'
            if repo_url
            else ""
        )

        page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="robots" content="noindex" />
  <title>{title} | PerfectHash Code Exhibit</title>
  <link rel="stylesheet" href="../../assets/comic-mono.css" />
  <style>
    :root {{
      --bg: #ffffff;
      --panel: #f6f8fa;
      --hdr: #eef2f6;
      --fg: #1b2430;
      --muted: #52637a;
      --border: #d0d7de;
      --accent: #0b7285;
      --accent-hover: #075969;
      --code-bg: #f8fafc;
      --ln: #94a3b8;
      --cmt: #52637a;
      --kw: #9d174d;
      --ty: #0b7285;
      --fn: #1d4ed8;
      --num: #b45309;
      --cn: #7c2d12;
      --pp: #be123c;
      --str: #15803d;
      --op: #475569;
    }}
    html[data-theme="dark"] {{
      --bg: #0f141b;
      --panel: #161d27;
      --hdr: #1c2430;
      --fg: #e6edf3;
      --muted: #9fb0c3;
      --border: #2d3848;
      --accent: #38bdf8;
      --accent-hover: #7dd3fc;
      --code-bg: #0d1117;
      --ln: #59677a;
      --cmt: #7ec699;
      --kw: #ff79c6;
      --ty: #8be9fd;
      --fn: #7dd3fc;
      --num: #bd93f9;
      --cn: #ffb86c;
      --pp: #ffe4b5;
      --str: #f1fa8c;
      --op: #cbd5e1;
    }}
    @media (prefers-color-scheme: dark) {{
      html:not([data-theme="light"]) {{
        --bg: #0f141b;
        --panel: #161d27;
        --hdr: #1c2430;
        --fg: #e6edf3;
        --muted: #9fb0c3;
        --border: #2d3848;
        --accent: #38bdf8;
        --code-bg: #0d1117;
        --ln: #59677a;
        --cmt: #7ec699;
        --kw: #ff79c6;
        --ty: #8be9fd;
        --fn: #7dd3fc;
        --num: #bd93f9;
        --cn: #ffb86c;
        --pp: #ffe4b5;
        --str: #f1fa8c;
        --op: #cbd5e1;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 1.15rem 1.25rem 2rem;
      background: var(--bg);
      color: var(--fg);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 0.91rem;
      line-height: 1.58;
    }}
    .ex-top {{
      padding-bottom: 0.9rem;
      margin-bottom: 1rem;
      border-bottom: 1px solid var(--border);
    }}
    .ex-eyebrow {{
      font-size: 0.75rem;
      font-weight: 700;
      color: var(--accent);
      letter-spacing: 0.01em;
    }}
    .ex-top-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      justify-content: space-between;
      gap: 0.6rem;
      margin-top: 0.18rem;
    }}
    h1 {{
      margin: 0;
      font-size: 1.18rem;
      line-height: 1.28;
    }}
    a, a:visited {{
      color: var(--accent);
      text-decoration-thickness: 1.5px;
      text-underline-offset: 0.16em;
    }}
    a:hover, a:focus-visible {{
      color: var(--accent-hover);
    }}
    .ex-repo-btn, .ex-src-link {{
      color: var(--accent);
      text-decoration: none;
      font-size: 0.8rem;
      font-weight: 650;
    }}
    .ex-repo-btn:hover, .ex-src-link:hover {{
      color: var(--accent-hover);
      text-decoration: underline;
    }}
    .ex-summary {{
      margin-top: 0.55rem;
      color: var(--fg);
    }}
    .ex-summary p {{ margin: 0 0 0.5rem; }}
    .ex-summary p:last-child {{ margin-bottom: 0; }}
    code {{
      font-family: "Comic Mono NF", "Comic Mono", Monaco, monospace;
      font-size: 0.84em;
      background: var(--panel);
      padding: 0.08rem 0.3rem;
      border-radius: 4px;
    }}
    .ex-block {{
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      margin-bottom: 1.05rem;
      background: var(--panel);
    }}
    .ex-block-hdr {{
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      justify-content: space-between;
      gap: 0.5rem;
      padding: 0.65rem 0.9rem;
      background: var(--hdr);
      border-bottom: 1px solid var(--border);
    }}
    .ex-block-hdr h2 {{
      margin: 0;
      font-size: 0.93rem;
    }}
    .ex-meta {{
      display: block;
      font-family: "Comic Mono NF", "Comic Mono", Monaco, monospace;
      font-size: 0.74rem;
      color: var(--muted);
      margin-top: 0.12rem;
    }}
    .ex-note {{
      padding: 0.65rem 0.9rem;
      font-size: 0.85rem;
      border-bottom: 1px solid var(--border);
      background: var(--bg);
    }}
    .ex-note p {{ margin: 0 0 0.45rem; }}
    .ex-note p:last-child {{ margin-bottom: 0; }}
    .ex-note a {{ color: var(--accent); }}
    .ex-pre {{
      margin: 0;
      padding: 0.75rem 0.9rem;
      background: var(--code-bg);
      overflow-x: auto;
      font-family: "Comic Mono NF", "Comic Mono", Monaco, monospace;
      font-size: 0.8rem;
      line-height: 1.55;
      tab-size: 4;
    }}
    .ex-pre code {{
      background: transparent;
      padding: 0;
      font-size: inherit;
      display: block;
    }}
    .ex-line {{
      display: block;
      white-space: pre;
      min-height: 1.55em;
    }}
    .ex-ln {{
      display: inline-block;
      width: 2.5rem;
      margin-right: 0.85rem;
      text-align: right;
      color: var(--ln);
      user-select: none;
    }}
    .t-cmt {{ color: var(--cmt); font-style: italic; }}
    .t-kw {{ color: var(--kw); font-weight: 700; }}
    .t-ty {{ color: var(--ty); font-weight: 700; }}
    .t-fn {{ color: var(--fn); }}
    .t-num {{ color: var(--num); }}
    .t-cn {{ color: var(--cn); font-weight: 700; }}
    .t-pp {{ color: var(--pp); font-weight: 700; }}
    .t-str {{ color: var(--str); }}
    .t-op {{ color: var(--op); }}
  </style>
  <script>
    (function () {{
      function syncTheme() {{
        try {{
          if (window.parent && window.parent !== window) {{
            const pDoc = window.parent.document;
            const isDark =
              pDoc.body.classList.contains("quarto-dark") ||
              pDoc.documentElement.getAttribute("data-bs-theme") === "dark";
            document.documentElement.setAttribute(
              "data-theme",
              isDark ? "dark" : "light"
            );
            return;
          }}
        }} catch (_err) {{}}
        const q = new URLSearchParams(window.location.search).get("theme");
        if (q === "dark" || q === "light") {{
          document.documentElement.setAttribute("data-theme", q);
        }}
      }}
      syncTheme();
      window.addEventListener("message", function (ev) {{
        if (ev.origin === window.location.origin && ev.data && ev.data.phTheme) {{
          document.documentElement.setAttribute("data-theme", ev.data.phTheme);
        }}
      }});
    }})();
  </script>
</head>
<body>
  <header class="ex-top">
    <div class="ex-eyebrow">{eyebrow}</div>
    <div class="ex-top-row">
      <h1>{title}</h1>
      {repo_btn}
    </div>
    <div class="ex-summary">{summary_html}</div>
  </header>
  {''.join(blocks_html)}
</body>
</html>
"""
        dest = exhibits_dir / f"{ex_id}.html"
        dest.write_text(page_html, encoding="utf-8")
        staged.append(dest)
    return staged


def stage_all_research_assets(output_abs: Path) -> dict[str, list[Path]]:
    """Stage Mozilla PDF.js, verified research PDFs, blog media, and code exhibits."""
    manifest = load_papers_manifest()
    pdfjs_files = stage_pdfjs_viewer(output_abs, manifest)
    pdf_files = stage_research_pdfs(output_abs, manifest)
    exhibit_files = stage_code_exhibits(output_abs)
    blog_files = stage_blog_media(output_abs)
    return {
        "pdfjs": pdfjs_files,
        "papers": pdf_files,
        "exhibits": exhibit_files,
        "blog_media": blog_files,
    }


def _archive_roots(source: Path, destination: Path) -> tuple[Path, Path]:
    src = source.resolve()
    dst = destination.resolve()
    if src.is_relative_to(dst) or dst.is_relative_to(src):
        raise ValueError(f"Archive and site directories overlap: {src}, {dst}")
    return src, dst


def split_gh_pages_archive(rendered_site: Path, gh_pages_docs: Path) -> Path:
    """Copy text docs to `gh_pages_docs` and record binaries in `research-assets.json`.

    Matches cuPhoton's `retain_notebooks` design so `origin/gh-pages` never
    accumulates ~90 MiB of PDF/PDF.js binary blobs in Git clone history, while
    `rendered_site` remains complete for `actions/upload-pages-artifact`.
    """
    rendered_abs, docs_abs = _archive_roots(rendered_site, gh_pages_docs)
    docs_abs.mkdir(parents=True, exist_ok=True)
    # Neither copy2 nor the manifest writer should follow an existing link.
    for entry in docs_abs.rglob("*"):
        if (
            entry.is_symlink()
            or not entry.resolve().is_relative_to(docs_abs)
            or (entry.is_file() and entry.stat().st_nlink > 1)
        ):
            raise ValueError(f"Unsafe archive destination: {entry}")

    blog_external = set(load_blog_media_manifest().get("files", {}).keys())
    external_files: dict[str, str] = {}
    for path in sorted(rendered_abs.rglob("*")):
        if path.is_dir():
            continue
        rel = path.relative_to(rendered_abs).as_posix()
        if rel == _RESTORE_MARKER:
            continue
        is_external_binary = (
            rel.startswith("pdf-viewer/")
            or (rel.startswith("research/papers/") and rel.endswith(".pdf"))
            or rel in blog_external
            or (
                rel.startswith("blog/")
                and path.suffix.lower()
                in {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm"}
            )
        )
        if is_external_binary:
            external_files[rel] = digest_file(path)
            continue
        dest = docs_abs / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)

    manifest_out = docs_abs / RESEARCH_ARCHIVE_MANIFEST
    payload = json.dumps(
        {"schema": 1, "files": external_files}, indent=2, sort_keys=True
    )
    manifest_out.write_text(f"{payload}\n", encoding="utf-8")
    return manifest_out


def _restored_inventory(root: Path) -> str:
    """Identify exactly the tree written by a successful restore."""
    entries: dict[str, str | None] = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Unsafe restored site path: {path}")
        rel = path.relative_to(root).as_posix()
        if rel == _RESTORE_MARKER:
            continue
        if path.is_dir():
            entries[rel] = None
        elif path.is_file():
            entries[rel] = digest_file(path)
        else:
            raise ValueError(f"Unexpected restored site entry: {path}")
    return json.dumps({"schema": 1, "entries": entries}, sort_keys=True)


def restore_gh_pages_archive(gh_pages_docs: Path, output_site: Path) -> Path:
    """Reassemble a complete Pages site from `gh_pages_docs` + `research-assets.json`.

    Mirrors cuPhoton's `restore_notebooks`: copies the archived text tree, resolves
    each declared external binary (`pdf-viewer/**` and `research/papers/*.pdf`), and
    verifies every file's SHA-256 against `research-assets.json`.
    """
    docs_abs, out_abs = _archive_roots(gh_pages_docs, output_site)
    if out_abs.exists() and any(out_abs.iterdir()):
        marker = out_abs / _RESTORE_MARKER
        if (
            marker.is_symlink()
            or not marker.is_file()
            or marker.read_text(encoding="utf-8") != _restored_inventory(out_abs)
        ):
            raise ValueError(
                f"Refusing to replace unrelated or modified site: {out_abs}"
            )

    # Keep the previous site until all incoming assets have been verified.
    out_abs.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_abs.parent) as tmp:
        site = Path(tmp) / "site"
        site.mkdir()
        _restore_archive_files(docs_abs, site)
        with (site / _RESTORE_MARKER).open("x", encoding="utf-8") as stream:
            stream.write(_restored_inventory(site))
        if out_abs.exists():
            shutil.rmtree(out_abs)
        site.rename(out_abs)
    return out_abs


def _restore_archive_files(docs_abs: Path, out_abs: Path) -> None:
    manifest_in = docs_abs / RESEARCH_ARCHIVE_MANIFEST
    if manifest_in.is_symlink() or not manifest_in.is_file():
        raise FileNotFoundError(f"Missing external asset manifest: {manifest_in}")
    archive_meta = json.loads(manifest_in.read_text(encoding="utf-8"))
    if not isinstance(archive_meta, dict) or archive_meta.get("schema") != 1:
        raise ValueError(
            f"Unsupported {RESEARCH_ARCHIVE_MANIFEST} schema in {manifest_in}"
        )
    expected_files = archive_meta.get("files")
    if not isinstance(expected_files, dict):
        raise ValueError(f"Expected a files mapping in {manifest_in}")

    for path in sorted(docs_abs.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected link in archive: {path}")
        if path.is_dir():
            continue
        rel = path.relative_to(docs_abs).as_posix()
        if rel == RESEARCH_ARCHIVE_MANIFEST:
            continue
        dest = out_abs / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)

    unresolved: list[str] = []
    for rel, expected_digest in sorted(expected_files.items()):
        relative = Path(rel)
        if relative.anchor or ".." in relative.parts or not relative.parts:
            raise ValueError(
                f"Unsafe relative path in {RESEARCH_ARCHIVE_MANIFEST}: {rel}"
            )
        if not isinstance(expected_digest, str):
            raise ValueError(f"Expected SHA-256 digest for {rel}")
        restored = (out_abs / relative).resolve()
        if not restored.is_relative_to(out_abs):
            raise ValueError(
                f"Escaped destination path in {RESEARCH_ARCHIVE_MANIFEST}: {rel}"
            )
        try:
            get_blob(expected_digest, restored)
        except FileNotFoundError:
            unresolved.append(rel)

    if unresolved:
        papers_manifest = load_papers_manifest()
        if any(r.startswith("pdf-viewer/") for r in unresolved):
            stage_pdfjs_viewer(out_abs, papers_manifest)
        if any(r.startswith("research/papers/") for r in unresolved):
            stage_research_pdfs(out_abs, papers_manifest)

    for rel, expected_digest in sorted(expected_files.items()):
        restored = (out_abs / rel).resolve()
        if not restored.is_relative_to(out_abs) or not restored.is_file():
            raise FileNotFoundError(f"Restored site missing externalized asset: {rel}")
        actual_digest = digest_file(restored)
        if actual_digest != expected_digest:
            raise ValueError(
                f"Digest mismatch restoring {rel}: "
                f"expected {expected_digest}, got {actual_digest}"
            )


def upload_release_blobs(tag: str = ASSET_RELEASES[-1]) -> int:
    """Upload `sha256-<digest>` research blobs to content-addressed GitHub Release."""
    manifest = load_papers_manifest()
    pdfs_dir = _default_pdfs_dir()
    cache_dir = _default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)

    blobs: list[tuple[str, Path]] = []
    pdfjs_sha = manifest["pdfjs"]["sha256"]
    pdfjs_cache = cache_dir / _asset_name(pdfjs_sha)
    get_blob(pdfjs_sha, pdfjs_cache, fallback_urls=[manifest["pdfjs"]["url"]])
    blobs.append((pdfjs_sha, pdfjs_cache))

    for _paper_id, rec in sorted(manifest["papers"].items()):
        sha = rec["sha256"]
        rel = rec["pdfs_repo_path"]
        dest_cache = cache_dir / _asset_name(sha)
        local_cands = [pdfs_dir / rel] if pdfs_dir is not None else []
        encoded_path = "/".join(
            urllib.parse.quote(part, safe="") for part in rel.split("/")
        )
        raw_url = (
            f"https://raw.githubusercontent.com/{manifest['pdfs_repository']}/"
            f"{manifest['pdfs_commit']}/{encoded_path}"
        )
        get_blob(sha, dest_cache, local_candidates=local_cands, fallback_urls=[raw_url])
        blobs.append((sha, dest_cache))

    blog_manifest = load_blog_media_manifest()
    for rel_path, rec in sorted(blog_manifest.get("files", {}).items()):
        sha = rec["sha256"]
        dest_cache = cache_dir / _asset_name(sha)
        local_src = GUIDE_DIR / rel_path
        local_cands = [local_src] if local_src.is_file() else []
        get_blob(sha, dest_cache, local_candidates=local_cands)
        blobs.append((sha, dest_cache))

    # Query existing assets on the release in one API call
    existing_res = subprocess.run(
        [
            "gh",
            "release",
            "view",
            tag,
            "--repo",
            PERFECTHASH_REPOSITORY,
            "--json",
            "assets",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    existing_names: set[str] = set()
    if existing_res.returncode == 0:
        for asset in json.loads(existing_res.stdout).get("assets", []):
            existing_names.add(asset.get("name", ""))

    uploaded = 0
    seen_digests: set[str] = set()
    for sha, blob_path in blobs:
        if sha in seen_digests:
            continue
        seen_digests.add(sha)
        name = _asset_name(sha)
        if name in existing_names:
            continue
        subprocess.run(
            [
                "gh",
                "release",
                "upload",
                tag,
                str(blob_path),
                "--repo",
                PERFECTHASH_REPOSITORY,
            ],
            check=True,
        )
        uploaded += 1
    print(
        f"Verified {len(seen_digests)} blobs on {PERFECTHASH_REPOSITORY}@{tag} "
        f"({uploaded} newly uploaded)."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output",
        type=Path,
        help="Rendered site directory to stage assets into.",
    )
    ap.add_argument(
        "--split-archive",
        nargs=2,
        metavar=("RENDERED_SITE", "GH_PAGES_DOCS"),
        type=Path,
        help="Copy text site into GH_PAGES_DOCS and write research-assets.json.",
    )
    ap.add_argument(
        "--restore-archive",
        nargs=2,
        metavar=("GH_PAGES_DOCS", "OUTPUT_SITE"),
        type=Path,
        help="Restore complete site from GH_PAGES_DOCS + research-assets.json.",
    )
    ap.add_argument(
        "--upload-release",
        action="store_true",
        help="Upload missing sha256-<digest> blobs to docs-research-assets release.",
    )
    args = ap.parse_args()

    if not any(vars(args).values()):
        ap.error(
            "Specify --output, --split-archive, --restore-archive or --upload-release"
        )
    return run(**vars(args))


def run(
    *,
    output: Path | None,
    split_archive: tuple[Path, Path] | None,
    restore_archive: tuple[Path, Path] | None,
    upload_release: bool,
) -> int:
    """Share archive and staging operations between argparse and Typer."""
    if upload_release:
        return upload_release_blobs()
    if split_archive:
        rendered, gh_docs = split_archive
        out = split_gh_pages_archive(rendered, gh_docs)
        print(f"Wrote external asset manifest: {out}")
        return 0
    if restore_archive:
        gh_docs, out_site = restore_archive
        restored = restore_gh_pages_archive(gh_docs, out_site)
        print(f"Restored and verified complete site: {restored}")
        return 0
    if output:
        res = stage_all_research_assets(output.resolve())
        print(
            f"Staged PDF.js ({len(res['pdfjs'])} files), "
            f"{len(res['papers'])} papers, and {len(res['exhibits'])} code exhibits."
        )
        return 0
    raise ValueError("Specify the site output or an archive operation.")


if __name__ == "__main__":
    raise SystemExit(main())
