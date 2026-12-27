from __future__ import annotations

import hashlib
import html
import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GUIDE_DIR = REPO_ROOT / "docs" / "guide"
RESEARCH_DIR = GUIDE_DIR / "research"
SCRIPTS_DIR = REPO_ROOT / "scripts"
HAS_REPO_TREE = RESEARCH_DIR.is_dir() and SCRIPTS_DIR.is_dir()

if HAS_REPO_TREE and str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


@pytest.mark.skipif(not HAS_REPO_TREE, reason="Requires full repository docs tree")
def test_research_catalog_parity_and_lineage_integrity() -> None:
    from build_research_catalog import (  # type: ignore[import-not-found]
        FORBIDDEN_PUBLIC_TERMS,
        build_catalog,
        render_research_markdown_for_llms,
    )

    catalog = build_catalog()
    disk_catalog = json.loads(
        (RESEARCH_DIR / "catalog.json").read_text(encoding="utf-8")
    )
    assert (
        catalog == disk_catalog
    ), "catalog.json is out of sync; run `python3 scripts/build_docs.py --sync-only`"

    js_text = (GUIDE_DIR / "assets" / "research-data.js").read_text(encoding="utf-8")
    prefix = "globalThis.PERFECTHASH_RESEARCH_DATA = "
    assert prefix in js_text
    js_payload = js_text.split(prefix, 1)[1].rstrip().rstrip(";")
    assert json.loads(js_payload) == catalog

    papers = catalog["papers"]
    assert len(papers) >= 75
    assert len(catalog["chronology"]) >= 45
    assert len(catalog["foundations"]) == 7
    assert len(catalog["novel"]) == 8
    assert len(catalog["tooltips"]) >= 80
    assert len(catalog["sota_matrix"]) >= 15

    # Verify symmetric backward/forward lineage links across View 1
    by_id = {item["id"]: item for item in catalog["chronology"]}
    for item in catalog["chronology"]:
        for parent_id in item.get("builds_upon", []):
            assert parent_id in by_id
            assert item["id"] in by_id[parent_id]["built_upon_by"]
        for child_id in item.get("built_upon_by", []):
            assert child_id in by_id
            assert item["id"] in by_id[child_id]["builds_upon"]

    # Verify LLM plain-text markdown rendering and confidentiality firewall
    llm_md = render_research_markdown_for_llms("https://perfecthash.trent.me")
    assert "## View 1: Chronological Progression" in llm_md
    assert "## View 2: Foundations PerfectHash Builds Upon" in llm_md
    assert "## View 3: Novel Contributions in PerfectHash" in llm_md
    assert FORBIDDEN_PUBLIC_TERMS.search(llm_md) is None
    assert "\u2014" not in llm_md


@pytest.mark.skipif(not HAS_REPO_TREE, reason="Requires full repository docs tree")
def test_papers_manifest_digests_and_page_bounds() -> None:
    from stage_research_assets import (  # type: ignore[import-not-found]
        SHA256_RE,
        load_papers_manifest,
    )

    manifest = load_papers_manifest()
    assert manifest["pdfs_repository"] == "tpn/pdfs"
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["pdfs_commit"])
    assert SHA256_RE.fullmatch(manifest["pdfjs"]["sha256"])

    for paper_id, meta in manifest["papers"].items():
        assert re.fullmatch(r"[a-z0-9_]+", paper_id)
        assert SHA256_RE.fullmatch(meta["sha256"])
        assert int(meta["pages"]) >= 1
        assert int(meta["bytes"]) > 1000
        assert meta["pdfs_repo_path"] and ".." not in Path(meta["pdfs_repo_path"]).parts


@pytest.mark.skipif(not HAS_REPO_TREE, reason="Requires full repository docs tree")
def test_pdfjs_viewer_html_hardening_and_code_exhibit_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from build_research_catalog import (
        FORBIDDEN_PUBLIC_TERMS,
    )
    from stage_research_assets import (
        EXHIBITS_MANIFEST_PATH,
        _highlight_code_html,
        _transform_pdfjs_viewer_html,
        restore_gh_pages_archive,
        split_gh_pages_archive,
        stage_code_exhibits,
    )

    sample_upstream = (
        "<!DOCTYPE html>\n<html>\n  <head>\n"
        '    <meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'self'; connect-src * blob: data:;\">\n"
        "    <title>PDF.js viewer</title>\n"
        '    <script src="viewer.mjs" type="module"></script>\n'
        "  </head>\n  <body></body>\n</html>"
    )
    patched = _transform_pdfjs_viewer_html(sample_upstream)
    assert "connect-src 'self' blob: data:;" in patched
    assert "connect-src *" not in patched
    assert 'src="local-config.js"' in patched
    assert 'content="noindex,nofollow,noarchive"' in patched
    assert patched.index('src="local-config.js"') < patched.index('src="viewer.mjs"')

    expected_exhibits = json.loads(
        EXHIBITS_MANIFEST_PATH.read_text(encoding="utf-8")
    ).get("exhibits", [])
    exhibits = stage_code_exhibits(tmp_path)
    assert len(exhibits) == len(expected_exhibits)
    for ex_path in exhibits:
        html_text = ex_path.read_text(encoding="utf-8")
        assert "site-analytics.js" not in html_text
        assert "\u2014" not in html_text
        assert FORBIDDEN_PUBLIC_TERMS.search(html_text) is None

    # Verify _highlight_code_html preserves every input character losslessly
    tricky_code = (
        "#define PH_MIX(x) \\\n"
        "    (((x) ^ ((x) >> 15)) * 0x85ebca6bu) /* @tag $var `tick` */\n"
    )
    highlighted = _highlight_code_html(tricky_code.rstrip("\n"), start_line=10)
    without_ln = re.sub(r'<span class="ex-ln">\d+</span>', "", highlighted)
    reconstructed_lines = [
        html.unescape(re.sub(r"<[^>]+>", "", line_chunk))
        for line_chunk in without_ln.split('<span class="ex-line">')[1:]
    ]
    assert "\n".join(reconstructed_lines) == tricky_code.rstrip("\n")

    # Verify split_gh_pages_archive keeps PDFs and pdf-viewer binaries out of gh-pages
    rendered = tmp_path / "rendered"
    (rendered / "research" / "papers").mkdir(parents=True)
    (rendered / "pdf-viewer" / "web").mkdir(parents=True)
    (rendered / "research" / "exhibits").mkdir(parents=True)

    (rendered / "research" / "index.html").write_text(
        "<html>ok</html>", encoding="utf-8"
    )
    (rendered / "research" / "exhibits" / "demo.html").write_text(
        "<html>exhibit</html>", encoding="utf-8"
    )
    pdf_bytes = b"%PDF-1.5\nfake-pdf-payload\n%%EOF\n"
    viewer_bytes = b"<html>viewer</html>"
    (rendered / "research" / "papers" / "chm92.pdf").write_bytes(pdf_bytes)
    (rendered / "pdf-viewer" / "web" / "viewer.html").write_bytes(viewer_bytes)

    gh_docs = tmp_path / "gh-pages-docs"
    manifest_path = split_gh_pages_archive(rendered, gh_docs)
    assert manifest_path.is_file()
    assert (gh_docs / "research" / "index.html").is_file()
    assert (gh_docs / "research" / "exhibits" / "demo.html").is_file()
    assert not (gh_docs / "research" / "papers" / "chm92.pdf").exists()
    assert not (gh_docs / "pdf-viewer").exists()

    archive_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    pdf_sha = hashlib.sha256(pdf_bytes).hexdigest()
    viewer_sha = hashlib.sha256(viewer_bytes).hexdigest()
    assert archive_data["schema"] == 1
    assert archive_data["files"] == {
        "pdf-viewer/web/viewer.html": viewer_sha,
        "research/papers/chm92.pdf": pdf_sha,
    }

    # Verify restore_gh_pages_archive restores directly by content-addressed digest
    cache_dir = tmp_path / "blob-cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / f"sha256-{pdf_sha}").write_bytes(pdf_bytes)
    (cache_dir / f"sha256-{viewer_sha}").write_bytes(viewer_bytes)
    monkeypatch.setenv("PERFECTHASH_RESEARCH_CACHE", str(cache_dir))

    restored_site = tmp_path / "restored-site"
    restore_gh_pages_archive(gh_docs, restored_site)
    assert not (restored_site / "research-assets.json").exists()
    assert (restored_site / "research" / "index.html").read_text(
        encoding="utf-8"
    ) == "<html>ok</html>"
    assert (restored_site / "research" / "papers" / "chm92.pdf").read_bytes() == (
        pdf_bytes
    )
    assert (restored_site / "pdf-viewer" / "web" / "viewer.html").read_bytes() == (
        viewer_bytes
    )
