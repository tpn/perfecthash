# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from perfecthash.docs.build_research_catalog import (
    FORBIDDEN_PUBLIC_TERMS,
    build_catalog,
    build_research_search_entries,
    render_research_markdown_for_llms,
)
from perfecthash.docs.fleet import FORBIDDEN_CATALOG_TERMS, gpu_receipts, sota_receipts
from perfecthash.docs.stage_research_assets import (
    EXHIBITS_MANIFEST_PATH,
    SHA256_RE,
    _highlight_code_html,
    _transform_pdfjs_viewer_html,
    load_papers_manifest,
    restore_gh_pages_archive,
    split_gh_pages_archive,
    stage_blog_media,
    stage_code_exhibits,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GUIDE_DIR = REPO_ROOT / "docs" / "guide"
RESEARCH_DIR = GUIDE_DIR / "research"
HAS_REPO_TREE = RESEARCH_DIR.is_dir()


def test_research_public_names() -> None:
    for allowed in (
        "ph bolt",
        "DGX Spark",
        "RTX Spark N1X",
        "MacBook Air",
        "Apache Spark",
        "air-gapped",
        "Intel Tiger Lake",
    ):
        assert not FORBIDDEN_CATALOG_TERMS.search(allowed)
    for private in (
        "nv1",
        "nv4",
        "bolt",
        "volt",
        "viper",
        "tornado",
        "spark",
        "dgx",
        "leopard",
        "air",
        "tiger",
    ):
        assert FORBIDDEN_CATALOG_TERMS.search(private)
        assert FORBIDDEN_PUBLIC_TERMS.search(f"ssh {private}")


@pytest.mark.skipif(not HAS_REPO_TREE, reason="Requires full repository docs tree")
def test_research_catalog_parity_and_lineage_integrity() -> None:
    catalog = build_catalog()
    disk_catalog = json.loads(
        (RESEARCH_DIR / "catalog.json").read_text(encoding="utf-8")
    )
    assert catalog == disk_catalog, "catalog.json is out of sync; run `ph docs sync`"

    js_text = (GUIDE_DIR / "assets" / "research-data.js").read_text(encoding="utf-8")
    prefix = "globalThis.PERFECTHASH_RESEARCH_DATA = "
    assert prefix in js_text
    js_payload = js_text.split(prefix, 1)[1].rstrip().rstrip(";")
    assert json.loads(js_payload) == catalog

    papers = catalog["papers"]
    assert len(papers) == 109
    assert len(catalog["chronology"]) == 53
    assert len(catalog["foundations"]) == 6
    assert len(catalog["novel_categories"]) == 2
    assert Counter(c["category_id"] for c in catalog["novel"]) == {
        "algorithmic": 6,
        "engineering": 9,
    }
    novel = {c["id"]: c for c in catalog["novel"]}
    assert len(novel) == 15
    assert "odd-seeds-and-c2-sieve" not in novel
    assert "c2" in novel["equal-sum-xsmrx"]["solution_html"]
    algebra = novel["mersenne31-rot31-twoeq64"]
    assert {
        (c.get("paper_id"), c.get("page")) for c in algebra["closest_prior_citations"]
    } >= {
        ("chm97", 125),
        ("hm93", 8),
        ("dp08", 13),
        ("dw19block", 4),
        ("psw96", 3),
        ("eg07", 8),
    }
    for card in novel.values():
        for link in card["source_links"]:
            match = re.fullmatch(
                r"https://github\.com/tpn/perfecthash/blob/[0-9a-f]{40}/([^#]+)(?:#.*)?",
                link["url"],
            )
            assert match and (REPO_ROOT / match[1]).is_file(), link
    assert len(catalog["boundaries"]) == 7
    assert len(catalog["tooltips"]) >= 88
    assert len(catalog["sota_matrix"]) >= 40
    assert len(catalog["sota_explorer"]["categories"]) == 6
    assert "kpis" not in catalog
    assert set(catalog["section_headers"]) == {
        "chronology",
        "foundations",
        "novel",
        "boundaries",
    }

    # Verify OpenAlex citation metadata and single-cell SOTA benchmark structure
    citations = {i["id"]: i["citation_info"] for i in catalog["chronology"]}
    assert Counter(c["kind"] for c in citations.values()) == {
        "group": 27,
        "openalex": 24,
        "versioned": 2,
    }
    assert {
        w["bibtex_key"]: w["openalex_id"] for w in citations["rank9_poppy"]["works"]
    } == {
        "vigna2008rank9": "W17958277",
        "zhou2013poppy": "W1551498417",
    }
    for info in citations.values():
        if info["kind"] in {"group", "versioned"}:
            assert info["cited_by_count"] is None and info["openalex_id"] is None
            assert info["display_label"] and info["works"]
            assert [w["bibtex_key"] for w in info["works"]] == info["work_keys"]
        for work in info.get("works", [info]):
            assert work["title"]
            if work["kind"] == "openalex":
                assert isinstance(work["cited_by_count"], int)
                assert work["cited_by_count"] >= 0
                assert re.fullmatch(r"W[0-9]+", work["openalex_id"])
            else:
                assert work["cited_by_count"] is None and work["openalex_id"] is None
    assert {
        w["bibtex_key"]: w["cited_by_count"] for w in citations["gpu_jit_2026"]["works"]
    } == {
        "mccoy2026warpspeed": 3,
        "dortmann2026cuckoogpu": 3,
        "tpde26": 5,
        "perfecthash_code": None,
    }

    for cat in catalog["sota_explorer"]["categories"]:
        assert cat["systems"]
        for sys_entry in cat["systems"]:
            if sys_entry["system_id"] == "ph_link64":
                assert sys_entry["bpk"] is None
            else:
                assert isinstance(sys_entry["bpk"], (int, float))
            assert sys_entry["runs"]
            for run in sys_entry["runs"]:
                assert "/" not in run["machine_label"]
                assert run["case_label"] and run["protocol"]

    # Verify symmetric backward/forward lineage links across View 1
    by_id = {item["id"]: item for item in catalog["chronology"]}
    for item in catalog["chronology"]:
        for parent_id in item.get("builds_upon", []):
            assert parent_id in by_id
            assert item["id"] in by_id[parent_id]["built_upon_by"]
        for child_id in item.get("built_upon_by", []):
            assert child_id in by_id
            assert item["id"] in by_id[child_id]["builds_upon"]

    # Verify Novel view prose stays broken into digestible Foundations-sized paragraphs
    for nov in catalog["novel"]:
        for field in ("problem_html", "hurts_html", "solution_html"):
            paragraphs = re.findall(r"<p\b[^>]*>(.*?)</p>", nov[field], flags=re.S)
            assert paragraphs, f"{nov['id']}.{field} missing <p> blocks"
            for para_html in paragraphs:
                plain = html.unescape(re.sub(r"<[^>]+>", "", para_html)).strip()
                word_count = len(plain.split())
                assert (
                    word_count <= 95
                ), f"{nov['id']}.{field} paragraph too dense ({word_count} words)"

    # Verify LLM plain-text markdown rendering across all 4 sections and SOTA rows
    llm_md = render_research_markdown_for_llms("https://perfecthash.trent.me")
    assert "## Section 1: Chronological Progression" in llm_md
    assert "OpenAlex citations" in llm_md
    assert "## Section 2: Foundations PerfectHash Builds Upon" in llm_md
    assert "### Four Distinct Lookup Tasks Primer" in llm_md
    assert "### Cross-Hardware Apples-to-Apples SOTA Benchmark Explorer" in llm_md
    assert "## Section 3: Novel Contributions in PerfectHash" in llm_md
    assert "SIMD hash co-design" in llm_md
    assert "No Known Prior Art" not in llm_md
    assert "2011 reprint" in llm_md and "2026 merged journal record" in llm_md
    assert (
        "Cuckoo Hashing (2001) · 326 OpenAlex citations · "
        "https://doi.org/10.1007/3-540-44676-1_10"
    ) in llm_md
    assert (
        "Cuckoo Hashing (2004) · 1315 OpenAlex citations · "
        "https://doi.org/10.1016/j.jalgor.2003.12.002"
    ) in llm_md
    assert "Theorem 11, eq. (7), p. 13" in llm_md
    assert "RtlLookupFunctionEntry" in llm_md
    assert "## Section 4: Engineering Boundaries & Where Current SOTA Wins" in llm_md
    assert FORBIDDEN_PUBLIC_TERMS.search(llm_md) is None
    assert "\u2014" not in llm_md

    # Verify Quarto search.json section entries for /research/
    search_entries = build_research_search_entries()
    assert len(search_entries) == 5
    assert search_entries[0]["href"] == "research/"
    for entry in search_entries:
        assert entry["href"].split("#", 1)[0] == "research/"
        assert entry["title"] and entry["section"] and entry["text"]
        assert FORBIDDEN_PUBLIC_TERMS.search(entry["text"]) is None


@pytest.mark.skipif(not HAS_REPO_TREE, reason="Requires full repository docs tree")
def test_sota_matrix_preserves_verified_measurements() -> None:
    catalog = build_catalog()
    rows = catalog["sota_matrix"]
    receipts = sota_receipts()
    gpu_archive = receipts.pop("gpu_sota_competitors")
    archive = gpu_archive["gpu_50m_and_probe"]
    by_category = {
        "caller_id_100k": 180,
        "minimal_slot_100k": 120,
        "verified_exact_100k": 228,
        "boolean_filter_100k": 48,
        "scale_50m_dram": 426,
    }
    cpus = [r for r in rows if r["category_id"] in by_category]
    assert {r["machine_id"] for r in cpus} == {*receipts, "zen4", "xeon", "x925"}
    assert len(cpus) == sum(by_category.values()) + 60
    for category, count in by_category.items():
        captured = [
            r
            for r in cpus
            if r["category_id"] == category and r["machine_id"] in receipts
        ]
        fields = (
            "machine_id",
            "system_id",
            "protocol",
            "output",
            "key_bits",
            "miss_pct",
            "bpk",
            "batch_ns",
            "chain_ns",
            "cycles",
            "build_mkeys_s",
        )
        assert len(captured) == count
        assert Counter(tuple(r[k] for k in fields) for r in captured) == Counter(
            tuple(r[k] for k in fields)
            for receipt in receipts.values()
            for r in receipt[category]
        )
        for row in captured:
            receipt = receipts[row["machine_id"]]
            assert row["pinned"] is receipt["pinned"]
            assert row["source_commit"] == receipt["commit"]
            if not row["is_perfecthash"]:
                assert row["source_commit_scope"] == "PerfectHash base"
            if row["system_id"].startswith("pthash_"):
                assert receipt["versions"]["PTHash"][:8] in row["notes_html"]
            if row["system_id"] in ("binary_fuse8_100k", "xor8_100k"):
                assert receipt["versions"]["FastFilter"][:8] in row["notes_html"]
    for category in ("caller_id_100k", "minimal_slot_100k"):
        variants = [r for r in cpus if r["category_id"] == category and "hash" in r]
        assert Counter(
            (r["machine_id"], r["system_id"], r["hash"]) for r in variants
        ) == Counter(
            (mid, r["system_id"], r["hash"])
            for mid, receipt in receipts.items()
            for r in receipt[category]
            if "hash" in r
        )
        for row in variants:
            assert row["system_html"] == f"PerfectHash Chm01 {row['hash']}"
    nbperf = [row for row in cpus if row["system_id"].startswith("nbperf")]
    assert {r["machine_id"] for r in nbperf} == {*receipts, "zen4", "xeon", "x925"}
    assert all(r["build_boundary"] == "source_generation" for r in nbperf)
    for row in cpus:
        if row["system_id"].startswith("nbperf"):
            assert (
                "Compilation excluded" in row["notes_html"]
                or "C emission" in row["notes_html"]
            )
        elif row["protocol"].startswith("p5") and row["machine_id"] in receipts:
            assert row["build_boundary"] == "build_with_jit_and_layout"
    fp_rates = [
        r["fpr_pct"]
        for r in cpus
        if r["category_id"] == "boolean_filter_100k" and r["machine_id"] in receipts
    ]
    assert (min(fp_rates), max(fp_rates)) == (0.275, 0.457)
    assert all(
        r["miss_pct"] == 0
        for r in cpus
        if r["category_id"] == "verified_exact_100k" and r["machine_id"] not in receipts
    )

    gpus = [r for r in rows if r["category_id"] == "gpu_50m_and_probe"]
    pcie = [r for r in gpus if r["machine_id"] == "nvidia-h100-pcie"]
    assert len(pcie) == 7
    assert all(r["hardware"] == "NVIDIA H100 PCIe" for r in pcie)
    assert all(
        r["hardware"] != "NVIDIA H100 PCIe"
        for r in gpus
        if r["machine_id"] == "nvidia-h100"
    )
    descriptions = next(
        cat["protocols"]
        for cat in catalog["sota_explorer"]["categories"]
        if cat["id"] == "gpu_50m_and_probe"
    )
    assert "Full key verification and sorted row output" in descriptions["dictionary"]
    assert "cuco::static_map is ready at the end of setup" in descriptions["dictionary"]
    assert "without key verification or row storage" in descriptions["dictionary_index"]
    dictionaries = [r for r in gpus if r["protocol"] == "dictionary"]
    assert Counter(r["output"] for r in dictionaries) == {"index": 5, "checked": 30}
    for row in dictionaries:
        if row["output"] == "index":
            assert row["system_id"] == "ph_pilot_index"
            assert row["n_probes"] == 10_000_000 and row["misses"] == 0
            assert row["ready_ms"] == row["build_ms"]
            assert "unchecked index only" in row["notes_html"]
        elif row["system_id"] == "cuco_map_75":
            assert row["ready_ms"] == row["build_ms"]
            assert "ready at end of setup" in row["notes_html"]
        else:
            assert row["ready_ms"] > row["build_ms"]
            assert "ready time separate" in row["notes_html"]
            assert "unchecked" not in row["notes_html"]
    protocols = {r["protocol"] for r in archive}
    historical = [r for r in gpus if r["protocol"] in protocols]
    gpu_fields = (
        "source_commit",
        "system_id",
        "protocol",
        "input_group",
        "n_keys",
        "device_sample",
        "requested_load",
        "build_boundary",
        "build_mkeys_s",
        "probe_gprobes_s",
    )
    assert len(historical) == len(archive) == 156
    assert Counter(tuple(r.get(k) for k in gpu_fields) for r in historical) == Counter(
        tuple(r.get(k) for k in gpu_fields) for r in archive
    )
    setup = {
        r["system_id"]: round(r["build_mkeys_s"], 3)
        for r in historical
        if r.get("input_group") == "hologram"
    }
    assert setup["ph_chm02_exact_gpu"] == 0.868
    assert setup["cuco_static_map_gpu"] == 2.303
    for gpu in gpu_receipts():
        mid = gpu["hw_id"]
        for protocol in ("pilot_mphf", "algebraic_opph", "link64"):
            expected = [s for s in gpu[protocol] if s["n_keys"] >= 1_000_000]
            actual = [
                r for r in gpus if r["protocol"] == protocol and r["machine_id"] == mid
            ]
            assert Counter(
                (r["n_keys"], r["build_mkeys_s"], r.get("probe_gprobes_s"))
                for r in actual
            ) == Counter(
                (
                    s["n_keys"],
                    s.get("build_mkeys_s", s.get("device_mkeys_s")),
                    s.get("probe_gprobes_s"),
                )
                for s in expected
            )


@pytest.mark.skipif(not HAS_REPO_TREE, reason="Requires full repository docs tree")
def test_papers_manifest_digests_and_page_bounds() -> None:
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
    with pytest.raises(ValueError, match="Unsafe blog media path"):
        stage_blog_media(
            tmp_path,
            {"schema_version": 1, "files": {"../escape.png": {"sha256": "0" * 64}}},
        )
    with pytest.raises(ValueError, match="Unsafe blog media path"):
        stage_blog_media(
            tmp_path,
            {
                "schema_version": 1,
                "files": {"assets/not-blog.png": {"sha256": "0" * 64}},
            },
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
    blog_img_bytes = b"\x89PNG\r\n\x1a\nfake-blog-hero"
    (rendered / "research" / "papers" / "chm92.pdf").write_bytes(pdf_bytes)
    (rendered / "pdf-viewer" / "web" / "viewer.html").write_bytes(viewer_bytes)
    (rendered / "blog" / "demo-post").mkdir(parents=True)
    (rendered / "blog" / "demo-post" / "index.html").write_text(
        "<html>blog</html>", encoding="utf-8"
    )
    (rendered / "blog" / "demo-post" / "hero.png").write_bytes(blog_img_bytes)

    gh_docs = tmp_path / "gh-pages-docs"
    manifest_path = split_gh_pages_archive(rendered, gh_docs)
    assert manifest_path.is_file()
    assert (gh_docs / "research" / "index.html").is_file()
    assert (gh_docs / "research" / "exhibits" / "demo.html").is_file()
    assert (gh_docs / "blog" / "demo-post" / "index.html").is_file()
    assert not (gh_docs / "research" / "papers" / "chm92.pdf").exists()
    assert not (gh_docs / "blog" / "demo-post" / "hero.png").exists()
    assert not (gh_docs / "pdf-viewer").exists()

    archive_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    pdf_sha = hashlib.sha256(pdf_bytes).hexdigest()
    viewer_sha = hashlib.sha256(viewer_bytes).hexdigest()
    blog_img_sha = hashlib.sha256(blog_img_bytes).hexdigest()
    assert archive_data["schema"] == 1
    assert archive_data["files"] == {
        "blog/demo-post/hero.png": blog_img_sha,
        "pdf-viewer/web/viewer.html": viewer_sha,
        "research/papers/chm92.pdf": pdf_sha,
    }

    # Verify restore_gh_pages_archive restores directly by content-addressed digest
    cache_dir = tmp_path / "blob-cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / f"sha256-{pdf_sha}").write_bytes(pdf_bytes)
    (cache_dir / f"sha256-{viewer_sha}").write_bytes(viewer_bytes)
    (cache_dir / f"sha256-{blog_img_sha}").write_bytes(blog_img_bytes)
    monkeypatch.setenv("PERFECTHASH_RESEARCH_CACHE", str(cache_dir))

    restored_site = tmp_path / "restored-site"
    restore_gh_pages_archive(gh_docs, restored_site)
    staged_direct = stage_blog_media(
        tmp_path / "direct-stage",
        {
            "schema_version": 1,
            "files": {"blog/demo-post/hero.png": {"sha256": blog_img_sha}},
        },
    )
    assert len(staged_direct) == 1
    assert staged_direct[0].read_bytes() == blog_img_bytes
    assert not (restored_site / "research-assets.json").exists()
    assert (restored_site / "research" / "index.html").read_text(
        encoding="utf-8"
    ) == "<html>ok</html>"
    assert (restored_site / "research" / "papers" / "chm92.pdf").read_bytes() == (
        pdf_bytes
    )
    assert (restored_site / "blog" / "demo-post" / "hero.png").read_bytes() == (
        blog_img_bytes
    )
    assert (restored_site / "pdf-viewer" / "web" / "viewer.html").read_bytes() == (
        viewer_bytes
    )


def test_blog_syntax_tabsets_lightbox_and_permalinks() -> None:
    guide_dir = REPO_ROOT / "docs" / "guide"
    quarto_yml = (guide_dir / "_quarto.yml").read_text(encoding="utf-8")
    for required in (
        "syntax/c.xml",
        "syntax/masm.xml",
        "syntax/objdump.xml",
        "syntax/code-dark.theme",
        "syntax/code-light.theme",
        "assets/ph-image-lightbox.js",
    ):
        assert required in quarto_yml
        assert (guide_dir / required).is_file()

    post_path = guide_dir / "blog" / "the-632kb-csv-x-macro" / "index.qmd"
    post_text = post_path.read_text(encoding="utf-8")
    assert "::: {.panel-tabset .ph-code-tabset}" in post_text
    assert "```masm" in post_text
    assert "```objdump" in post_text
    assert 'data-ph-lightbox="true"' in post_text
    assert "github.com/tpn/perfecthash/blob/main/" not in post_text
    assert (
        "github.com/tpn/perfecthash/blob/3ab4d96479cbac526517ff496f16ef7d74595f99/"
        in post_text
    )
    for external_repo in (
        "github.com/wine-mirror/wine/blob/4b6832c74120862389b8a273a68a00efd1fbc288/",
        "github.com/wireshark/wireshark/blob/f1c4ff80b4b514322584c91d8d388b743a7049de/",
        "github.com/openjdk/jdk/blob/499c9fb68f0cf65294f448857d28622c5d8a9557/",
        "github.com/v8/v8/blob/ad1a65ec399380e298e2f84ae6b04e574762cff8/",
        "github.com/capstone-engine/capstone/blob/cf1f176d7f873e4aff7652afdeea7293c0740ca3/",
        "github.com/gcc-mirror/gcc/blob/b7da91af0cdfb529d09ebd8213d7a64e15aa2a36/",
        "github.com/postgres/postgres/blob/3ad2af9495aa1e3ef924a23e0b5cd947e884d85c/",
    ):
        assert external_repo in post_text
