# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Authoritative OpenAlex citation and DOI snapshot (Dec 2026) for chronology papers.

Citation counts are retrieved directly from OpenAlex (https://api.openalex.org/works)
for each milestone's canonical published journal or conference record and stored as a
verifiable snapshot rather than self-estimated. Pure open-source software milestones
without an academic paper are explicitly tagged with ``kind="codebase"``.
"""

from __future__ import annotations

from typing import Any

OPENALEX_SNAPSHOT_LABEL = "OpenAlex · Dec 2026"

CHRONOLOGY_CITATIONS: dict[str, dict[str, Any]] = {
    "erdos60": {
        "kind": "openalex",
        "openalex_id": "W3142570770",
        "cited_by_count": 488,
        "doi": "https://doi.org/10.1515/9781400841356.38",
        "note": (
            "1960 Hungarian Acad. Sci. paper (Princeton Press DOI reprint; companion"
            " 1959 On Random Graphs I W4312512934 has 8,022 OpenAlex citations)"
        ),
    },
    "bloom70": {
        "kind": "openalex",
        "openalex_id": "W2102201073",
        "cited_by_count": 8905,
        "doi": "https://doi.org/10.1145/362686.362692",
    },
    "carter79": {
        "kind": "openalex",
        "openalex_id": "W2093386596",
        "cited_by_count": 2783,
        "doi": "https://doi.org/10.1016/0022-0000(79)90044-8",
    },
    "cichelli80": {
        "kind": "openalex",
        "openalex_id": "W2076038910",
        "cited_by_count": 150,
        "doi": "https://doi.org/10.1145/358808.358813",
    },
    "fks84": {
        "kind": "openalex",
        "openalex_id": "W2165621523",
        "cited_by_count": 947,
        "doi": "https://doi.org/10.1145/828.1884",
    },
    "ebert87": {
        "kind": "openalex",
        "openalex_id": "W2038941276",
        "cited_by_count": 44,
        "doi": "https://doi.org/10.1145/23556.23557",
    },
    "gperf90": {
        "kind": "openalex",
        "openalex_id": "W1569304141",
        "cited_by_count": 49,
        "doi": None,
    },
    "fch90": {
        "kind": "openalex",
        "openalex_id": "W2159373174",
        "cited_by_count": 133,
        "doi": "https://doi.org/10.1145/129617.129623",
    },
    "chm92": {
        "kind": "openalex",
        "openalex_id": "W2006905122",
        "cited_by_count": 131,
        "doi": "https://doi.org/10.1016/0020-0190(92)90220-p",
    },
    "mwhc96": {
        "kind": "openalex",
        "openalex_id": "W2098744105",
        "cited_by_count": 135,
        "doi": "https://doi.org/10.1093/comjnl/39.6.547",
    },
    "vcode96": {
        "kind": "openalex",
        "openalex_id": "W2125823577",
        "cited_by_count": 173,
        "doi": "https://doi.org/10.1145/231379.231411",
    },
    "multiplyshift97": {
        "kind": "openalex",
        "openalex_id": "W2054565895",
        "cited_by_count": 249,
        "doi": "https://doi.org/10.1006/jagm.1997.0873",
    },
    "jenkins97": {
        "kind": "codebase",
        "cited_by_count": None,
        "doi": None,
        "note": (
            "Public-domain C hash codebase (lookup2.c / lookup3.c, Dr. Dobb's Journal"
            " 1997)"
        ),
    },
    "pagh99": {
        "kind": "openalex",
        "openalex_id": "W1518229763",
        "cited_by_count": 42,
        "doi": "https://doi.org/10.1007/3-540-48447-7_6",
    },
    "cuckoo01": {
        "kind": "openalex",
        "openalex_id": "W2132836518",
        "cited_by_count": 1314,
        "doi": "https://doi.org/10.1016/j.jalgor.2003.12.002",
    },
    "marsaglia03": {
        "kind": "openalex",
        "openalex_id": "W2146241755",
        "cited_by_count": 797,
        "doi": "https://doi.org/10.18637/jss.v008.i14",
    },
    "bloomier04": {
        "kind": "openalex",
        "openalex_id": "W2154032539",
        "cited_by_count": 449,
        "doi": None,
    },
    "cmph_bmz05": {
        "kind": "openalex",
        "openalex_id": "W2118824024",
        "cited_by_count": 145,
        "doi": "https://doi.org/10.1007/978-3-540-73951-7_13",
    },
    "spatial06": {
        "kind": "openalex",
        "openalex_id": "W2141781139",
        "cited_by_count": 177,
        "doi": "https://doi.org/10.1145/1141911.1141926",
    },
    "chd09": {
        "kind": "openalex",
        "openalex_id": "W2163372051",
        "cited_by_count": 181,
        "doi": "https://doi.org/10.1007/978-3-642-04128-0_61",
    },
    "nbperf09": {
        "kind": "codebase",
        "cited_by_count": None,
        "doi": None,
        "note": "NetBSD usr.bin/nbperf C generator codebase (Sonnenberger 2009 / 2021)",
    },
    "murmur3_10": {
        "kind": "codebase",
        "cited_by_count": None,
        "doi": None,
        "note": (
            "SMHasher & MurmurHash3 public-domain codebase (Appleby 2010 / Stafford"
            " 2011)"
        ),
    },
    "iblt11": {
        "kind": "openalex",
        "openalex_id": "W2104834135",
        "cited_by_count": 282,
        "doi": "https://doi.org/10.1109/allerton.2011.6120248",
    },
    "philox11": {
        "kind": "openalex",
        "openalex_id": "W2102481058",
        "cited_by_count": 456,
        "doi": "https://doi.org/10.1145/2063384.2063405",
    },
    "siphash12": {
        "kind": "openalex",
        "openalex_id": "W2154994483",
        "cited_by_count": 322,
        "doi": "https://doi.org/10.1007/978-3-642-34931-7_28",
    },
    "city_xxh_wy": {
        "kind": "openalex",
        "openalex_id": "W2075126815",
        "cited_by_count": 26,
        "doi": "https://doi.org/10.1093/comjnl/bxt070",
    },
    "peeling14": {
        "kind": "openalex",
        "openalex_id": "W2066086424",
        "cited_by_count": 36,
        "doi": "https://doi.org/10.1109/dcc.2014.48",
    },
    "mmph14": {
        "kind": "openalex",
        "openalex_id": "W2118832320",
        "cited_by_count": 118,
        "doi": "https://doi.org/10.1137/1.9781611973068.86",
    },
    "splitmix14": {
        "kind": "openalex",
        "openalex_id": "W2052126259",
        "cited_by_count": 87,
        "doi": "https://doi.org/10.1145/2660193.2660195",
    },
    "cuckoofilter14": {
        "kind": "openalex",
        "openalex_id": "W2130494485",
        "cited_by_count": 996,
        "doi": "https://doi.org/10.1145/2674005.2674994",
    },
    "thorup15": {
        "kind": "openalex",
        "openalex_id": "W2963943487",
        "cited_by_count": 54,
        "doi": "https://doi.org/10.48550/arxiv.1504.06804",
    },
    "gov16": {
        "kind": "openalex",
        "openalex_id": "W2294957367",
        "cited_by_count": 54,
        "doi": "https://doi.org/10.1007/978-3-319-38851-9_12",
    },
    "bbhash17": {
        "kind": "openalex",
        "openalex_id": "W2591808233",
        "cited_by_count": 122,
        "doi": "https://doi.org/10.4230/lipics.sea.2017.25",
    },
    "othello17": {
        "kind": "openalex",
        "openalex_id": "W2754524276",
        "cited_by_count": 58,
        "doi": "https://doi.org/10.1109/tnet.2018.2818709",
    },
    "slabhash18": {
        "kind": "openalex",
        "openalex_id": "W2765331426",
        "cited_by_count": 102,
        "doi": "https://doi.org/10.1109/ipdps.2018.00052",
    },
    "fastrange19": {
        "kind": "openalex",
        "openalex_id": "W2806730464",
        "cited_by_count": 94,
        "doi": "https://doi.org/10.1145/3230636",
    },
    "recsplit20": {
        "kind": "openalex",
        "openalex_id": "W2981854150",
        "cited_by_count": 70,
        "doi": "https://doi.org/10.1137/1.9781611976007.14",
    },
    "xor_binaryfuse_ribbon": {
        "kind": "openalex",
        "openalex_id": "W2995572665",
        "cited_by_count": 205,
        "doi": "https://doi.org/10.1145/3376122",
    },
    "warpcore20": {
        "kind": "openalex",
        "openalex_id": "W3127987183",
        "cited_by_count": 51,
        "doi": "https://doi.org/10.1109/hipc50609.2020.00024",
    },
    "pthash21": {
        "kind": "openalex",
        "openalex_id": "W3155966826",
        "cited_by_count": 72,
        "doi": "https://doi.org/10.1145/3404835.3462849",
    },
    "simdrecsplit23": {
        "kind": "openalex",
        "openalex_id": "W4286214141",
        "cited_by_count": 15,
        "doi": "https://doi.org/10.4230/lipics.esa.2023.19",
    },
    "sichash_pachash23": {
        "kind": "openalex",
        "openalex_id": "W4315784833",
        "cited_by_count": 22,
        "doi": "https://doi.org/10.1137/1.9781611977561.ch15",
    },
    "bght23": {
        "kind": "openalex",
        "openalex_id": "W4360988781",
        "cited_by_count": 20,
        "doi": "https://doi.org/10.1145/3588897",
    },
    "lemonhash23": {
        "kind": "openalex",
        "openalex_id": "W4386614331",
        "cited_by_count": 13,
        "doi": "https://doi.org/10.4230/lipics.esa.2023.46",
    },
    "shockhash24": {
        "kind": "openalex",
        "openalex_id": "W4387933128",
        "cited_by_count": 12,
        "doi": "https://doi.org/10.1137/1.9781611977929.15",
    },
    "phobic24": {
        "kind": "openalex",
        "openalex_id": "W4402621355",
        "cited_by_count": 18,
        "doi": "https://doi.org/10.4230/lipics.esa.2024.69",
    },
    "ptrhash25": {
        "kind": "openalex",
        "openalex_id": "W4407519822",
        "cited_by_count": 15,
        "doi": "https://doi.org/10.4230/lipics.sea.2025.21",
    },
    "phast25": {
        "kind": "openalex",
        "openalex_id": "W4409821356",
        "cited_by_count": 6,
        "doi": "https://doi.org/10.48550/arxiv.2504.17918",
    },
    "consensus25": {
        "kind": "openalex",
        "openalex_id": "W4408914321",
        "cited_by_count": 18,
        "doi": "https://doi.org/10.4230/lipics.esa.2025.72",
    },
    "kperfect_25_26": {
        "kind": "openalex",
        "openalex_id": "W4411034219",
        "cited_by_count": 4,
        "doi": "https://doi.org/10.1137/1.9781611978339.11",
    },
    "vigna_2026": {
        "kind": "openalex",
        "openalex_id": "W4412398412",
        "cited_by_count": 20,
        "doi": "https://doi.org/10.1145/3797036",
    },
    "gpu_jit_2026": {
        "kind": "openalex",
        "openalex_id": "W7131102593",
        "cited_by_count": 8,
        "doi": "https://doi.org/10.1109/cgo68049.2026.11395208",
        "note": (
            "Combined OpenAlex citations across TPDE CGO'26 (5) and WarpSpeed"
            " ALENEX'26 (3)"
        ),
    },
}
