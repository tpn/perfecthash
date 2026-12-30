# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Read the public headers in source order, without needing a target SDK.

Cutler Normal Form puts names at column zero, types above them and routine
comments between the signature and the body. Keep conditional declarations
visible, including those for Windows and CUDA, regardless of the host.
"""

from __future__ import annotations

import re
from pathlib import Path
from textwrap import dedent
from typing import Any

HEADERS = (
    "CompiledPerfectHash.h",
    "PerfectHash.h",
    "PerfectHashCuda.h",
    "PerfectHashCudaDecompression.h",
    "PerfectHashCudaDeviceView.cuh",
    "PerfectHashGf2Retrieval.cuh",
    "PerfectHashOnline.h",
    "PerfectHashOnlineJit.h",
    "PerfectHashOnlineJitCudaRuntime.cuh",
    "PerfectHashOnlineRawdog.h",
    "PerfectHashWasm.h",
    "PhDict.h",
    "PhDict.hpp",
    "PhString.h",
    "PhString.hpp",
)

type Item = dict[str, Any]

_SAL = re.compile(r"\b_[A-Za-z]\w*?_(?:\((?:[^()]|\([^()]*\))*\))?(?=\s|$)")
_BANNER = re.compile(r"Module Name:\s*(\S+)\s+Abstract:(.*?)--\*/", re.S)
_ROUTINE = re.compile(
    r"^(?:\((?:\w+ )?(\w+)\)|(\w+)) *\([ \t]*\n[^;{}]*?\);?\s*"
    r"/\*\+\+\s*Routine Description:(.*?)--\*/",
    re.M | re.S,
)


def _compact(text: str) -> str:
    return " ".join(text.split())


def _key(name: str) -> str:
    # PERFECT_HASH_TABLE_CREATE and PerfectHashTableCreate share a contract.
    return name.replace("_", "").lower()


def _routines(root: Path) -> dict[str, Item]:
    result: dict[str, Item] = {}
    for directory in (root / "include/PerfectHash", root / "src"):
        paths = sorted(
            directory.rglob("*"),
            key=lambda p: (
                p.stem.endswith("Stub"),
                p.stem.endswith("Compat"),
                p,
            ),
        )
        for path in paths:
            if path.suffix not in {".c", ".h", ".cpp", ".hpp", ".cu", ".cuh"}:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if "Routine Description:" not in text:
                continue
            for match in _ROUTINE.finditer(text):
                name = match[1] or match[2]
                body, _, returns = match[3].partition("Return Value:")
                desc, _, args = body.partition("Arguments:")
                parts = re.split(r"(?m)^    (\w+)\s+-\s+", args)
                routine = {
                    "routine_source": path.relative_to(root).as_posix(),
                    "routine_name": name,
                    "routine_description": dedent(desc).strip(),
                    "arguments": {
                        key: _compact(value)
                        for key, value in zip(parts[1::2], parts[2::2], strict=True)
                    },
                    "return_value": dedent(returns).strip(),
                }
                # Windows and compatibility builds can describe different
                # contracts for the same typedef, e.g. PerfectHashTableCompile.
                first = result.setdefault(_key(name), routine)
                if first != routine:
                    first.setdefault("other_routines", []).append(routine)
    return result


def _origin(text: str, offset: int, line: int = 0) -> Item:
    """Capture the directly preceding // block and its declaration location."""
    lines = text[:offset].rstrip().splitlines()
    comments: list[str] = []
    for previous in reversed(lines):
        if not comments and (
            not previous.strip() or previous.startswith(("#if", "#endif", "__host__"))
        ):
            continue
        if not previous.lstrip().startswith("//"):
            break
        comments.append(previous.lstrip()[2:].strip())
    return {
        "line": line + text.count("\n", 0, offset) + 1,
        "comment": "\n".join(reversed(comments)).strip(),
    }


def _declarator(raw: str) -> Item:
    """Separate SAL contracts from C pointers, C++ references and defaults."""
    decl = _compact(_SAL.sub("", raw))
    decl, _, default = decl.partition("=")
    width = re.search(r":(\d+)$", decl)
    if width:
        decl = decl[: width.start()]
    name = re.search(r"\(\*(\w+)\)\(", decl) or re.search(
        r"\b(\w+)\s*\)?(?:\[.*?\])?\s*$", decl
    )
    if not name:
        return {"name": decl, "type": "", "sal": []}  # Variadic ...
    item: Item = {
        "name": name[1],
        "type": (decl[: name.start(1)] + decl[name.end(1) :]).strip(),
        "sal": _SAL.findall(raw),
    }
    if default:
        item["default"] = default.strip()
    if width:
        item["bit_width"] = int(width[1])
    return item


def _parameters(text: str) -> list[Item]:
    if text.strip().lower() in {"", "void"}:
        return []
    # Commas in annotations and template arguments do not separate parameters.
    start = 0
    closing: list[str] = []
    params = []
    for i, char in enumerate(text):
        if char == "(":
            closing.append(")")
        elif char == "<" and ")" not in closing:
            closing.append(">")
        elif closing and char == closing[-1]:
            closing.pop()
        elif char == "," and not closing:
            params.append(_declarator(text[start:i]))
            start = i + 1
    params.append(_declarator(text[start:]))
    return params


# Resolve the header's declaration and enum X-macros only. In particular,
# preserve SAL's parentheses and the commas in DECL_SEED_MASKS and GUID_EX.
type Definitions = dict[str, tuple[list[str], str]]


def _definitions(text: str) -> Definitions:
    return {
        m[1]: (re.findall(r"\w+", m[2]), re.sub(r" *\\\n", "\n", m[3]))
        for m in re.finditer(
            r"^#define +(\w+)\(([^)\n]*)\) +((?:.*\\\n)*.*)", text, re.M
        )
    }


def _expand(text: str, definitions: Definitions) -> str:
    def expand_call(match: re.Match[str]) -> str:
        if match[1] not in definitions:
            return match[0]
        names, body = definitions[match[1]]
        args = [s.strip() for s in re.split(r",(?![^()]*\))", match[2])]
        values = dict(zip(names, args, strict=True))
        expanded = re.sub(r"\b\w+\b", lambda m: values.get(m[0], m[0]), body)
        return dedent(expanded.replace("##", ""))

    # TABLE_ENTRY -> TABLE -> LEGACY/EXTENDED_TABLE -> EXPAND_AS_*.
    for _ in range(4):
        updated = re.sub(r"\b(\w+)\(((?:[^()]|\([^()]*\))*)\)", expand_call, text)
        if text == updated:
            break
        text = updated
    return text


# Includes the COM form (STDAPICALLTYPE PERFECT_HASH_TABLE_CREATE)(...).
_C_FUNCTION = re.compile(
    r"^(?P<prefix>(?:(?:typedef|CPHAPI|FORCEINLINE|static inline|"
    r"PH_\w+_API|PH_WASM_EXPORT\(\w+\)|_\w+_(?:\(.*\))?)\s+)*)"
    r"(?P<result>(?:const )?\w+(?: \*+)?)(?:\n| (?=\(\*))"
    r"(?:\((?:\w+ |\*)?(?P<typedef>\w+)\)|(?P<name>\w+))"
    r"\((?P<params>[^;{}]*?)\)\s*(?=;|\{|/\*\+\+)",
    re.M,
)


def _c_functions(text: str, routines: dict[str, Item]) -> list[Item]:
    functions: list[Item] = []
    for match in _C_FUNCTION.finditer(text):
        name = match["typedef"] or match["name"]
        prefix = match["prefix"]
        kind = "typedef" if match["typedef"] else "function"
        if "inline" in prefix.lower():
            kind = "inline"
        functions.append(
            {
                "name": name,
                "kind": kind,
                "return_type": match["result"],
                "sal": _SAL.findall(prefix),
                "parameters": _parameters(match["params"]),
                **_origin(text, match.start()),
                **routines.get(_key(name), {}),
            }
        )
    return functions


# Only public top-level declarations and directly declared public methods.
# Skip the C++ implementation namespaces and private class members.
_CPP_FUNCTION = re.compile(
    r"^(?P<template>template<[^;{}]+?>\s+)?"
    r"(?:(?:PH_VIEW_HD|PH_VIEW_DEVICE|static|constexpr|inline|explicit)\s+)*"
    r"(?P<result>[\w:]+(?:<[^;{}()]+>)?(?:\s+\*|\s+))?"
    r"(?P<name>~?\w+)\((?P<params>[^;{}]*?)\)"
    r"(?: const)?(?: noexcept)?\s*(?=;|\{|: )",
    re.M,
)


def _cpp_functions(text: str, parent: str, offset: int = 0) -> list[Item]:
    functions = []
    for match in _CPP_FUNCTION.finditer(text):
        name = match["name"]
        if not match["result"] and name.lstrip("~") != parent.split("::")[-1]:
            continue
        functions.append(
            {
                "name": name,
                "kind": "method" if offset else "inline",
                "qualified_name": f"{parent}::{name}",
                "return_type": (match["result"] or "").strip(),
                "template": _compact(match["template"] or ""),
                "parameters": _parameters(match["params"]),
                "signature": _compact(match[0]),
                **_origin(text, match.start(), offset),
            }
        )
    return functions


_RECORD = re.compile(
    r"^(?P<template>template<[^;{}]+?>\s+)?(?P<typedef>typedef\s+)?"
    r"(?P<kind>struct|class|union|enum(?: class)?)\s+"
    r"(?:(?:_Struct_size_bytes_|alignas)\([^{}\n]*\) )?(?P<name>\w+)"
    r"(?P<specialization><[^{}]*>)?(?: : public [\w:]+)?\s*\{"
    r"(?P<body>[^{}\n]*|.*?\n)\}"
    r"[ \t]*(?P<alias>\w*)[^;]*;",
    re.M | re.S,
)
_FIELD = re.compile(
    r"^ *((?:[\w:]+(?:<[^;{}\n]+?>)?\s+)+\**(?:\w+(?:\[.*?\]|:\d+)?"
    r"|\(\*\w+\)\([^;]*\)));",
    re.M,
)


def _records(
    text: str, namespace: str, definitions: Definitions, offset: int = 0
) -> dict[str, list[Item]]:
    records: dict[str, list[Item]] = {
        "classes": [],
        "structs": [],
        "enums": [],
        "unions": [],
    }
    for match in _RECORD.finditer(text):
        kind = match["kind"]
        name = match["alias"] or match["name"]
        body = match["body"]
        record = {
            "name": name,
            "kind": kind,
            **_origin(text, match.start(), offset),
        }
        if namespace:
            record["qualified_name"] = f"{namespace}::{name}"
        if kind.startswith("enum"):
            body = _expand(re.sub(r"//.*", "", body), definitions)
            record["values"] = [_compact(v) for v in body.split(",") if v.strip()]
            records["enums"].append(record)
            continue
        if namespace and not match["typedef"]:
            line = offset + text.count("\n", 0, match.start("body"))
            body = body.partition("\nprivate:")[0]
            if kind == "class":
                private, _, body = body.partition("\npublic:")
                line += private.count("\n") + 1
            record["template"] = _compact(match["template"] or "")
            record["specialization"] = match["specialization"] or ""
            public = re.sub("^    ", "", body, flags=re.M)
            record["methods"] = _cpp_functions(public, record["qualified_name"], line)
            nested = _records(public, record["qualified_name"], definitions, line)
            record["nested_types"] = [
                item for group in nested.values() for item in group
            ]
            body = re.sub("^     .*", "", body, flags=re.M)
        if name.endswith("_VTBL"):
            body = _expand(body, definitions)
        record["fields"] = [
            {
                **_declarator(field[1]),
                "comment": _origin(body, field.start())["comment"],
            }
            for field in _FIELD.finditer(body)
        ]
        if kind == "class" or match["template"] or record.get("methods"):
            records["classes"].append(record)
        else:
            records[kind + "s"].append(record)
    known = {s["name"] for s in records["structs"]}
    for match in re.finditer(r"^typedef struct \w+\s+(\w+)[,;]", text, re.M):
        if match[1] not in known:
            records["structs"].append({"name": match[1], "opaque": True, "fields": []})
    for match in re.finditer(r"^using (\w+) = ([\w:,<> ]+);", text, re.M):
        alias = {
            "name": match[1],
            "alias_of": match[2],
            "qualified_name": f"{namespace}::{match[1]}",
        }
        group = (
            "classes"
            if any(c["name"] == match[2] for c in records["classes"])
            else "structs"
        )
        records[group].append(alias)
    return records


def c_header(root: Path, name: str, routines: dict[str, Item] | None = None) -> Item:
    source = Path("include/PerfectHash") / name
    text = (root / source).read_text(encoding="utf-8")
    banner = _BANNER.search(text)
    if not banner:
        raise ValueError(f"Missing Cutler module banner in {source}")
    definitions = _definitions(text)
    namespace = re.search(r"^namespace ([\w:]+) \{", text, re.M)
    if namespace:
        text = re.sub(
            r"^namespace [Dd]etail \{.*?^\} // namespace [Dd]etail",
            lambda m: "\n" * m[0].count("\n"),
            text,
            flags=re.M | re.S,
        )
        functions = _cpp_functions(text, namespace[1])
    else:
        if routines is None:
            routines = _routines(root)
        functions = _c_functions(text, routines)
        for call in re.finditer(r"^DECLARE_COMPONENT\(.*\);", text, re.M):
            component = _expand(call[0], definitions)
            for method in _c_functions(component, routines):
                method["line"] = text.count("\n", 0, call.start()) + 1
                functions.append(method)
        functions.sort(key=lambda item: item["line"])
    macros = [
        {"name": m[1], "value": m[2], **_origin(text, m.start())}
        for m in re.finditer(r"^#define +([A-Z][A-Z0-9_]+) +(.+)$", text, re.M)
        if not m[2].endswith("\\") and not m[1].endswith("_API")
    ]
    for m in re.finditer(r"^#define +(PH_\w+)\(([^)]*)\)", text, re.M):
        if m[1] in definitions and not m[1].endswith(("_EXPORT", "_TRY")):
            macros.append(
                {
                    "name": m[1],
                    "parameters": m[2],
                    "value": _compact(definitions[m[1]][1]),
                    **_origin(text, m.start()),
                }
            )
    macros.sort(key=lambda item: item["line"])
    return {
        "name": name,
        "path": source.as_posix(),
        "module_name": banner[1],
        "abstract": dedent(banner[2]).strip(),
        "functions": functions,
        "constants": [
            {"name": m[2], "type": m[1], "value": m[3]}
            for m in re.finditer(r"^constexpr (\w+) (\w+) = (.+);", text, re.M)
        ],
        "macros": macros,
        **_records(text, namespace[1] if namespace else "", definitions),
    }


def c_headers(root: Path) -> list[Item]:
    """Read the ABI, public C++ wrappers and CUDA helpers from one checkout."""
    routines = _routines(root)
    return [c_header(root, name, routines) for name in HEADERS]
