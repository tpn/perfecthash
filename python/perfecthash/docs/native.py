# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Read PerfectHash's message compiler inputs, flag declarations and ETW manifest."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path
from typing import Any

type Record = dict[str, Any]


def _messages(root: Path) -> Iterator[dict[str, str]]:
    text = (root / "src/PerfectHash/PerfectHashErrors.mc").read_text(encoding="utf-8")
    for block in re.split(r"(?m)^(?=MessageId=)", text)[1:]:
        header, marker, body = block.partition("Language=English\n")
        if not marker:
            raise ValueError(f"Missing English message for {block.splitlines()[0]}")
        fields = dict(re.findall(r"(?m)^(\w+)=(\w+)$", header))
        fields["message"] = re.split(r"(?m)^\.$", body, maxsplit=1)[0].strip("\n")
        yield fields


_GROUPS = {
    "CUDA & GPU": "CU CUDA GPU CURAND NVCUDA PTX",
    "JIT & Compilation": "JIT LLVM COMPILE COMPILATION MSBUILD",
    "CLI & Parameters": "COMMANDLINE ARG ARGUMENT PARAMETER PARAMETERS FLAGS USAGE",
    "File & Path I/O": "FILE FILES DIRECTORY PATH FILENAME STREAM MAPPING",
    "System & Memory": "MEMORY ALLOC ALLOCATE ALLOCATED SYSTEM PAGES HEAP THREAD",
    "Keys & Downsizing": "KEY KEYS DOWNSIZING DOWNSIZE PROJECTION",
    "Graph & Solving": (
        "GRAPH GRAPHS SOLVE SOLVING ATTEMPTS VERTEX VERTICES SEED SEEDS "
        "HASH SOLUTION SOLUTIONS COVERAGE"
    ),
}


def _group(symbol: str) -> str:
    words = set(symbol.split("_")[2:])
    for group, terms in _GROUPS.items():
        if words.intersection(terms.split()):
            return group
    return "Runtime & Interfaces"


def errors(root: Path) -> list[Record]:
    header = (root / "include/PerfectHash/PerfectHashErrors.h").read_text(
        encoding="utf-8"
    )
    values = {
        name: int(value, 16)
        for name, value in re.findall(
            r"(?m)^#define\s+(PH_[SIE]_\w+)\s+\(\(HRESULT\)(0x[\da-fA-F]+)L\)",
            header,
        )
    }
    records: list[Record] = []
    for entry in _messages(root):
        symbol = entry["SymbolicName"]
        if not re.match("PH_[SIE]_", symbol):
            continue
        if symbol not in values:
            raise ValueError(f"Missing or duplicate HRESULT for {symbol}")
        value = values.pop(symbol)
        # MC inherits omitted fields (e.g. PH_I_CUDA_OUT_OF_MEMORY). Decode
        # the actual bits instead of inferring severity from a symbol prefix.
        severity = ("Success", "Informational", "Warning", "Fail")[value >> 30]
        message_id = int(entry["MessageId"], 0)
        if (
            value & 0xFFFF != message_id
            or entry.get("Severity", severity) != severity
            or (value >> 16) & 0xFFF != 4
            or entry.get("Facility", "ITF") != "ITF"
        ):
            raise ValueError(f"Message compiler header is stale for {symbol}")
        records.append(
            {
                "symbol": symbol,
                "hex_value": f"0x{value:08X}",
                "message_id": message_id,
                "severity": severity,
                "facility": "ITF",
                "message": " ".join(entry["message"].split()),
                "group": _group(symbol),
            }
        )
    if values:
        raise ValueError(f"Missing messages for {', '.join(sorted(values))}")
    return records


def _usage(text: str) -> Iterator[tuple[str, str, str]]:
    # Adjacent usage lines share a description, sometimes across several
    # aliases or parameter spellings. Deeper indentation belongs to examples.
    for match in re.finditer(
        r"(?m)^(?P<names>(?:    --[^\n]+\n)+)(?P<body>(?:^ {8}[^\n]*\n|^\n)*)",
        text + "\n",
    ):
        synopsis = match["names"].strip().replace("\n    ", "\n")
        description = " ".join(match["body"].split())
        for name in dict.fromkeys(re.findall(r"--(\w+)", synopsis)):
            yield name, synopsis, description


_FLAG_UNIONS = (
    "CONTEXT_BULK_CREATE_FLAGS",
    "CONTEXT_TABLE_CREATE_FLAGS",
    "KEYS_LOAD_FLAGS",
    "TABLE_CREATE_FLAGS",
    "TABLE_COMPILE_FLAGS",
)


def flags(root: Path) -> list[Record]:
    source = root / "src/PerfectHash"
    parser = (source / "ExtractArg.c").read_text(encoding="utf-8")
    # The parameter table also includes programmatic inputs. Look for
    # actual value parsers, including the RNG and priority macro wrappers.
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", parser, flags=re.S)
    # A direct rejection (e.g. ResultsCallback) also tests IS_EQUAL.
    code = re.sub(
        r"if\s*\(IS_EQUAL\(\w+\)\)\s*{\s*return PH_E_INVALID_COMMANDLINE_ARG;\s*}",
        "",
        code,
    )
    parameters = {
        name + "ThreadpoolPriority" if macro.endswith("_TP_PRIORITY") else name
        for macro, name in re.findall(
            r"\b(IS_EQUAL|ADD_PARAM_IF_EQUAL\w*|ADD_RNG_PARAMETER)\(\s*(\w+)",
            code,
        )
    }
    records: dict[str, Record] = {}

    def flag(name: str, group: str) -> Record:
        item = records.setdefault(
            name, {"name": name, "groups": [], "cli": False, "description": ""}
        )
        if group and group not in item["groups"]:
            item["groups"].append(group)
        return item

    # The current headers use bit fields for flags and an X-macro for
    # parameter IDs. Count reserved bits/ordinals without listing them.
    headers = [root / "include/PerfectHash/PerfectHash.h"]
    headers.extend(
        source / f"PerfectHash{part}.h" for part in ("Context", "Table", "Keys")
    )
    for path in headers:
        text = path.read_text(encoding="utf-8")
        for group in _FLAG_UNIONS:
            union = re.search(
                rf"typedef union _PERFECT_HASH_{group} {{(.*?)}} PERFECT_HASH_{group};",
                text,
                re.S,
            )
            if not union:
                continue
            bit = 0
            for field in re.finditer(
                r"(?P<comment>(?:^[ \t]*//[^\n]*\n)*)\s*"
                r"U(?:LONG|LONGLONG) (\w+):(\d+);",
                union[1],
                re.M,
            ):
                name, width = field[2], int(field[3])
                if not name.startswith(("Unused", "Reserved")):
                    item = flag(name, group)
                    comment = " ".join(re.sub(r"(?m)^\s*//", "", field[1]).split())
                    item.setdefault("declarations", []).append(
                        {
                            "group": group,
                            "header": path.name,
                            "bit": bit,
                            "width": width,
                            "comment": comment,
                        }
                    )
                    item["description"] = comment
                bit += width

        macros = text.replace("\\\n", " ")
        for macro, body in re.findall(r"(?m)^#define (\w+)\([^)]*\) (.*)$", macros):
            if macro == "TABLE_CREATE_PARAMETER_TABLE":
                for ordinal, name in enumerate(re.findall(r"ENTRY\((\w+)\)", body), 1):
                    if not name.startswith("Reserved"):
                        flag(name, "TABLE_CREATE_PARAMETERS").update(
                            ordinal=ordinal, cli=name in parameters
                        )
            for name in re.findall(
                r"(?:TableCreate|KeysLoad|BulkCreate)Flags\.(\w+)", body
            ):
                if name in records:
                    records[name].setdefault("accessors", []).append(
                        f"{path.name}:{macro}"
                    )

    # Include parser-only aliases and distinguish native-only bit fields.
    for group, body in re.findall(
        r"PPERFECT_HASH_(\w+_FLAGS) Flags\s*\)\s*\{(.*?)^\}", parser, re.S | re.M
    ):
        if group not in _FLAG_UNIONS:
            continue
        for name in re.findall(r"DECL_ARG\((\w+)\);", body):
            if group != "TABLE_COMPILE_FLAGS" or name.startswith("Jit"):
                flag(name, group)["cli"] = True
    if "KeysSubsetFile" in parameters:
        flag("KeysSubsetFile", "TABLE_CREATE_PARAMETERS")["cli"] = True

    texts = {
        m["SymbolicName"]: m["message"]
        for m in _messages(root)
        if m["SymbolicName"]
        in {"PH_MSG_PERFECT_HASH_USAGE", "PH_MSG_PERFECT_HASH_USAGE_CONTINUED_1"}
    }
    for origin, usage in texts.items():
        for name, synopsis, description in _usage(usage):
            item = flag(name, "")
            item.setdefault("usage_sources", []).append(origin)
            if item.get("synopsis") and item["description"] != description:
                item["message_description"] = item["description"]
            item.update(synopsis=synopsis, description=description)
    return [records[name] for name in sorted(records)]


def etw(root: Path) -> Record:
    source = root / "src/PerfectHash"
    manifest = ET.parse(source / "PerfectHashEvents.man")
    provider = manifest.find(".//{*}provider")
    if provider is None:
        raise ValueError("Missing ETW provider")
    strings = {
        element.attrib["id"]: element.attrib["value"]
        for element in manifest.findall(".//{*}resources[@culture='en-US']//{*}string")
    }
    events: list[Record] = []
    for element in provider.findall("{*}events/{*}event"):
        event: Record = dict(element.attrib)
        key = event["message"].removeprefix("$(string.").removesuffix(")")
        event.update(value=int(event["value"]), message=strings[key])
        events.append(event)

    private = (source / "PerfectHashEventsPrivate.h").read_text(encoding="utf-8")
    wrappers = {
        name: {
            "name": name,
            "parameters": args.split(", ") if args else [],
            "call": call,
        }
        for name, args, call in re.findall(
            r"(?m)^#define (EVENT_WRITE_\w+)\(([^)]*)\)\s+"
            r"(EventWrite[\w#]+|EVENT_WRITE_\w+)\(",
            private.replace("\\\n", " "),
        )
    }
    return {
        "provider": {key: provider.attrib[key] for key in ("name", "guid", "symbol")},
        "keywords": [e.attrib for e in provider.findall("{*}keywords/{*}keyword")],
        "tasks": [
            dict(e.attrib, value=int(e.attrib["value"]))
            for e in provider.findall("{*}tasks/{*}task")
        ],
        "templates": [
            {
                "tid": e.attrib["tid"],
                "fields": [field.attrib for field in e.findall("{*}data")],
            }
            for e in provider.findall("{*}templates/{*}template")
        ],
        "events": events,
        "wrappers": list(wrappers.values()),
    }
