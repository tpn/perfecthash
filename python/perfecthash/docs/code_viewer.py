# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Build-time repository source/symbol indexer and HTML code-reference annotator.

Generates static, content-addressed JSON file bundles and symbol metadata under
`<site_out>/assets/code-viewer/` so guide chapters, API references, developer
docs, and engineering blog posts can open any PerfectHash file, line range,
function, struct, class, trait, error code, or macro inline in the sticky
Right-Hand-Side Code Viewer without a runtime backend.
"""

from __future__ import annotations

import ast
import hashlib
import html
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GITHUB_REPO_URL = "https://github.com/tpn/perfecthash"

_SOURCE_EXTENSIONS = frozenset(
    {
        ".c",
        ".h",
        ".hpp",
        ".cpp",
        ".cc",
        ".cxx",
        ".cu",
        ".cuh",
        ".asm",
        ".s",
        ".S",
        ".py",
        ".rs",
        ".mjs",
        ".js",
        ".cmake",
        ".bat",
        ".cmd",
        ".sv",
        ".v",
        ".rc",
        ".mc",
        ".toml",
    }
)

_SOURCE_PREFIXES = (
    "include/",
    "src/",
    "python/perfecthash/",
    "rust/",
    "wasm/js/",
    "examples/",
    "scripts/",
    "cmake/",
)

_EXAMPLE_PRIMARY_EXT_PRIORITY = (
    ".cu",
    ".cuh",
    ".cpp",
    ".c",
    ".py",
    ".rs",
    ".sv",
    ".mjs",
    ".h",
    ".hpp",
)

# Generic C/Windows primitives, keywords, registers, and short/ambiguous English
# words that must never auto-link when written as bare inline `<code>` tokens.
NO_AUTOLINK_SYMBOLS = frozenset(
    {
        # C / C++ / Rust / Python / JS keywords & standard tokens
        "alignas",
        "alignof",
        "async",
        "atomic",
        "auto",
        "await",
        "break",
        "case",
        "catch",
        "class",
        "const",
        "constexpr",
        "continue",
        "default",
        "delete",
        "double",
        "else",
        "enum",
        "export",
        "extern",
        "false",
        "final",
        "float",
        "function",
        "import",
        "inline",
        "match",
        "mut",
        "namespace",
        "nullptr",
        "override",
        "private",
        "pub",
        "public",
        "register",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "struct",
        "switch",
        "template",
        "throw",
        "trait",
        "true",
        "typedef",
        "typename",
        "union",
        "unsafe",
        "unsigned",
        "usize",
        "virtual",
        "volatile",
        "where",
        "while",
        # Windows / NT primitive typedefs, SAL & standard HRESULTs
        "BOOL",
        "BOOLEAN",
        "BYTE",
        "PBYTE",
        "CHAR",
        "CCHAR",
        "PCHAR",
        "PCCHAR",
        "STR",
        "PSTR",
        "PCSTR",
        "WCHAR",
        "PWCHAR",
        "PWSTR",
        "PCWSTR",
        "SHORT",
        "USHORT",
        "PUSHORT",
        "LONG",
        "PLONG",
        "ULONG",
        "PULONG",
        "LONGLONG",
        "ULONGLONG",
        "PULONGLONG",
        "INT",
        "UINT",
        "INT32",
        "UINT32",
        "INT64",
        "UINT64",
        "UINT32_MAX",
        "UINT64_MAX",
        "INT32_MIN",
        "INT32_MAX",
        "DWORD",
        "PDWORD",
        "DWORD64",
        "PDWORD64",
        "WORD",
        "QWORD",
        "SIZE_T",
        "PSIZE_T",
        "SSIZE_T",
        "LONG_PTR",
        "ULONG_PTR",
        "PULONG_PTR",
        "INT_PTR",
        "UINT_PTR",
        "VOID",
        "PVOID",
        "LPVOID",
        "LPCVOID",
        "PCVOID",
        "HANDLE",
        "PHANDLE",
        "HMODULE",
        "HRESULT",
        "NTSTATUS",
        "LARGE_INTEGER",
        "PLARGE_INTEGER",
        "ULARGE_INTEGER",
        "LIST_ENTRY",
        "PLIST_ENTRY",
        "SLIST_ENTRY",
        "PSLIST_ENTRY",
        "SLIST_HEADER",
        "CRITICAL_SECTION",
        "SRWLOCK",
        "RUNTIME_FUNCTION",
        "PRUNTIME_FUNCTION",
        "MEMORY_BASIC_INFORMATION",
        "CONTEXT",
        "PCONTEXT",
        "NT_TIB",
        "PNT_TIB",
        "MEM_EXTENDED_PARAMETER",
        "MEM_EXTENDED_PARAMETER_EC_CODE",
        "CONTEXT_CONTROL",
        "UNW_FLAG_CHAININFO",
        "FAST_FAIL_INCORRECT_STACK",
        "NULL",
        "TRUE",
        "FALSE",
        "S_OK",
        "S_FALSE",
        "E_FAIL",
        "E_POINTER",
        "E_UNEXPECTED",
        "E_OUTOFMEMORY",
        "E_INVALIDARG",
        "E_NOTIMPL",
        "FORCEINLINE",
        "NOINLINE",
        "INLINE",
        "EXTERN_C",
        "EXTERN_C_BEGIN",
        "EXTERN_C_END",
        "C_ASSERT",
        "ARRAYSIZE",
        "ARGUMENT_PRESENT",
        "SUCCEEDED",
        "FAILED",
        "ASSERT",
        "RELEASE",
        "ZeroMemory",
        "CopyMemory",
        "MoveMemory",
        "FillMemory",
        "_Use_decl_annotations_",
        "_No_competing_thread_begin_",
        "_No_competing_thread_end_",
        "_Struct_size_bytes_",
        # Standard Python / Rust / JS error & builtin names
        "Error",
        "Result",
        "Option",
        "ValueError",
        "TypeError",
        "RuntimeError",
        "MemoryError",
        "OSError",
        "IndexError",
        "KeyError",
        "OverflowError",
        "NotImplementedError",
        "WebAssembly",
        "Uint8Array",
        "Uint32Array",
        "BigUint64Array",
        # Win32 / OS / CRT / CPU / ISA names that are not PerfectHash definitions
        "VirtualAlloc",
        "VirtualAlloc2",
        "VirtualFree",
        "VirtualProtect",
        "ReadProcessMemory",
        "WriteProcessMemory",
        "GetCurrentProcess",
        "GetCurrentThread",
        "DuplicateHandle",
        "GetLastError",
        "GetTickCount64",
        "Sleep",
        "timeBeginPeriod",
        "IsThreadAFiber",
        "IsWow64Process2",
        "ProcessMachineTypeInfo",
        "PssCaptureSnapshot",
        "RtlLookupFunctionEntry",
        "RtlAddFunctionTable",
        "RtlDeleteFunctionTable",
        "RtlIsEcCode",
        "NtCurrentTeb",
        "InterlockedIncrement",
        "InterlockedDecrement",
        "InterlockedExchange",
        "InterlockedCompareExchange",
        "InterlockedCompareExchangePointer",
        "InterlockedPushEntrySList",
        "DbgHelp",
        "AArch64",
        "AMD64",
        "ARM64",
        "ARM64EC",
        "ARM64X",
        "AVX2",
        "AVX512",
        "RDTSC",
        "CNTVCT",
        "CNTVCT_EL0",
        "CNTFRQ_EL0",
        "PACIBSP",
        "LDADDAL",
        # Prose / local variable / concept names that collide with internal identifiers
        "Access",
        "Address",
        "Algorithm",
        "Allocator",
        "Assigned",
        "Attempt",
        "Available",
        "Backend",
        "Base",
        "BaseName",
        "Best",
        "BestGraph",
        "BinaryOnly",
        "Bipartite",
        "Buffer",
        "Buffers",
        "Carry",
        "Changed",
        "Chm01",
        "Chm02",
        "Classic",
        "Close",
        "Code",
        "CodeMap",
        "Codes",
        "CompactPilot",
        "Compile",
        "Concurrency",
        "Context",
        "Count",
        "Create",
        "CreateOnly",
        "Cursor",
        "Data",
        "Dest",
        "Distance",
        "Double",
        "ENTRY",
        "End",
        "EndAddress",
        "EndOfFile",
        "Entry",
        "EntryVas",
        "EpochEncoding",
        "EpochSummary",
        "Event",
        "Events",
        "ExtraRFETable",
        "FIRST_ENTRY",
        "Facility",
        "FastRange",
        "File",
        "FileWork",
        "FindBestGraph",
        "First",
        "FirstGraphWins",
        "Flags",
        "Function",
        "FunctionHook",
        "Graph",
        "Graphs",
        "HEAD",
        "Hash16",
        "HashAllKeysFirst",
        "HashFunction",
        "HashKeys",
        "Header",
        "Index",
        "IndexOnly",
        "Info",
        "Input",
        "Interlocked",
        "Keys",
        "LAST_ENTRY",
        "Lane",
        "Lanes",
        "Layout",
        "Left",
        "Length",
        "Load",
        "Lookup",
        "Mask",
        "MaxTsc",
        "MessageId",
        "Module",
        "MultiplyShiftR",
        "MultiplyShiftRX",
        "Mulshrolate2RX",
        "Mulshrolate4RX",
        "MultiplyXorShiftMultiplyRX",
        "XorShiftMultiplyRX",
        "Name",
        "NoFileIo",
        "NumberOfFunctions",
        "NumberOfKeys",
        "NumberOfModules",
        "Offset",
        "Options",
        "OrderedKeys",
        "Ordinal",
        "Output",
        "OutputMacro",
        "Packed",
        "Parameter",
        "Paranoid",
        "Path",
        "PerAttempt",
        "PilotMphf",
        "Pilots",
        "Prepare",
        "Previous",
        "Quiet",
        "RawDog",
        "RecordCount",
        "Region",
        "Remap",
        "Release",
        "Returns",
        "Right",
        "Save",
        "Second",
        "Seed1",
        "Seed2",
        "Seed3",
        "Seed4",
        "Seed5",
        "Seed8",
        "Severity",
        "Sign",
        "Silent",
        "Size",
        "Slab",
        "Slot",
        "Source",
        "Span",
        "Start",
        "Status",
        "Stolen",
        "Stream",
        "Stripe",
        "Success",
        "Suffix",
        "Sum",
        "Table",
        "TableMode",
        "Target",
        "Test",
        "Thread",
        "TotalTsc",
        "TuneBestGraph",
        "Upper",
        "Used",
        "VUpper",
        "Value",
        "Values",
        "Verb",
        "Verify",
        "Vertex",
        "Words",
        "Workers",
        "Wraps",
        "check",
        "create",
        "index",
        "index_many",
        "prepare",
        "summary",
    }
)

_SAL_TOKEN_RE = re.compile(
    r"^(?:_(?:Acquires|Always|Analysis|At|Benign|COM_Outptr|Check_return|Deref|"
    r"Enum_is_bitflag|Field|Frees_ptr|Guarded_by|In|Inout|Interlocked_operand|"
    r"Must_inspect_result|No_competing_thread|Null|NullNull_terminated|Out|"
    r"Outptr|Post|Pre|Printf_format_string|Readable_elements|Releases|Requires|"
    r"Reserved|Ret|Return_type_success|Struct_size_bytes|Success|"
    r"Use_decl_annotations|When|Writable_elements|drv)(?:_[A-Za-z0-9_]+)*_|"
    r"__drv_[A-Za-z0-9_]+)$"
)

_C_BANNER_RE = re.compile(
    r"/\*\+\+[\s\S]*?Module Name:\s*([^\r\n]+)[\s\S]*?Abstract:\s*([\s\S]*?)--\*/"
)
_ASM_BANNER_RE = re.compile(
    r";\+\+[\s\S]*?;\s*Module Name:\s*\r?\n(?:;\s*\r?\n)?;\s*([^\r\n]+)"
    r"[\s\S]*?;\s*Abstract:\s*\r?\n([\s\S]*?);--"
)
_GITHUB_BLOB_OR_TREE_RE = re.compile(
    r"^https://github\.com/tpn/perfecthash/(blob|tree)/"
    r"([0-9a-fA-F]{7,40}|main|HEAD)/([^#?\s]+?)/?(?:#L(\d+)(?:-L?(\d+))?)?$"
)
_REV_PATH_LINE_RE = re.compile(
    r"^(?:([0-9a-fA-F]{7,40}):)?("
    r"examples/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_./*-]+)?"
    r"|[A-Za-z0-9_./*-]+\.[A-Za-z0-9_]+"
    r"|CMakeLists\.txt"
    r")(?:(?:#L|:)(\d+)(?:-(?:L)?(\d+))?)?$"
)
_LINE_ONLY_REF_RE = re.compile(r"^#L(\d+)(?:-L?(\d+))?$")
_IDENT_OR_QUAL_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*(?:(?:\.|::)[A-Za-z_][A-Za-z0-9_]*)*)"
    r"(?:<[^<>]+>)?(?:\(\))?$"
)


@dataclass(slots=True)
class SymbolRecord:
    name: str
    kind: (
        str  # function | macro | struct | union | enum | class | trait | proc | global
    )
    path: str
    line: int
    end_line: int
    signature: str = ""
    doc: str = ""
    is_definition: bool = True
    is_stub: bool = False
    decl_path: str = ""
    decl_line: int = 0
    decl_end_line: int = 0


@dataclass(slots=True)
class FileRecord:
    path: str
    rev_full: str
    rev_short: str
    blob_id: str
    language: str
    lang_label: str
    content: str
    line_count: int
    byte_size: int
    module_abstract: str = ""
    outline: list[dict[str, Any]] = field(default_factory=list)


def _classify_language(rel_path: str) -> tuple[str, str]:
    p = Path(rel_path)
    name = p.name
    ext = p.suffix.lower()
    if name == "CMakeLists.txt" or ext == ".cmake":
        return "cmake", "CMake"
    if ext == ".c":
        return "c", "Cutler C"
    if ext == ".h":
        return "c", "C Header"
    if ext == ".hpp":
        return "cpp", "C++17 Header"
    if ext in {".cpp", ".cc", ".cxx"}:
        return "cpp", "C++17"
    if ext == ".cu":
        return "cuda", "CUDA C++"
    if ext == ".cuh":
        return "cuda", "CUDA Header"
    if ext == ".asm":
        if "arm64" in name.lower():
            return "arm64asm", "ARM64 / ARM64EC ASM"
        return "masm", "AMD64 MASM"
    if ext == ".s":
        return "asm", "Assembly"
    if ext == ".py":
        return "python", "Python"
    if ext == ".rs":
        return "rust", "Rust"
    if ext in {".mjs", ".js"}:
        return "javascript", "JavaScript ESM"
    if ext in {".bat", ".cmd"}:
        return "batch", "Windows Batch"
    if ext in {".sv", ".v"}:
        return "verilog", "SystemVerilog"
    if ext == ".mc":
        return "text", "Win32 Message File"
    if ext == ".toml":
        return "text", "TOML Manifest"
    return "text", "Source"


def _split_lines(text: str) -> list[str]:
    """Split on LF/CRLF only (matching JS and GitHub, ignoring form-feeds like \\f)."""
    lines = text.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _clean_comment_lines(lines: list[str], prefix: str = "//") -> str:
    cleaned: list[str] = []
    for raw in lines:
        s = raw.strip()
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
        if s:
            cleaned.append(s)
        elif cleaned and cleaned[-1] != "":
            cleaned.append("")
    while cleaned and cleaned[-1] == "":
        cleaned.pop()
    return "\n".join(cleaned)


def _extract_preceding_slash_comment(
    lines: list[str], idx0: int, prefix: str = "//"
) -> str:
    j = idx0 - 1
    while j >= 0 and not lines[j].strip():
        j -= 1
    buf: list[str] = []
    while j >= 0:
        s = lines[j].lstrip()
        if s.startswith("#[") and prefix == "///":
            j -= 1
            continue
        if not s.startswith(prefix):
            break
        buf.append(lines[j])
        j -= 1
    if not buf:
        return ""
    buf.reverse()
    return _clean_comment_lines(buf, prefix)


def _extract_c_abstract(text: str) -> str:
    m = _C_BANNER_RE.search(text[:4096])
    if not m:
        return ""
    lines = [ln.strip() for ln in _split_lines(m.group(2))]
    return " ".join(ln for ln in lines if ln)


def _extract_asm_abstract(text: str) -> str:
    m = _ASM_BANNER_RE.search(text[:4096])
    if not m:
        return ""
    parts: list[str] = []
    for ln in _split_lines(m.group(2)):
        s = ln.strip().lstrip(";").strip()
        if s:
            parts.append(s)
    return " ".join(parts)


_C_NON_FUNC_NAMES = frozenset(
    {
        "if",
        "for",
        "while",
        "switch",
        "return",
        "sizeof",
        "alignof",
        "static_assert",
        "C_ASSERT",
        "DEFINE_GUID",
        "DEFINE_GUID_EX",
        "DECLARE_INTERFACE_",
    }
)


_NOT_IMPL_TOKEN_RE = re.compile(
    r"\b(?:PH_E_NOT_IMPLEMENTED|E_NOTIMPL|PH_TELEMETRY_NOT_IMPLEMENTED)\b"
)
_ONLY_NOT_IMPL_RET_RE = re.compile(
    r"^\(?\s*(?:PH_E_NOT_IMPLEMENTED|E_NOTIMPL|PH_TELEMETRY_NOT_IMPLEMENTED)\s*\)?$"
)
_TRIVIAL_STUB_RET_RE = re.compile(
    r"^return(?:\s+\(?\s*(?:PH_E_NOT_IMPLEMENTED|E_NOTIMPL|"
    r"PH_TELEMETRY_NOT_IMPLEMENTED|E_FAIL|S_OK|FALSE|0|0u|NULL|nullptr)\s*\)?)?$"
)
_UNREF_PARAM_STMT_RE = re.compile(
    r"^(?:UNREFERENCED_PARAMETER\s*\(\s*[A-Za-z_][A-Za-z0-9_]*\s*\)|"
    r"\(\s*void\s*\)\s*[A-Za-z_][A-Za-z0-9_]*)$"
)


def _strip_c_comments(text: str) -> str:
    no_block = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"//.*$", "", no_block, flags=re.M)


def _is_c_stub_function(
    lines: list[str], start_ln: int, end_ln: int, rel_path: str = ""
) -> bool:
    span = lines[max(0, start_ln - 1) : end_ln]
    no_cmt = _strip_c_comments("\n".join(span))
    rets = [r.strip() for r in re.findall(r"\breturn\s+([^;]+);", no_cmt)]
    if rets and all(_ONLY_NOT_IMPL_RET_RE.match(r) for r in rets):
        return True
    if not rets and len(span) <= 25 and _NOT_IMPL_TOKEN_RE.search(no_cmt):
        return True
    if "{" in no_cmt and "}" in no_cmt and len(span) <= 45:
        body_inner = no_cmt.split("{", 1)[1].rsplit("}", 1)[0]
        stmts = [st.strip() for st in body_inner.split(";") if st.strip()]
        non_unref = [st for st in stmts if not _UNREF_PARAM_STMT_RE.match(st)]
        has_unref_cast = len(non_unref) < len(stmts)
        if has_unref_cast or _is_stub_path(rel_path) or _is_compat_path(rel_path):
            if len(non_unref) == 0:
                return True
            if len(non_unref) == 1 and _TRIVIAL_STUB_RET_RE.match(non_unref[0]):
                return True
    return False


def _is_c_opaque_vtbl_struct(lines: list[str], start_ln: int, end_ln: int) -> bool:
    if (end_ln - start_ln + 1) > 7:
        return False
    no_cmt = _strip_c_comments("\n".join(lines[max(0, start_ln - 1) : end_ln]))
    if "{" not in no_cmt or "}" not in no_cmt:
        return False
    body_inner = no_cmt.split("{", 1)[1].rsplit("}", 1)[0]
    fields = [f.strip() for f in body_inner.split(";") if f.strip()]
    if not fields or not re.search(r"\bVtbl$", fields[0]):
        return False
    if len(fields) == 1:
        return True
    return len(fields) == 2 and bool(re.match(r"^SRWLOCK\s+\w+$", fields[1]))


def _is_stub_path(rel_path: str) -> bool:
    return Path(rel_path).stem.endswith("Stub")


def _is_compat_path(rel_path: str) -> bool:
    return not rel_path.endswith((".h", ".hpp", ".cuh")) and Path(
        rel_path
    ).stem.endswith("Compat")


def _is_aux_tree_path(rel_path: str) -> bool:
    return (
        rel_path.startswith(("examples/", "tests/", "scripts/"))
        or "/tests/" in rel_path
    )


def _parse_c_like_symbols(rel_path: str, text: str) -> list[SymbolRecord]:
    lines = _split_lines(text)
    n = len(lines)
    records: list[SymbolRecord] = []

    # Detect primary C++ namespace if present (e.g. `namespace perfecthash::cuda {`)
    active_ns = ""
    for ln in lines[:120]:
        ns_m = re.match(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_:]*)?\s*\{", ln)
        if ns_m and ns_m.group(1):
            active_ns = ns_m.group(1)
            break

    # 1. Preprocessor #define macros (including multi-line backslash X-macros)
    i = 0
    while i < n:
        line = lines[i]
        m = re.match(r"^#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)(\([^)\n]*\))?", line)
        if m:
            name = m.group(1)
            params = m.group(2) or ""
            start_ln = i + 1
            end_i = i
            while end_i < n and lines[end_i].rstrip().endswith("\\"):
                end_i += 1
            end_ln = min(n, end_i + 1)
            if (
                not name.startswith("_PERFECT_HASH_")
                and not name.endswith("_H")
                and not (rel_path.endswith("no_sal2.h") and _SAL_TOKEN_RE.match(name))
            ):
                doc = _extract_preceding_slash_comment(lines, i)
                span_lines = end_ln - start_ln + 1
                sig = (
                    line.strip()
                    if span_lines == 1
                    else f"#define {name}{params}  /* {span_lines:,} lines */"
                )
                records.append(
                    SymbolRecord(
                        name=name,
                        kind="macro",
                        path=rel_path,
                        line=start_ln,
                        end_line=end_ln,
                        signature=sig,
                        doc=doc,
                        is_definition=True,
                    )
                )
            i = end_i + 1
            continue
        i += 1

    # 2. C / C++17 / CUDA struct, class, union, enum blocks (including C++ templates)
    i = 0
    while i < n:
        line = lines[i]
        m = re.match(
            r"^\s*(?:template\s*<[^>{;]+>\s*)?(typedef\s+)?(class|struct|union|enum)"
            r"(?:\s+class)?"
            r"(?:\s+(?:(?:_Struct_size_bytes_|_Return_type_success_|DECLSPEC_ALIGN|alignas|__attribute__)\s*\([^;{]*?\)|_[A-Za-z][A-Za-z0-9_]*_))*"
            r"(?:\s+([A-Za-z_][A-Za-z0-9_]*))?"
            r"(?:\s+final)?\s*(?::[^{;=]+)?\{",
            line,
        )
        if m:
            is_typedef = bool(m.group(1))
            kind = m.group(2)
            tag_name = m.group(3) or ""
            start_i = i
            if i > 0 and lines[i - 1].lstrip().startswith("template"):
                start_i = i - 1
            start_ln = start_i + 1
            doc = _extract_preceding_slash_comment(lines, start_i)
            depth = 0
            j = i
            enum_members: list[tuple[str, int]] = []
            nested_items: list[tuple[str, str, int, int, str]] = []
            while j < n:
                cur = lines[j]
                code_part = cur.split("//", 1)[0]
                if kind == "enum" and depth == 1:
                    em = re.match(
                        r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|/|,|$)", code_part
                    )
                    if em and not em.group(1).startswith(("EXPAND_", "PERFECT_HASH_")):
                        enum_members.append((em.group(1), j + 1))
                elif kind in {"class", "struct"} and depth == 1 and j > i:
                    nm_nested = re.match(
                        r"^\s*(struct|class|enum)\s+([A-Za-z_][A-Za-z0-9_]*)\b[^;]*\{",
                        code_part,
                    )
                    if nm_nested:
                        nested_items.append(
                            (
                                nm_nested.group(1),
                                nm_nested.group(2),
                                j + 1,
                                _find_brace_end(lines, j),
                                cur.strip(),
                            )
                        )
                    else:
                        mm = re.match(
                            r"^\s*(?:PH_VIEW_HD\s+|PH_VIEW_DEVICE\s+|static\s+|inline\s+|constexpr\s+)*"
                            r"[A-Za-z_][A-Za-z0-9_:<>,&\s*]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\(",
                            code_part,
                        )
                        if (
                            mm
                            and mm.group(1) not in _C_NON_FUNC_NAMES
                            and mm.group(1) != tag_name
                        ):
                            nested_items.append(
                                (
                                    "function",
                                    mm.group(1),
                                    j + 1,
                                    _find_brace_end(lines, j),
                                    cur.strip(),
                                )
                            )
                depth += code_part.count("{") - code_part.count("}")
                if depth <= 0 and "}" in code_part:
                    break
                j += 1

            alias_text = ""
            k = j
            while k < n:
                alias_text += " " + lines[k].split("//", 1)[0]
                if ";" in lines[k]:
                    break
                k += 1
            end_ln = min(n, k + 1)
            after_brace = alias_text.split("}", 1)[1] if "}" in alias_text else ""
            after_brace = after_brace.split(";", 1)[0]
            aliases = [
                a.strip().lstrip("*").strip()
                for a in after_brace.split(",")
                if a.strip()
            ]
            aliases = [a for a in aliases if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", a)]
            if (
                not is_typedef
                and not aliases
                and re.fullmatch(r"_[A-Z][A-Z0-9_]{2,}", tag_name)
            ):
                primary = tag_name[1:]
            else:
                primary = aliases[0] if (is_typedef and aliases) else tag_name
            if primary:
                struct_is_stub = kind == "struct" and _is_c_opaque_vtbl_struct(
                    lines, start_ln, end_ln
                )
                td_prefix = "typedef " if is_typedef else ""
                sig = f"{td_prefix}{kind} {tag_name or primary}".strip()
                records.append(
                    SymbolRecord(
                        name=primary,
                        kind=kind,
                        path=rel_path,
                        line=start_ln,
                        end_line=end_ln,
                        signature=sig,
                        doc=doc,
                        is_definition=True,
                        is_stub=struct_is_stub,
                    )
                )
                extra_names = [tag_name, *aliases]
                if active_ns:
                    extra_names.append(f"{active_ns}::{primary}")
                for extra in extra_names:
                    if extra and extra != primary:
                        records.append(
                            SymbolRecord(
                                name=extra,
                                kind=kind,
                                path=rel_path,
                                line=start_ln,
                                end_line=end_ln,
                                signature=f"{sig} ({extra})",
                                doc=doc,
                                is_definition=True,
                                is_stub=struct_is_stub,
                            )
                        )
                for n_kind, n_name, n_l1, n_l2, n_sig in nested_items:
                    qual = f"{primary}::{n_name}"
                    records.append(
                        SymbolRecord(
                            name=qual,
                            kind=n_kind,
                            path=rel_path,
                            line=n_l1,
                            end_line=min(end_ln, n_l2),
                            signature=f"{qual} — {n_sig}",
                            doc="",
                            is_definition=True,
                        )
                    )
            for em_name, em_ln in enum_members:
                if em_name.startswith(
                    ("PH_E_", "PH_I_", "PH_S_", "PerfectHash", "PhOnline")
                ):
                    records.append(
                        SymbolRecord(
                            name=em_name,
                            kind="enum",
                            path=rel_path,
                            line=em_ln,
                            end_line=em_ln,
                            signature=f"{em_name} (in {primary or kind})",
                            doc="",
                            is_definition=True,
                        )
                    )
            i = max(i + 1, k + 1)
            continue
        i += 1

    # 3. Cutler column-0 functions, API declarations, fn-pointer typedefs & inlines
    i = 0
    while i < n:
        line = lines[i]
        m_col0 = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)$", line)
        m_typedef_fp = (
            None
            if m_col0
            else re.match(
                r"^\((?:[A-Z_]+\s+)?([A-Za-z_][A-Za-z0-9_]*)\)\s*\((.*)$", line
            )
        )
        m_inline = (
            None
            if (m_col0 or m_typedef_fp)
            else re.match(
                r"^(?:PH_[A-Z0-9_]+_API\s+|static\s+|FORCEINLINE\s+|INLINE\s+|inline\s+|__forceinline\s+|__global__\s+|__device__\s+|__host__\s+)+"
                r"[A-Za-z_][A-Za-z0-9_*\s]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)$",
                line,
            )
        )
        m_fn = m_col0 or m_typedef_fp or m_inline
        if m_fn:
            fn_name = m_fn.group(1)
            is_fp_typedef = m_typedef_fp is not None
            if (
                fn_name not in _C_NON_FUNC_NAMES
                and (is_fp_typedef or not re.fullmatch(r"[A-Z][A-Z0-9_]+", fn_name))
                and not fn_name.startswith(("EXPAND_", "_"))
            ):
                start_i = i
                while start_i > 0:
                    prev = lines[start_i - 1].strip()
                    if not prev or prev.startswith(
                        ("//", "/*", "*", "--*/", "#", "}", ";")
                    ):
                        break
                    if re.match(r"^[A-Za-z_][A-Za-z0-9_*\s()]*$", prev):
                        start_i -= 1
                    else:
                        break
                paren_depth = 0
                p_end = i
                while p_end < min(n, i + 45):
                    code_s = lines[p_end].split("//", 1)[0]
                    paren_depth += code_s.count("(") - code_s.count(")")
                    if paren_depth <= 0 and ")" in code_s:
                        break
                    p_end += 1

                if p_end < min(n, i + 45):
                    sig_lines = [
                        re.sub(r"\s+", " ", lines[x].strip())
                        for x in range(start_i, p_end + 1)
                    ]
                    signature = " ".join(s for s in sig_lines if s)
                    after_p = lines[p_end].split(")", 1)[-1].strip()
                    scan = p_end + 1
                    banner_doc = ""
                    if after_p == ";" or after_p.endswith(";"):
                        doc = _extract_preceding_slash_comment(lines, start_i)
                        records.append(
                            SymbolRecord(
                                name=fn_name,
                                kind="function",
                                path=rel_path,
                                line=start_i + 1,
                                end_line=p_end + 1,
                                signature=signature.rstrip(";").strip(),
                                doc=doc,
                                is_definition=False,
                            )
                        )
                        i = p_end + 1
                        continue

                    while scan < n and not lines[scan].strip():
                        scan += 1
                    if scan < n and lines[scan].lstrip().startswith("/*"):
                        b_start = scan
                        while scan < n and "*/" not in lines[scan]:
                            scan += 1
                        raw_banner = "\n".join(lines[b_start : min(n, scan + 1)])
                        rd = re.search(
                            r"Routine Description:\s*([\s\S]*?)"
                            r"(?:Arguments:|Return Value:|--\*/|\*/)",
                            raw_banner,
                        )
                        if rd:
                            banner_doc = " ".join(
                                ln.strip()
                                for ln in rd.group(1).splitlines()
                                if ln.strip()
                            )
                        scan += 1
                        while scan < n and not lines[scan].strip():
                            scan += 1

                    has_open_brace = "{" in after_p or (
                        scan < n and lines[scan].lstrip().startswith("{")
                    )
                    if has_open_brace:
                        b_line = p_end if "{" in after_p else scan
                        # Column-0 `}` is exact in CNF; brace-depth handles inlines.
                        end_body = b_line
                        if lines[b_line].startswith("{"):
                            end_body = b_line + 1
                            while end_body < n and not lines[end_body].startswith("}"):
                                end_body += 1
                        else:
                            b_depth = 0
                            end_body = b_line
                            while end_body < n:
                                c_part = lines[end_body].split("//", 1)[0]
                                b_depth += c_part.count("{") - c_part.count("}")
                                if b_depth <= 0 and "}" in c_part:
                                    break
                                end_body += 1
                        end_ln = min(n, end_body + 1)
                        fn_start_ln = start_i + 1
                        doc = banner_doc or _extract_preceding_slash_comment(
                            lines, start_i
                        )
                        records.append(
                            SymbolRecord(
                                name=fn_name,
                                kind="function",
                                path=rel_path,
                                line=fn_start_ln,
                                end_line=end_ln,
                                signature=signature.rstrip("{").strip(),
                                doc=doc,
                                is_definition=True,
                                is_stub=_is_c_stub_function(
                                    lines, fn_start_ln, end_ln, rel_path
                                ),
                            )
                        )
                        i = max(i + 1, end_body + 1)
                        continue
        i += 1

    # 4. File-scope globals/statics (PhArm64ExitBase, PhCurrent, _dtoa_Allocator)
    for idx, line in enumerate(lines):
        m_glob = re.match(
            r"^(?:static\s+)?(?:__declspec\(thread\)\s+)?(?:volatile\s+)?"
            r"(?:ULONG64|ULONG|LONG|PVOID|PALLOCATOR|PPH_WIN_THREAD|SLIST_HEADER)\s+\*?"
            r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|;|\[)",
            line,
        )
        if m_glob:
            gname = m_glob.group(1)
            if gname.startswith(("Ph", "_dtoa")):
                records.append(
                    SymbolRecord(
                        name=gname,
                        kind="global",
                        path=rel_path,
                        line=idx + 1,
                        end_line=idx + 1,
                        signature=line.strip().rstrip(";"),
                        doc=_extract_preceding_slash_comment(lines, idx),
                        is_definition=True,
                    )
                )

    return records


def _parse_asm_symbols(rel_path: str, text: str) -> list[SymbolRecord]:
    lines = _split_lines(text)
    n = len(lines)
    records: list[SymbolRecord] = []
    i = 0
    while i < n:
        line = lines[i]
        m_proc = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+(?:proc|PROC)\b(.*)$", line)
        if m_proc:
            name = m_proc.group(1)
            start_ln = i + 1
            j = i + 1
            while j < n and not re.match(
                rf"^\s*(?:{re.escape(name)}\s+)?(?:endp|ENDP)\b", lines[j]
            ):
                j += 1
            end_ln = min(n, j + 1)
            records.append(
                SymbolRecord(
                    name=name,
                    kind="proc",
                    path=rel_path,
                    line=start_ln,
                    end_line=end_ln,
                    signature=line.strip(),
                    doc=_extract_preceding_slash_comment(lines, i, ";"),
                    is_definition=True,
                )
            )
            i = j + 1
            continue

        m_mac = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+macro\b(.*)$", line, re.I)
        if m_mac and m_mac.group(1).upper() != "MACRO":
            name = m_mac.group(1)
            start_ln = i + 1
            j = i + 1
            while j < n and not re.match(r"^\s*endm\b", lines[j], re.I):
                j += 1
            end_ln = min(n, j + 1)
            records.append(
                SymbolRecord(
                    name=name,
                    kind="macro",
                    path=rel_path,
                    line=start_ln,
                    end_line=end_ln,
                    signature=line.strip(),
                    doc="",
                    is_definition=True,
                )
            )
            i = j + 1
            continue

        if re.match(r"^\s*MACRO\s*$", line) and i + 1 < n:
            nm = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\b", lines[i + 1])
            if nm:
                name = nm.group(1)
                start_ln = i + 1
                j = i + 2
                while j < n and not re.match(r"^\s*MEND\b", lines[j]):
                    j += 1
                end_ln = min(n, j + 1)
                records.append(
                    SymbolRecord(
                        name=name,
                        kind="macro",
                        path=rel_path,
                        line=start_ln,
                        end_line=end_ln,
                        signature=f"MACRO {lines[i + 1].strip()}",
                        doc="",
                        is_definition=True,
                    )
                )
                i = j + 1
                continue

        m_leaf = re.match(
            r"^\s*(?:LEAF_ENTRY|NESTED_ENTRY)\s+([A-Za-z_][A-Za-z0-9_]*)\b", line
        )
        if m_leaf:
            name = m_leaf.group(1)
            start_ln = i + 1
            j = i + 1
            while j < n and not re.match(r"^\s*(?:LEAF_END|NESTED_END)\b", lines[j]):
                j += 1
            end_ln = min(n, j + 1)
            records.append(
                SymbolRecord(
                    name=name,
                    kind="proc",
                    path=rel_path,
                    line=start_ln,
                    end_line=end_ln,
                    signature=line.strip(),
                    doc="",
                    is_definition=True,
                )
            )
            i = j + 1
            continue

        i += 1
    return records


def _parse_python_symbols(rel_path: str, text: str) -> tuple[str, list[SymbolRecord]]:
    try:
        tree = ast.parse(text, filename=rel_path)
    except SyntaxError:
        return "", []
    mod_doc = _split_lines((ast.get_docstring(tree) or "").strip())
    abstract = mod_doc[0].strip() if mod_doc else ""
    lines = _split_lines(text)
    records: list[SymbolRecord] = []

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            doc = (ast.get_docstring(node) or "").strip()
            end_ln = node.end_lineno or node.lineno
            hdr = lines[node.lineno - 1].strip().rstrip(":")
            records.append(
                SymbolRecord(
                    name=node.name,
                    kind="class",
                    path=rel_path,
                    line=node.lineno,
                    end_line=end_ln,
                    signature=hdr,
                    doc=doc.splitlines()[0] if doc else "",
                    is_definition=True,
                )
            )
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if sub.name.startswith("_") and sub.name != "__init__":
                        continue
                    sdoc = (ast.get_docstring(sub) or "").strip()
                    shdr = lines[sub.lineno - 1].strip().rstrip(":")
                    shdr_clean = shdr.removeprefix("def ").removeprefix("async def ")
                    records.append(
                        SymbolRecord(
                            name=f"{node.name}.{sub.name}",
                            kind="function",
                            path=rel_path,
                            line=sub.lineno,
                            end_line=sub.end_lineno or sub.lineno,
                            signature=f"{node.name}.{shdr_clean}",
                            doc=sdoc.splitlines()[0] if sdoc else "",
                            is_definition=True,
                        )
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_"):
                continue
            doc = (ast.get_docstring(node) or "").strip()
            hdr = lines[node.lineno - 1].strip().rstrip(":")
            records.append(
                SymbolRecord(
                    name=node.name,
                    kind="function",
                    path=rel_path,
                    line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    signature=hdr,
                    doc=doc.splitlines()[0] if doc else "",
                    is_definition=True,
                )
            )
    return abstract, records


def _find_brace_end_info(lines: list[str], start_idx: int) -> tuple[int, bool]:
    n = len(lines)
    depth = 0
    saw_open = False
    j = start_idx
    while j < n:
        code_part = lines[j].split("//", 1)[0]
        opens = code_part.count("{")
        closes = code_part.count("}")
        if opens:
            saw_open = True
        depth += opens - closes
        if saw_open and depth <= 0:
            return j + 1, True
        if not saw_open and ";" in code_part:
            return j + 1, False
        j += 1
    return min(n, start_idx + 1), saw_open


def _find_brace_end(lines: list[str], start_idx: int) -> int:
    end_ln, _ = _find_brace_end_info(lines, start_idx)
    return end_ln


def _parse_rust_symbols(rel_path: str, text: str) -> tuple[str, list[SymbolRecord]]:
    lines = _split_lines(text)
    n = len(lines)
    mod_docs = [
        ln.strip().removeprefix("//!").strip()
        for ln in lines[:40]
        if ln.strip().startswith("//!")
    ]
    abstract = " ".join(d for d in mod_docs if d)
    records: list[SymbolRecord] = []
    type_aliases: dict[str, str] = {}

    i = 0
    while i < n:
        line = lines[i]
        m_type = re.match(
            r"^\s*pub(?:\([^)]*\))?\s+type\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)",
            line,
        )
        if m_type:
            alias_name, target_type = m_type.group(1), m_type.group(2)
            type_aliases[alias_name] = target_type
            records.append(
                SymbolRecord(
                    name=alias_name,
                    kind="struct",
                    path=rel_path,
                    line=i + 1,
                    end_line=i + 1,
                    signature=line.strip().rstrip(";"),
                    doc=_extract_preceding_slash_comment(lines, i, "///"),
                    is_definition=True,
                )
            )
            i += 1
            continue

        m_item = re.match(
            r"^\s*(?:pub(?:\([^)]*\))?\s+)?(struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)\b",
            line,
        )
        if m_item:
            kind, name = m_item.group(1), m_item.group(2)
            end_ln = _find_brace_end(lines, i)
            rust_opaque_stub = (
                kind == "struct"
                and (end_ln - i) <= 6
                and "_private: [u8; 0]" in "\n".join(lines[i:end_ln])
            )
            records.append(
                SymbolRecord(
                    name=name,
                    kind=kind,
                    path=rel_path,
                    line=i + 1,
                    end_line=end_ln,
                    signature=line.strip().rstrip("{").strip(),
                    doc=_extract_preceding_slash_comment(lines, i, "///"),
                    is_definition=True,
                    is_stub=rust_opaque_stub,
                )
            )
            i = max(i + 1, end_ln)
            continue

        m_impl = re.match(
            r"^\s*impl(?:<[^>]+>)?\s+(?:[A-Za-z_][A-Za-z0-9_:<>]*\s+for\s+)?"
            r"([A-Za-z_][A-Za-z0-9_]*)(?:<[^>]+>)?\s*(?:where[^{]+)?\{",
            line,
        )
        if m_impl:
            owner = m_impl.group(1)
            impl_end = _find_brace_end(lines, i)
            j = i + 1
            while j < min(n, impl_end - 1):
                fn_m = re.match(
                    r"^\s*pub(?:\([^)]*\))?\s+(?:unsafe\s+|const\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\b",
                    lines[j],
                )
                if fn_m:
                    mname = fn_m.group(1)
                    fn_end = _find_brace_end(lines, j)
                    fdoc = _extract_preceding_slash_comment(lines, j, "///")
                    fsig = f"{owner}::{mname}"
                    records.append(
                        SymbolRecord(
                            name=fsig,
                            kind="function",
                            path=rel_path,
                            line=j + 1,
                            end_line=min(impl_end, fn_end),
                            signature=f"{owner}::{lines[j].strip().rstrip('{').strip()}",
                            doc=fdoc,
                            is_definition=True,
                        )
                    )
                    for alias_name, target in type_aliases.items():
                        if target == owner:
                            alias_sig = f"{alias_name}::{mname} ({owner}::{mname})"
                            records.append(
                                SymbolRecord(
                                    name=f"{alias_name}::{mname}",
                                    kind="function",
                                    path=rel_path,
                                    line=j + 1,
                                    end_line=min(impl_end, fn_end),
                                    signature=alias_sig,
                                    doc=fdoc,
                                    is_definition=True,
                                )
                            )
                    j = max(j + 1, fn_end)
                    continue
                j += 1
            i = max(i + 1, impl_end)
            continue

        m_fn = re.match(
            r"^\s*pub(?:\([^)]*\))?\s+(?:unsafe\s+|const\s+|extern\s+\"C\"\s+)*fn\s+([A-Za-z_][A-Za-z0-9_]*)\b",
            line,
        )
        if m_fn:
            fname = m_fn.group(1)
            end_ln, has_body = _find_brace_end_info(lines, i)
            records.append(
                SymbolRecord(
                    name=fname,
                    kind="function",
                    path=rel_path,
                    line=i + 1,
                    end_line=end_ln,
                    signature=line.strip().rstrip("{;").strip(),
                    doc=_extract_preceding_slash_comment(lines, i, "///"),
                    is_definition=has_body,
                )
            )
            i = max(i + 1, end_ln)
            continue

        i += 1
    return abstract, records


def _find_js_initializer_end(lines: list[str], start_idx: int) -> int:
    n = len(lines)
    depth = 0
    j = start_idx
    while j < n:
        code_part = lines[j].split("//", 1)[0]
        for ch in code_part:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
        if depth == 0 and ";" in code_part:
            return j + 1
        if j > start_idx and depth == 0 and not code_part.strip():
            return j
        j += 1
    return min(n, start_idx + 1)


def _parse_js_symbols(rel_path: str, text: str) -> list[SymbolRecord]:
    lines = _split_lines(text)
    n = len(lines)
    records: list[SymbolRecord] = []
    i = 0
    while i < n:
        line = lines[i]
        m = re.match(
            r"^\s*export\s+(?:default\s+)?(?:async\s+)?(function|class|const)\s+([A-Za-z_$][A-Za-z0-9_$]*)\b",
            line,
        )
        if m:
            raw_kind, name = m.group(1), m.group(2)
            kind = (
                "class"
                if raw_kind == "class"
                else ("global" if raw_kind == "const" else "function")
            )
            end_ln = (
                _find_js_initializer_end(lines, i)
                if raw_kind == "const"
                else _find_brace_end(lines, i)
            )
            records.append(
                SymbolRecord(
                    name=name,
                    kind=kind,
                    path=rel_path,
                    line=i + 1,
                    end_line=end_ln,
                    signature=line.strip().rstrip("{").strip(),
                    doc=_extract_preceding_slash_comment(lines, i, "//"),
                    is_definition=True,
                )
            )
            i = max(i + 1, end_ln)
            continue
        i += 1
    return records


class RepoCodeIndex:
    """Indexes PerfectHash tracked files, historical git revisions, and symbols."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()
        self._rev_cache: dict[str, str | None] = {}
        self.head_full = self._probe_head_rev()
        self.head_short = self.head_full[:8]
        self.worktree_clean = self._probe_worktree_clean()
        self._rev_cache.update(
            {
                "": self.head_full,
                "HEAD": self.head_full,
                "main": self.head_full,
                self.head_full: self.head_full,
                self.head_short: self.head_full,
            }
        )
        self.tracked_paths: set[str] = set()
        self.by_basename: dict[str, list[str]] = {}
        self.example_primary: dict[str, str] = {}
        self.symbols_by_name: dict[str, list[SymbolRecord]] = {}
        self._file_cache: dict[tuple[str, str], FileRecord] = {}
        self._used_blobs: dict[str, FileRecord] = {}
        self._build_head_index()

    def _probe_head_rev(self) -> str:
        try:
            res = subprocess.run(
                ["git", "-C", str(self.repo_root), "rev-parse", "HEAD^{commit}"],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            return "main"
        return res.stdout.strip() if res.returncode == 0 else "main"

    def _probe_worktree_clean(self) -> bool:
        if self.head_full == "main":
            return True
        try:
            res = subprocess.run(
                [
                    "git",
                    "-C",
                    str(self.repo_root),
                    "status",
                    "--porcelain",
                    "--untracked-files=no",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            return True
        return res.returncode == 0 and not res.stdout.strip()

    def _git_rev_parse(self, rev: str) -> str | None:
        if rev in self._rev_cache:
            return self._rev_cache[rev]
        if rev in {"main", "HEAD", ""}:
            self._rev_cache[rev] = self.head_full
            return self.head_full
        try:
            res = subprocess.run(
                ["git", "-C", str(self.repo_root), "rev-parse", f"{rev}^{{commit}}"],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            self._rev_cache[rev] = None
            return None
        resolved = res.stdout.strip() if res.returncode == 0 else None
        self._rev_cache[rev] = resolved
        return resolved

    def _read_git_file(self, rev_full: str, rel_path: str) -> str | None:
        if rev_full == "main" or (rev_full == self.head_full and self.worktree_clean):
            disk = self.repo_root / rel_path
            if disk.is_file():
                return disk.read_text(encoding="utf-8", errors="replace")
        try:
            res = subprocess.run(
                ["git", "-C", str(self.repo_root), "show", f"{rev_full}:{rel_path}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except FileNotFoundError:
            return None
        if res.returncode != 0:
            return None
        return res.stdout

    def _is_viewable_github_path(self, rel_path: str) -> bool:
        p = Path(rel_path)
        return p.name == "CMakeLists.txt" or p.suffix.lower() in _SOURCE_EXTENSIONS

    def _is_indexable_path(self, rel_path: str) -> bool:
        p = Path(rel_path)
        if p.name == "CMakeLists.txt":
            return True
        if p.suffix.lower() not in _SOURCE_EXTENSIONS:
            return False
        if rel_path.startswith("docs/"):
            return False
        return rel_path.startswith(_SOURCE_PREFIXES)

    def _list_repo_files(self) -> list[str]:
        try:
            res = subprocess.run(
                ["git", "-C", str(self.repo_root), "ls-files"],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            res = None
        if res is not None and res.returncode == 0:
            return res.stdout.splitlines()
        # Fallback for `git archive` or source-tarball trees without `.git`
        found: list[str] = []
        root_cmake = self.repo_root / "CMakeLists.txt"
        if root_cmake.is_file():
            found.append("CMakeLists.txt")
        for prefix in _SOURCE_PREFIXES:
            sub = self.repo_root / prefix.rstrip("/")
            if not sub.exists():
                continue
            if sub.is_file():
                found.append(sub.relative_to(self.repo_root).as_posix())
            else:
                for p in sub.rglob("*"):
                    if p.is_file():
                        found.append(p.relative_to(self.repo_root).as_posix())
        return sorted(set(found))

    def _build_head_index(self) -> None:
        by_example_dir: dict[str, list[str]] = {}
        for raw in self._list_repo_files():
            rel = raw.strip()
            if not rel or not self._is_indexable_path(rel):
                continue
            self.tracked_paths.add(rel)
            base = Path(rel).name
            self.by_basename.setdefault(base, []).append(rel)
            parts = Path(rel).parts
            if len(parts) >= 3 and parts[0] == "examples":
                ex_dir = f"examples/{parts[1]}"
                by_example_dir.setdefault(ex_dir, []).append(rel)

        # Pick primary source file for each `examples/<slug>` directory
        for ex_dir, files in by_example_dir.items():
            slug = ex_dir.split("/", 1)[1].replace("-", "_")

            def _ex_rank(fp: str, _slug: str = slug) -> tuple[int, int, str]:
                p = Path(fp)
                ext = p.suffix.lower()
                ext_idx = (
                    _EXAMPLE_PRIMARY_EXT_PRIORITY.index(ext)
                    if ext in _EXAMPLE_PRIMARY_EXT_PRIORITY
                    else 99
                )
                stem_match = (
                    0
                    if _slug in p.stem.lower().replace("-", "_")
                    or "main" in p.stem.lower()
                    else 1
                )
                return (ext_idx, stem_match, fp)

            self.example_primary[ex_dir] = sorted(files, key=_ex_rank)[0]

        for rel in sorted(self.tracked_paths):
            rec = self.get_file_record("HEAD", rel)
            if rec is None:
                continue
            for item in rec.outline:
                sym = SymbolRecord(
                    name=item["name"],
                    kind=item["kind"],
                    path=rel,
                    line=item["line"],
                    end_line=item["end_line"],
                    signature=item.get("signature", ""),
                    doc=item.get("doc", ""),
                    is_definition=item.get("is_definition", True),
                    is_stub=item.get("is_stub", False),
                )
                self.symbols_by_name.setdefault(sym.name, []).append(sym)
                for alias in item.get("aliases", []):
                    asym = SymbolRecord(
                        name=alias,
                        kind=sym.kind,
                        path=rel,
                        line=sym.line,
                        end_line=sym.end_line,
                        signature=sym.signature,
                        doc=sym.doc,
                        is_definition=sym.is_definition,
                        is_stub=sym.is_stub,
                    )
                    self.symbols_by_name.setdefault(alias, []).append(asym)

        # Cross-link C/C++/CUDA header declarations <-> native implementations
        for sym_list in self.symbols_by_name.values():
            defs = sorted(
                (
                    s
                    for s in sym_list
                    if s.is_definition
                    and not s.path.endswith(
                        (".h", ".hpp", ".cuh", ".rs", ".py", ".mjs")
                    )
                ),
                key=lambda s: (
                    _is_aux_tree_path(s.path),
                    s.is_stub,
                    _is_stub_path(s.path),
                    s.path.startswith("rust/perfecthash-sys/"),
                    _is_compat_path(s.path),
                    s.path,
                    s.line,
                ),
            )
            decls = sorted(
                (s for s in sym_list if s.path.endswith((".h", ".hpp", ".cuh"))),
                key=lambda s: (
                    _is_aux_tree_path(s.path),
                    not s.path.startswith("include/"),
                    s.path,
                    s.line,
                ),
            )
            if defs and decls:
                primary_def = defs[0]
                primary_decl = decls[0]
                for d in defs:
                    d.decl_path = primary_decl.path
                    d.decl_line = primary_decl.line
                    d.decl_end_line = primary_decl.end_line
                for dc in decls:
                    dc.decl_path = primary_def.path
                    dc.decl_line = primary_def.line
                    dc.decl_end_line = primary_def.end_line

    def get_file_record(
        self, rev: str, rel_path: str, *, mark_used: bool = False
    ) -> FileRecord | None:
        rev_full = self._git_rev_parse(rev)
        if rev_full is None:
            return None
        key = (rev_full, rel_path)
        cached = self._file_cache.get(key)
        if cached is not None:
            if mark_used:
                self._used_blobs[cached.blob_id] = cached
            return cached

        text = self._read_git_file(rev_full, rel_path)
        if text is None:
            return None

        rev_short = rev_full[:8]
        digest = hashlib.sha256(
            f"{rev_full}:{rel_path}\n".encode() + text.encode()
        ).hexdigest()[:16]
        lang, lang_label = _classify_language(rel_path)
        lines_count = len(_split_lines(text))
        byte_size = len(text.encode())

        abstract = ""
        raw_syms: list[SymbolRecord] = []
        if lang in {"c", "cpp", "cuda"}:
            abstract = _extract_c_abstract(text)
            raw_syms = _parse_c_like_symbols(rel_path, text)
        elif lang in {"masm", "arm64asm", "asm"}:
            abstract = _extract_asm_abstract(text)
            raw_syms = _parse_asm_symbols(rel_path, text)
        elif lang == "python":
            abstract, raw_syms = _parse_python_symbols(rel_path, text)
        elif lang == "rust":
            abstract, raw_syms = _parse_rust_symbols(rel_path, text)
        elif lang == "javascript":
            raw_syms = _parse_js_symbols(rel_path, text)

        by_line: dict[tuple[int, str], dict[str, Any]] = {}
        for s in raw_syms:
            lkey = (s.line, s.kind)
            if lkey not in by_line:
                by_line[lkey] = {
                    "name": s.name,
                    "kind": s.kind,
                    "line": s.line,
                    "end_line": s.end_line,
                    "signature": s.signature,
                    "doc": s.doc,
                    "is_definition": s.is_definition,
                    "is_stub": s.is_stub,
                    "aliases": [],
                }
            elif s.name != by_line[lkey]["name"]:
                by_line[lkey]["aliases"].append(s.name)

        outline = sorted(
            by_line.values(), key=lambda item: (item["line"], item["name"])
        )
        rec = FileRecord(
            path=rel_path,
            rev_full=rev_full,
            rev_short=rev_short,
            blob_id=digest,
            language=lang,
            lang_label=lang_label,
            content=text,
            line_count=lines_count,
            byte_size=byte_size,
            module_abstract=abstract,
            outline=outline,
        )
        self._file_cache[key] = rec
        if mark_used:
            self._used_blobs[rec.blob_id] = rec
        return rec

    def resolve_path(
        self,
        raw_path: str,
        affinity_prefixes: tuple[str, ...] = (),
        *,
        has_line_ref: bool = False,
    ) -> str | None:
        cleaned = raw_path.strip().lstrip("./").rstrip("/")
        if cleaned == "CMakeLists.txt" and not has_line_ref:
            return None
        if cleaned == "src/PerfectHash/*Csv*.h":
            return "src/PerfectHash/BulkCreateBestCsv.h"
        if cleaned in self.tracked_paths:
            return cleaned
        if cleaned in self.example_primary:
            return self.example_primary[cleaned]
        if "/" in cleaned:
            matches = [p for p in self.tracked_paths if p.endswith("/" + cleaned)]
            if len(matches) == 1:
                return matches[0]
            if matches and affinity_prefixes:
                pref = [p for p in matches if p.startswith(affinity_prefixes)]
                if len(pref) == 1:
                    return pref[0]
            return None
        cands = self.by_basename.get(cleaned, [])
        if len(cands) == 1:
            return cands[0]
        if len(cands) > 1 and affinity_prefixes:
            pref = [p for p in cands if p.startswith(affinity_prefixes)]
            if len(pref) == 1:
                return pref[0]
        return None

    def resolve_symbol(
        self,
        raw_sym: str,
        affinity_prefixes: tuple[str, ...] = (),
        preferred_path: str | None = None,
    ) -> SymbolRecord | None:
        m_q = _IDENT_OR_QUAL_RE.match(raw_sym.strip())
        if not m_q:
            return None
        name = m_q.group(1)
        if (
            len(name) < 5
            or name in NO_AUTOLINK_SYMBOLS
            or _SAL_TOKEN_RE.match(name) is not None
        ):
            return None

        cands = self.symbols_by_name.get(name)
        if not cands and ("::" in name or "." in name):
            sep = "::" if "::" in name else "."
            parts = name.split(sep)
            if parts[0] in NO_AUTOLINK_SYMBOLS or len(parts[0]) < 3:
                return None
            # Try tail pair `Owner::Member` or `Owner.Member`, or unqualified `Name`
            tail2_cpp = f"{parts[-2]}::{parts[-1]}"
            tail2_py = f"{parts[-2]}.{parts[-1]}"
            cands = (
                self.symbols_by_name.get(tail2_cpp)
                or self.symbols_by_name.get(tail2_py)
                or (
                    self.symbols_by_name.get(parts[-1])
                    if parts[-1] not in NO_AUTOLINK_SYMBOLS
                    and _SAL_TOKEN_RE.match(parts[-1]) is None
                    and len(parts[-1]) >= 5
                    else None
                )
            )
        if not cands:
            return None
        # Exclude `examples/` bare matches when affinity targets core `src/`/`include/`.
        if affinity_prefixes and not any(
            p.startswith("examples/") for p in affinity_prefixes
        ):
            core_cands = [s for s in cands if not s.path.startswith("examples/")]
            if not core_cands:
                return None
            cands = core_cands
        # Native-only chapters (`include/` / `src/` affinity) must not fall back to
        # unrelated Python, Rust, or JavaScript identifiers on generic token names.
        if affinity_prefixes and all(
            p.startswith(("include/", "src/")) for p in affinity_prefixes
        ):
            native_cands = [
                s for s in cands if not s.path.endswith((".py", ".rs", ".mjs", ".js"))
            ]
            if not native_cands:
                return None
            cands = native_cands

        rust_primary = bool(
            affinity_prefixes and affinity_prefixes[0].startswith("rust/")
        )
        aux_affinity_prefixes = tuple(
            p
            for p in affinity_prefixes
            if p.startswith(("examples/", "tests/", "scripts/"))
        )

        def _score(
            s: SymbolRecord,
        ) -> tuple[int, int, int, int, int, int, int, int]:
            in_explicit_aux = (preferred_path == s.path) or (
                bool(aux_affinity_prefixes) and s.path.startswith(aux_affinity_prefixes)
            )
            not_aux = 1 if (in_explicit_aux or not _is_aux_tree_path(s.path)) else 0
            real_def = (2 if not s.is_stub else 1) if s.is_definition else 0
            not_stub_file = 0 if _is_stub_path(s.path) else 1
            in_pref_file = 1 if (preferred_path and s.path == preferred_path) else 0
            in_affinity = (
                1 if (affinity_prefixes and s.path.startswith(affinity_prefixes)) else 0
            )
            not_ffi_sys = (
                0
                if s.path.startswith("rust/perfecthash-sys/native/")
                or (s.path.startswith("rust/perfecthash-sys/") and not rust_primary)
                else 1
            )
            # Prefer implementation files for functions, and headers for types/macros.
            impl_pref = (
                1
                if (
                    s.kind in {"function", "proc", "class"}
                    and not s.path.endswith((".h", ".hpp", ".cuh"))
                )
                or s.kind in {"struct", "union", "enum", "macro", "trait"}
                else 0
            )
            not_compat = 0 if _is_compat_path(s.path) else 1
            return (
                not_aux,
                real_def,
                not_stub_file,
                in_pref_file,
                in_affinity,
                not_ffi_sys,
                impl_pref,
                not_compat,
            )

        ranked = sorted(cands, key=_score, reverse=True)
        best = ranked[0]

        same_file_defs = [
            s
            for s in cands
            if s.path == best.path
            and s.is_definition
            and s.kind == best.kind
            and s.is_stub == best.is_stub
        ]
        if len(same_file_defs) > 1:
            lo = min(s.line for s in same_file_defs)
            hi = max(s.end_line for s in same_file_defs)
            if hi - lo <= 120:
                frec = self.get_file_record("HEAD", best.path)
                has_intervening_other = frec is not None and any(
                    lo < it["line"] < hi
                    and best.name not in {it["name"], *it.get("aliases", [])}
                    for it in frec.outline
                )
                if not has_intervening_other:
                    return SymbolRecord(
                        name=best.name,
                        kind=best.kind,
                        path=best.path,
                        line=lo,
                        end_line=hi,
                        signature=best.signature,
                        doc=best.doc,
                        is_definition=True,
                        is_stub=best.is_stub,
                        decl_path=best.decl_path,
                        decl_line=best.decl_line,
                        decl_end_line=best.decl_end_line,
                    )
        return best

    def lookup_symbol_at_rev(
        self, rec: FileRecord, name: str
    ) -> tuple[int, int, dict[str, Any] | None]:
        short = name.split("::")[-1].split(".")[-1]
        exact_matches = [
            it for it in rec.outline if name in {it["name"], *it.get("aliases", [])}
        ]
        matches = exact_matches or [
            it for it in rec.outline if short in {it["name"], *it.get("aliases", [])}
        ]
        if not matches:
            return 0, 0, None
        defs = [it for it in matches if it.get("is_definition", True)]
        non_stub_defs = [it for it in defs if not it.get("is_stub", False)]
        chosen = non_stub_defs or defs or matches
        primary = chosen[0]
        if len(chosen) > 1:
            lo = min(it["line"] for it in chosen)
            hi = max(it["end_line"] for it in chosen)
            if hi - lo <= 120:
                allowed = {name, short}
                has_intervening_other = any(
                    lo < it["line"] < hi
                    and not (allowed & {it["name"], *it.get("aliases", [])})
                    for it in rec.outline
                )
                if not has_intervening_other:
                    return lo, hi, primary
        return primary["line"], primary["end_line"], primary

    def write_bundles(self, site_out: Path) -> Path:
        out_dir = site_out / "assets" / "code-viewer"
        blobs_dir = out_dir / "blobs"
        blobs_dir.mkdir(parents=True, exist_ok=True)

        # Ensure intra-code symbol jumps never settle on a stub when a real
        # implementation exists in another unreferenced core module (matching
        # historical bundle revisions first, falling back to HEAD).
        for rec in list(self._used_blobs.values()):
            for item in rec.outline:
                if not item.get("is_stub", False) and not _is_stub_path(rec.path):
                    continue
                for cand in self.symbols_by_name.get(item["name"], ()):
                    if (
                        cand.is_definition
                        and not cand.is_stub
                        and not _is_stub_path(cand.path)
                        and not _is_aux_tree_path(cand.path)
                        and not cand.path.startswith("rust/perfecthash-sys/native/")
                    ):
                        loaded = None
                        if rec.rev_full != self.head_full:
                            hist_rec = self.get_file_record(
                                rec.rev_full, cand.path, mark_used=False
                            )
                            if hist_rec is not None:
                                l1, _, hit_it = self.lookup_symbol_at_rev(
                                    hist_rec, item["name"]
                                )
                                if (
                                    l1 > 0
                                    and hit_it is not None
                                    and hit_it.get("is_definition", True)
                                    and not hit_it.get("is_stub", False)
                                ):
                                    loaded = self.get_file_record(
                                        rec.rev_full, cand.path, mark_used=True
                                    )
                        if loaded is None:
                            self.get_file_record("HEAD", cand.path, mark_used=True)
                        break

        used_by_rev_path: dict[tuple[str, str], FileRecord] = {
            (rec.rev_full, rec.path): rec for rec in self._used_blobs.values()
        }
        used_by_path: dict[str, list[FileRecord]] = {}
        for rec in sorted(
            self._used_blobs.values(),
            key=lambda r: (0 if r.rev_full == self.head_full else 1, r.rev_full),
        ):
            used_by_path.setdefault(rec.path, []).append(rec)

        def _jump_rank(
            entry: dict[str, Any],
        ) -> tuple[int, int, int, int, int, int, int]:
            epath = entry["path"]
            ekind = entry["kind"]
            not_aux = 0 if _is_aux_tree_path(epath) else 1
            real_def = (
                (2 if not entry.get("is_stub", False) else 1) if entry["is_def"] else 0
            )
            not_stub_file = 0 if _is_stub_path(epath) else 1
            head_pref = 1 if entry.get("is_head", False) else 0
            not_ffi_sys = 0 if epath.startswith("rust/perfecthash-sys/") else 1
            impl_pref = (
                1
                if (
                    ekind in {"function", "proc", "class"}
                    and not epath.endswith((".h", ".hpp", ".cuh"))
                )
                or ekind in {"struct", "union", "enum", "macro", "trait"}
                else 0
            )
            not_compat = 0 if _is_compat_path(epath) else 1
            return (
                not_aux,
                real_def,
                not_stub_file,
                head_pref,
                not_ffi_sys,
                impl_pref,
                not_compat,
            )

        symbol_jump: dict[str, dict[str, Any]] = {}
        symbols_by_rev: dict[str, dict[str, dict[str, Any]]] = {}
        for rec in sorted(
            self._used_blobs.values(),
            key=lambda r: (0 if r.rev_full == self.head_full else 1, r.path),
        ):
            rev_bucket = symbols_by_rev.setdefault(rec.rev_short, {})
            for item in rec.outline:
                names = [item["name"], *item.get("aliases", [])]
                for nm in names:
                    if (
                        len(nm) < 4
                        or nm in NO_AUTOLINK_SYMBOLS
                        or _SAL_TOKEN_RE.match(nm) is not None
                    ):
                        continue
                    is_def = bool(item.get("is_definition", True))
                    is_stub = bool(item.get("is_stub", False))
                    is_head = rec.rev_full == self.head_full
                    entry_jump = {
                        "blob": rec.blob_id,
                        "path": rec.path,
                        "rev": rec.rev_short,
                        "line": item["line"],
                        "end": item["end_line"],
                        "kind": item["kind"],
                        "is_def": is_def,
                        "is_stub": is_stub,
                        "is_head": is_head,
                    }
                    prev_rev = rev_bucket.get(nm)
                    if prev_rev is None or _jump_rank(entry_jump) > _jump_rank(
                        prev_rev
                    ):
                        rev_bucket[nm] = entry_jump
                    prev = symbol_jump.get(nm)
                    if prev is None or _jump_rank(entry_jump) > _jump_rank(prev):
                        symbol_jump[nm] = entry_jump

        # If a historical revision bucket contains only a stub or prototype for
        # a symbol whose real definition exists only at HEAD, upgrade that jump
        # to the real global definition rather than settling on the stub.
        for rev_bucket in symbols_by_rev.values():
            for nm, rev_entry in list(rev_bucket.items()):
                if rev_entry.get("is_stub", False) or not rev_entry.get(
                    "is_def", False
                ):
                    glob = symbol_jump.get(nm)
                    if (
                        glob is not None
                        and glob.get("is_def", False)
                        and not glob.get("is_stub", False)
                    ):
                        rev_bucket[nm] = glob

        for blob_id, rec in sorted(self._used_blobs.items()):
            enriched_outline = []
            for item in rec.outline:
                entry = dict(item)
                peers = []
                peer_list = sorted(
                    self.symbols_by_name.get(item["name"], []),
                    key=lambda c: (
                        _is_aux_tree_path(c.path),
                        _is_stub_path(c.path),
                        c.is_stub and not c.path.endswith((".h", ".hpp", ".cuh")),
                        c.path.startswith("rust/perfecthash-sys/"),
                        c.path,
                    ),
                )
                seen_peer_paths: set[str] = set()
                for cand in peer_list:
                    if (
                        cand.path != rec.path
                        and cand.path in used_by_path
                        and cand.path not in seen_peer_paths
                        and (not _is_stub_path(cand.path) or _is_stub_path(rec.path))
                    ):
                        seen_peer_paths.add(cand.path)
                        peer_rec = (
                            used_by_rev_path.get((rec.rev_full, cand.path))
                            or used_by_path[cand.path][0]
                        )
                        p_l1, p_l2, p_item = self.lookup_symbol_at_rev(
                            peer_rec, item["name"]
                        )
                        if p_item is None:
                            continue
                        peers.append(
                            {
                                "blob": peer_rec.blob_id,
                                "path": peer_rec.path,
                                "line": p_l1,
                                "end_line": p_l2,
                                "label": (
                                    f"Header ({Path(peer_rec.path).name})"
                                    if peer_rec.path.endswith((".h", ".hpp", ".cuh"))
                                    else Path(peer_rec.path).name
                                ),
                            }
                        )
                if peers:
                    entry["peer"] = peers[0]
                    entry["peers"] = peers
                enriched_outline.append(entry)

            payload = {
                "blob_id": rec.blob_id,
                "path": rec.path,
                "rev": rec.rev_short,
                "rev_full": rec.rev_full,
                "github_url": f"{GITHUB_REPO_URL}/blob/{rec.rev_full}/{rec.path}",
                "language": rec.language,
                "lang_label": rec.lang_label,
                "line_count": rec.line_count,
                "byte_size": rec.byte_size,
                "module_abstract": rec.module_abstract,
                "outline": enriched_outline,
                "content": rec.content,
            }
            (blobs_dir / f"{blob_id}.json").write_text(
                json.dumps(payload, ensure_ascii=False),
                encoding="utf-8",
            )

        manifest = {
            "schema_version": 1,
            "repo_url": GITHUB_REPO_URL,
            "head_rev": self.head_short,
            "files": [
                {
                    "blob_id": rec.blob_id,
                    "path": rec.path,
                    "rev": rec.rev_short,
                    "language": rec.language,
                    "lang_label": rec.lang_label,
                    "line_count": rec.line_count,
                    "byte_size": rec.byte_size,
                    "symbol_count": len(rec.outline),
                }
                for rec in sorted(
                    self._used_blobs.values(), key=lambda r: (r.path, r.rev_short)
                )
            ],
            "symbols": symbol_jump,
            "symbols_by_rev": symbols_by_rev,
        }
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False),
            encoding="utf-8",
        )
        return manifest_path


_PROTECTED_MAIN_BLOCKS_RE = re.compile(
    r"<pre\b[^>]*>[\s\S]*?</pre>"
    r"|<script\b[^>]*>[\s\S]*?</script>"
    r"|<style\b[^>]*>[\s\S]*?</style>"
    r"|<svg\b[^>]*>[\s\S]*?</svg>"
    r"|<math\b[^>]*>[\s\S]*?</math>"
    r"|<h[1-6]\b[^>]*>[\s\S]*?</h[1-6]>"
    r"|<button\b[^>]*>[\s\S]*?</button>"
    r"|<summary\b[^>]*>[\s\S]*?</summary>"
    r'|<span\b[^>]*\bclass="[^"]*\bph-term-tip\b[^"]*"[^>]*>[\s\S]*?</span>'
    r'|<div\b[^>]*\bclass="[^"]*\b(?:ph-agent-source-callout|ph-blog-stat-value)\b[^"]*"[^>]*>[\s\S]*?</div>',
    re.IGNORECASE,
)

_ANCHOR_TAG_RE = re.compile(r"<a\b([^>]*)>([\s\S]*?)</a>", re.IGNORECASE)
_INLINE_CODE_RE = re.compile(r"<code\b([^>]*)>([^<>]+)</code>", re.IGNORECASE)
_HREF_ATTR_RE = re.compile(r'\bhref="([^"]+)"')
_CLASS_ATTR_RE = re.compile(r'\bclass="([^"]*)"')


def _infer_page_context(rel_posix: str, main_html: str) -> tuple[str, tuple[str, ...]]:
    """Determine dominant pinned commit SHA and directory affinity for a chapter."""
    revs: dict[str, int] = {}
    for m in re.finditer(
        r"https://github\.com/tpn/perfecthash/blob/([0-9a-fA-F]{7,40})/", main_html
    ):
        r = m.group(1)
        revs[r] = revs.get(r, 0) + 1
    default_rev = max(revs.items(), key=lambda kv: kv[1])[0] if revs else "HEAD"

    if (
        "falcon-bms" in rel_posix
        or "scope-and-bolt" in rel_posix
        or "c-telemetry" in rel_posix
    ):
        affinity: tuple[str, ...] = (
            "src/PhTelemetry/",
            "include/PerfectHash/PhTelemetry.h",
            "include/PerfectHash/FunctionHook.h",
            "src/FunctionHook/",
            "python/perfecthash/scope/",
            "python/perfecthash/ui/",
        )
    elif "csv-x-macro" in rel_posix:
        affinity = ("src/PerfectHash/", "include/PerfectHash/")
    elif "api/rust" in rel_posix:
        affinity = (
            "rust/perfecthash/src/",
            "rust/perfecthash/",
            "rust/perfecthash-sys/",
        )
    elif "api/wasm" in rel_posix:
        affinity = (
            "wasm/js/",
            "include/PerfectHash/PerfectHashWasm.h",
            "src/PerfectHashWasm/",
        )
    elif "api/python" in rel_posix or "python-guide" in rel_posix:
        affinity = ("python/perfecthash/",)
    elif "c-online-rawdog" in rel_posix:
        affinity = (
            "include/PerfectHash/PerfectHashOnlineRawdog.h",
            "src/PerfectHash/",
        )
    elif "c-online-jit" in rel_posix or "online-jit" in rel_posix:
        affinity = (
            "include/PerfectHash/PerfectHashOnlineJit.h",
            "src/PerfectHash/",
            "src/PerfectHashCuda/",
        )
    elif "c-dict-and-string" in rel_posix or "strings-and-prefixes" in rel_posix:
        affinity = (
            "include/PerfectHash/PhDict",
            "include/PerfectHash/PhString",
            "src/PhDict/",
            "src/PhString/",
            "src/PerfectHash/",
        )
    elif "cpp-and-cuda" in rel_posix:
        affinity = (
            "include/PerfectHash/PerfectHashCudaDeviceView.cuh",
            "include/PerfectHash/PhDict.hpp",
            "include/PerfectHash/PhString.hpp",
            "include/PerfectHash/PerfectHashGf2Retrieval.cuh",
        )
    elif "cuda" in rel_posix:
        affinity = (
            "include/PerfectHash/PerfectHashCuda",
            "src/PerfectHashCuda/",
            "src/PerfectHash/Chm02",
        )
    elif "api/errors" in rel_posix:
        affinity = ("include/PerfectHash/PerfectHashErrors.h", "src/PerfectHash/")
    elif rel_posix.startswith("examples/"):
        affinity = ("examples/", "include/PerfectHash/", "src/")
    else:
        affinity = ("include/PerfectHash/", "src/", "python/perfecthash/", "rust/")
    return default_rev, affinity


def _add_attrs_to_anchor(
    open_attrs: str, extra_class: str, data_attrs: dict[str, str]
) -> str:
    attrs = open_attrs
    cls_m = _CLASS_ATTR_RE.search(attrs)
    if cls_m:
        existing = cls_m.group(1)
        if extra_class not in existing.split():
            new_cls = f"{existing} {extra_class}".strip()
            attrs = attrs[: cls_m.start()] + f'class="{new_cls}"' + attrs[cls_m.end() :]
    else:
        attrs = f'{attrs} class="{extra_class}"'

    extra_parts = [
        f'{k}="{html.escape(v, quote=True)}"'
        for k, v in data_attrs.items()
        if v and f"{k}=" not in attrs
    ]
    if extra_parts:
        attrs = f"{attrs} {' '.join(extra_parts)}"
    return attrs


def annotate_page_html(
    page_html: str,
    rel_html: Path,
    index: RepoCodeIndex,
    *,
    asset_prefix: str,
) -> tuple[str, int]:
    """Annotate PerfectHash file and symbol references in `<main>`."""
    main_open = re.search(r"<main\b[^>]*>", page_html)
    if not main_open:
        return page_html, 0
    main_close_idx = page_html.rfind("</main>")
    if main_close_idx == -1 or main_close_idx <= main_open.end():
        return page_html, 0

    rel_posix = rel_html.as_posix()
    main_body = page_html[main_open.end() : main_close_idx]
    default_rev, affinity = _infer_page_context(rel_posix, main_body)

    # Mask `<pre>`, headings, buttons, and callouts inside main_body.
    masked: list[tuple[int, int]] = [
        (m.start(), m.end()) for m in _PROTECTED_MAIN_BLOCKS_RE.finditer(main_body)
    ]

    def _is_masked(start: int, end: int) -> bool:
        return any(start < me and end > ms for ms, me in masked)

    edits: list[tuple[int, int, str]] = []
    ref_count = 0
    seen_file_refs: list[tuple[int, str, str]] = []

    def _nearest_preceding_file(pos: int) -> tuple[str | None, str]:
        best_pos = -1
        best_path: str | None = None
        best_rev = default_rev
        for f_pos, f_path, f_rev in seen_file_refs:
            if best_pos < f_pos < pos:
                best_pos = f_pos
                best_path = f_path
                best_rev = f_rev
        return best_path, best_rev

    def _local_preceding_file(pos: int) -> str | None:
        best_pos = -1
        best_path: str | None = None
        for f_pos, f_path, _ in seen_file_refs:
            if best_pos < f_pos < pos:
                best_pos = f_pos
                best_path = f_path
        if best_path is None:
            return None
        if re.search(r"</h[1-6]\s*>", main_body[best_pos:pos], re.IGNORECASE):
            return None
        return best_path

    # Pass 1: Upgrade existing GitHub blob/tree links to `tpn/perfecthash`
    for m in _ANCHOR_TAG_RE.finditer(main_body):
        a_start, a_end = m.start(), m.end()
        already_masked = _is_masked(a_start, a_end)
        masked.append((a_start, a_end))
        if already_masked:
            continue

        open_attrs, inner_html = m.group(1), m.group(2)
        href_m = _HREF_ATTR_RE.search(open_attrs)
        if not href_m:
            continue
        raw_href = html.unescape(href_m.group(1))
        gh_m = _GITHUB_BLOB_OR_TREE_RE.match(raw_href)
        if not gh_m:
            continue

        kind_mode, rev_str, repo_path, l1_str, l2_str = gh_m.groups()
        resolved_repo_path = (
            index.example_primary.get(repo_path)
            if kind_mode == "tree"
            else (
                repo_path
                if not repo_path.startswith("examples/")
                or repo_path in index.tracked_paths
                else index.example_primary.get(repo_path, repo_path)
            )
        )
        if not resolved_repo_path or not index._is_viewable_github_path(
            resolved_repo_path
        ):
            continue
        rec = index.get_file_record(rev_str, resolved_repo_path, mark_used=True)
        if rec is None:
            continue

        seen_file_refs.append((a_start, rec.path, rec.rev_full))

        l1 = int(l1_str) if l1_str else 0
        l2 = int(l2_str) if l2_str else l1
        inner_text = re.sub(r"<[^>]+>", "", inner_html).strip()
        clean_sym = inner_text[:-2] if inner_text.endswith("()") else inner_text
        sym_name = ""
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_:]*", clean_sym):
            s_lo, s_hi, s_item = index.lookup_symbol_at_rev(rec, clean_sym)
            if s_item is not None:
                sym_name = clean_sym
                if l1 == 0:
                    l1, l2 = s_lo, s_hi
                for peer in index.symbols_by_name.get(clean_sym, []):
                    if (
                        peer.path != rec.path
                        and not _is_aux_tree_path(peer.path)
                        and not _is_stub_path(peer.path)
                        and not peer.path.startswith("rust/perfecthash-sys/native/")
                    ):
                        index.get_file_record(default_rev, peer.path, mark_used=True)

        lines_attr = f"{l1}-{l2}" if l1 > 0 else ""
        loc_desc = (
            f"{rec.path}:L{l1}-L{l2}"
            if l1 > 0 and l2 > l1
            else (f"{rec.path}:L{l1}" if l1 > 0 else rec.path)
        )
        data_attrs = {
            "data-ph-code-blob": rec.blob_id,
            "data-ph-code-path": rec.path,
            "data-ph-code-rev": rec.rev_short,
            "data-ph-code-lines": lines_attr,
            "data-ph-code-symbol": sym_name,
            "title": f"{loc_desc} (@{rec.rev_short}) · Click to inspect in Code Viewer",
        }
        new_attrs = _add_attrs_to_anchor(open_attrs, "ph-code-link", data_attrs)
        edits.append((a_start, a_end, f"<a{new_attrs}>{inner_html}</a>"))
        ref_count += 1

    # Pass 2: Upgrade unlinked inline `<code>...</code>` mentions of files & symbols
    for m in _INLINE_CODE_RE.finditer(main_body):
        c_start, c_end = m.start(), m.end()
        if _is_masked(c_start, c_end):
            continue
        code_attrs, code_inner = m.group(1), m.group(2)
        if "sourceCode" in code_attrs or "ph-hresult-code" in code_attrs:
            continue
        raw_token = html.unescape(code_inner).strip()
        if not raw_token or len(raw_token) > 120:
            continue

        target_rec: FileRecord | None = None
        l1 = 0
        l2 = 0
        sym_name = ""
        sym_kind = ""

        # Case A: `[rev:]path/or/File.ext[#L123[-L456]]` or `examples/<slug>`
        prev_path, prev_rev = _nearest_preceding_file(c_start)
        path_m = _REV_PATH_LINE_RE.match(raw_token)
        if path_m:
            explicit_rev, raw_p, s_l1, s_l2 = path_m.groups()
            resolved_path = index.resolve_path(raw_p, affinity, has_line_ref=bool(s_l1))
            if resolved_path:
                use_rev = explicit_rev or default_rev
                target_rec = index.get_file_record(
                    use_rev, resolved_path, mark_used=True
                )
                if target_rec is None and not explicit_rev and default_rev != "HEAD":
                    target_rec = index.get_file_record(
                        "HEAD", resolved_path, mark_used=True
                    )
                if target_rec is not None:
                    l1 = int(s_l1) if s_l1 else 0
                    l2 = int(s_l2) if s_l2 else l1
                    sym_kind = "file"
                    seen_file_refs.append(
                        (c_start, target_rec.path, target_rec.rev_full)
                    )

        # Case B: Bare `#L123-L456` immediately following a file reference
        if target_rec is None and prev_path:
            lo_m = _LINE_ONLY_REF_RE.match(raw_token)
            if lo_m:
                target_rec = index.get_file_record(prev_rev, prev_path, mark_used=True)
                if target_rec is not None:
                    l1 = int(lo_m.group(1))
                    l2 = int(lo_m.group(2)) if lo_m.group(2) else l1
                    sym_kind = "lines"

        # Case C: PerfectHash function, struct, union, enum, class, trait, or macro
        if target_rec is None and _IDENT_OR_QUAL_RE.match(raw_token):
            local_pref = _local_preceding_file(c_start)
            sym = index.resolve_symbol(raw_token, affinity, preferred_path=local_pref)
            if sym is not None:
                target_rec = index.get_file_record(
                    default_rev, sym.path, mark_used=True
                )
                if target_rec is None and default_rev != "HEAD":
                    target_rec = index.get_file_record("HEAD", sym.path, mark_used=True)
                if target_rec is not None:
                    rev_l1, rev_l2, rev_item = index.lookup_symbol_at_rev(
                        target_rec, sym.name
                    )
                    if rev_item is not None:
                        l1, l2 = rev_l1, rev_l2
                    else:
                        target_rec = index.get_file_record(
                            "HEAD", sym.path, mark_used=True
                        )
                        l1, l2 = sym.line, sym.end_line
                    sym_name = sym.name
                    sym_kind = sym.kind
                    for sib in index.symbols_by_name.get(sym.name, []):
                        if (
                            sib.path != sym.path
                            and not _is_aux_tree_path(sib.path)
                            and not _is_stub_path(sib.path)
                            and not sib.path.startswith("rust/perfecthash-sys/native/")
                        ):
                            index.get_file_record(default_rev, sib.path, mark_used=True)

        if target_rec is None:
            continue

        lines_attr = f"{l1}-{l2}" if l1 > 0 else ""
        gh_frag = (
            f"#L{l1}-L{l2}" if (l1 > 0 and l2 > l1) else (f"#L{l1}" if l1 > 0 else "")
        )
        gh_href = (
            f"{GITHUB_REPO_URL}/blob/{target_rec.rev_full}/{target_rec.path}{gh_frag}"
        )
        loc_desc = (
            f"{target_rec.path}:L{l1}-L{l2}"
            if (l1 > 0 and l2 > l1)
            else (f"{target_rec.path}:L{l1}" if l1 > 0 else target_rec.path)
        )
        title_txt = (
            f"{sym_name} · {loc_desc} (@{target_rec.rev_short})"
            if sym_name
            else f"{loc_desc} (@{target_rec.rev_short})"
        )
        safe_title = html.escape(
            f"{title_txt} · Click to inspect in Code Viewer", quote=True
        )
        replacement = (
            f'<a class="ph-code-ref" href="{html.escape(gh_href, quote=True)}" '
            f'data-ph-code-blob="{target_rec.blob_id}" '
            f'data-ph-code-path="{html.escape(target_rec.path, quote=True)}" '
            f'data-ph-code-rev="{target_rec.rev_short}"'
            + (f' data-ph-code-lines="{lines_attr}"' if lines_attr else "")
            + (
                f' data-ph-code-symbol="{html.escape(sym_name, quote=True)}"'
                if sym_name
                else ""
            )
            + (f' data-ph-code-kind="{sym_kind}"' if sym_kind else "")
            + f' title="{safe_title}">'
            f"<code{code_attrs}>{code_inner}</code></a>"
        )
        edits.append((c_start, c_end, replacement))
        ref_count += 1

    css_tag = (
        f'<link rel="stylesheet" href="{asset_prefix}assets/ph-code-viewer.css" />'
    )
    js_tag = (
        f'<script src="{asset_prefix}assets/ph-code-viewer.js" '
        f'data-ph-code-root="{asset_prefix}assets/code-viewer" defer></script>'
    )
    if not edits:
        if "ph-code-viewer.css" not in page_html:
            head_pre, sep, tail = page_html.partition("</head>")
            if sep:
                return f"{head_pre}{css_tag}\n{sep}{tail}", 0
        return page_html, 0

    edits.sort(key=lambda e: e[0], reverse=True)
    patched_main = main_body
    for s, e, rep in edits:
        patched_main = patched_main[:s] + rep + patched_main[e:]

    assembled = page_html[: main_open.end()] + patched_main + page_html[main_close_idx:]

    if "ph-code-viewer.js" not in assembled:
        head_pre, sep, tail = assembled.partition("</head>")
        if sep:
            assembled = f"{head_pre}{css_tag}\n{js_tag}\n{sep}{tail}"

    return assembled, ref_count
