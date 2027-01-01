# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Mechanical Cutler Normal Form checks for C sources and headers."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

from . import tsa


class Violation(NamedTuple):
    line: int
    rule: str
    message: str


# Consume literals and comments in one pass so neither can start inside the
# other. Escaped quotes and backslash-newline continuations stay in the token.
_COMMENT = r"//(?:[^\n]*\\\n)*[^\n]*"
_LITERAL_OR_BLOCK = (
    r'"(?:[^"\\\n]++|\\[\s\S])*+"' r"|'(?:[^'\\\n]++|\\[\s\S])*+'" r"|/\*.*?(?:\*/|\Z)"
)
_SPLICED_NONCODE = re.compile(rf"{_LITERAL_OR_BLOCK}|//[^\n]*", re.S)
_TOKEN = re.compile(
    rf"{_LITERAL_OR_BLOCK}|{_COMMENT}(?:\n[ \t]*{_COMMENT})*"
    r"|#[ \t]*(?:(define[ \t]+\w+(?:\([\w \t,.]*\))?)"
    r"|(if|ifdef|ifndef|elif|else|endif)\b)"
    r"|\{|\}|if\s*\(|for\s*\(|while\s*\(|switch\s*\(|else\b|do\b",
    re.S,
)
_POINTER = re.compile(r"const\s+([A-Z][A-Z0-9_]*)\s*\*")
_ALIAS = re.compile(r"\s*(PC\w+)\s*[,;]")
_DIRECTIVE = re.compile(
    r"#[ \t]*(?:if(?:n?def)?|elif|else|endif|error|warning|include|pragma|line|undef)"
    r"\b(?:[^\n]*\\\n)*[^\n]*"
)
_PAREN = re.compile(r"[()]")
_BODY = re.compile(r"\S")
_DEFINE = re.compile(r"^[ \t]*#[ \t]*define\b")
_FLAG_DEFINE = re.compile(
    r"^[^\S\n]*(#)[^\S\n]*define[^\S\n]+[A-Z][A-Z0-9_]*_FLAG_[A-Z0-9_]+(?![\w(])",
    re.M,
)
_LINKAGE = re.compile(r"\bextern\s+0$")
_INITIALIZER = re.compile(r"(?:^|=)\s*\([^()]*\)$")
_ELSE_IF = re.compile(r"if\b")
_ROUTINE = re.compile(
    r"/\*\+\+\s*Routine Description:.*?\nArguments:.*?\nReturn Value:.*?--\*/", re.S
)


def _line_starts(lines: list[str], issues: list[Violation]) -> list[int]:
    # Only the continuation padding produced by tight TSA alignment may
    # overflow, and only if the macro's content still fits in 80 columns.
    starts = [0]
    offset = 0
    macro_end = 0
    aligned = False
    for line in lines:
        width = len(line)
        offset += width + 1
        starts.append(offset)
        if width <= 80:
            continue
        number = len(starts) - 1
        if number > macro_end and line.endswith("\\") and width <= 82:
            start = number - 1
            while start and lines[start - 1].endswith("\\"):
                start -= 1
            end = number
            while end < len(lines) and lines[end].endswith("\\"):
                end += 1
            macro_end = end
            aligned = False
            if end < len(lines) and _DEFINE.match(lines[start]):
                macro = "\n".join(lines[start : end + 1])
                aligned = tsa.align_trailing_slashes(macro) == macro
        if number <= macro_end and aligned:
            continue
        issues.append(Violation(number, "line-length", f"{width} columns (limit 80)"))
    return starts


def _macro_end(text: str, pos: int) -> int:
    """A caller may supply the body of a loop defined by a macro."""
    end = text.find("\n", pos)
    while end != -1 and text[end - 1] == "\\":
        end = text.find("\n", end + 1)
    return end if end != -1 else len(text)


def _body_start(code: str, keyword: re.Match[str], limit: int) -> int | None:
    """Find the statement after a control keyword and its balanced condition."""
    end = keyword.end()
    if keyword[0].endswith("("):
        depth = 1
        for paren in _PAREN.finditer(code, end, limit):
            depth += 1 if paren[0] == "(" else -1
            if not depth:
                end = paren.end()
                break
        else:
            return None
    body = _BODY.search(code, end, limit)
    return body.start() if body else None


def _check_layout(
    code: str, starts: list[int], tokens: list[re.Match[str]], issues: list[Violation]
) -> None:
    blocks: list[str] = []
    branches: list[tuple[list[str], bool]] = []
    control = ""
    top = 0
    do_close = -1
    macro_end = 0
    outer: list[str] = []
    for match in tokens:
        pos = match.start()
        token = match[0]
        if macro_end and pos >= macro_end:
            # A replacement list can intentionally supply only one brace.
            blocks = outer
            top = macro_end
            macro_end = 0
            do_close = -1
            control = ""
        if token[0] == "#":
            # Each alternative can close the same block opened before #if.
            if match[1]:
                macro_end = _macro_end(match.string, pos)
                outer, blocks = blocks, []
                do_close = -1
                continue
            # A shared closing brace can also precede alternative tails.
            tail = do_close >= 0 and not code[do_close:pos].strip()
            if match[2].startswith("if"):
                branches.append((blocks.copy(), tail))
            elif branches and match[2] == "endif":
                branches.pop()
            elif branches:
                previous, tail = branches[-1]
                blocks = previous.copy()
            do_close = _macro_end(match.string, pos) if tail else -1
            continue
        if code[pos] == " ":
            continue
        if token == "}":
            do_close = match.end() if blocks and blocks.pop() == "do" else -1
            if not blocks:
                top = match.end()
            continue
        if token == "{":
            if not blocks and not control:
                prefix = code[top:pos].rpartition(";")[2].rstrip()
                # The string in extern "C" was replaced by a single zero.
                if prefix.endswith("0") and _LINKAGE.search(prefix):
                    top = match.end()
                    continue
                # A compound literal can be an initializer or a whole macro.
                if (
                    code[pos - 1] != "\n"
                    and prefix.endswith(")")
                    and not _INITIALIZER.search(prefix)
                ):
                    issues.append(
                        Violation(
                            bisect_right(starts, pos),
                            "function-layout",
                            "Start the function body at column 0",
                        )
                    )
            blocks.append(control)
            control = ""
            continue
        if pos and (code[pos - 1].isalnum() or code[pos - 1] == "_"):
            continue
        kind = token.removesuffix("(").rstrip()
        body = _body_start(code, match, macro_end if pos < macro_end else len(code))
        if body is None:
            continue
        if code[body] == "{":
            control = kind
            continue
        if kind == "else" and _ELSE_IF.match(code, body):
            continue
        if (
            kind == "while"
            and code[body] == ";"
            and do_close >= 0
            and not code[do_close:pos].strip()
        ):
            continue
        issues.append(
            Violation(
                bisect_right(starts, pos),
                "braced-control-flow",
                f"Enclose the {kind} body in braces",
            )
        )


def _check_flag_macros(text: str) -> list[Violation]:
    # Splice before tokenizing. Only an immediately adjacent '(' makes a
    # macro function-like, regardless of the contents of the replacement.
    spliced = text.replace("\\\n", "")
    if "_FLAG_" not in spliced:
        return []
    code = _SPLICED_NONCODE.sub(
        lambda m: (" " if m[0].startswith("/") else '"') * len(m[0]), spliced
    )
    # Keep the physical line of each '#' even after a continued directive
    # or a multiline block comment.
    starts = [0]
    for line in text.split("\n"):
        width = len(line) + 1
        if line.endswith("\\"):
            width -= 2
        starts.append(starts[-1] + width)
    return [
        Violation(
            bisect_right(starts, match.start(1)),
            "flag-bitfield-union",
            "Define flags with a typedef union bitfield instead of #define",
        )
        for match in _FLAG_DEFINE.finditer(code)
    ]


def check_source(
    text: str, *, strict: bool = True, check_flags: bool = True
) -> list[Violation]:
    """Return diagnostics in source order, using one-based physical lines."""
    text = text.removeprefix("\ufeff")
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    issues = _check_flag_macros(text) if check_flags else []
    if not strict:
        return issues
    if "\t" in text:
        text = text.expandtabs()
    lines = text.split("\n")
    end = text.find("*/")
    banner = text[:end]
    if not (
        text.startswith("/*++")
        and banner.endswith("--")
        and end >= 0
        and "Module Name:" in banner
        and "Abstract:" in banner
    ):
        issues.append(
            Violation(
                1,
                "file-banner",
                "Use a /*++ ... --*/ banner with Module Name: and Abstract:",
            )
        )
    starts = _line_starts(lines, issues)

    layout: list[re.Match[str]] = []

    def mask(match: re.Match[str]) -> str:
        token = match[0]
        pos = match.start()
        if token[0] not in ("/", "#", "'", '"'):
            layout.append(match)
            return token
        if token[0] == "#":
            layout.append(match)
            # Keep macro bodies but separate them from their parameter lists.
            return ";" + " " * (len(token) - 1) if match[1] else token
        if token.startswith("//"):
            line = bisect_right(starts, pos)
            if text[starts[line - 1] : pos].strip():
                issues.append(
                    Violation(
                        line, "bordered-comments", "Move trailing // above the code"
                    )
                )
            elif (
                token.partition("\n")[0].rstrip() != "//"
                or token.rpartition("\n")[2].strip() != "//"
            ):
                issues.append(
                    Violation(
                        line,
                        "bordered-comments",
                        "Surround comments with bare // lines",
                    )
                )
        elif token.startswith("/*"):
            # Structured routine banners also feed the API documentation.
            if pos == 0 and token.startswith("/*++") and token.endswith("--*/"):
                return " " * len(token)
            if not (
                pos
                and text[pos - 1] == "\n"
                and _ROUTINE.fullmatch(token)
                and text[:pos].rstrip().removesuffix(";").rstrip().endswith(")")
            ):
                issues.append(
                    Violation(
                        bisect_right(starts, pos),
                        "no-c-block-comments",
                        "Use bordered // comments outside CNF banners",
                    )
                )
        else:
            # Preserve a code token even when the literal is a whole statement.
            return "0" + " " * (len(token) - 1)
        return " " * len(token)

    code = _TOKEN.sub(mask, text)
    # Strip directive text after recognizing literals and checking comments.
    # Preserve offsets so diagnostics still point to physical source lines.
    if "#" in code:
        code = _DIRECTIVE.sub(lambda m: " " * len(m[0]), code)
    if "\\" in code:
        code = code.replace("\\\n", " \n")
    for pointer in _POINTER.finditer(code):
        pos = pointer.start()
        if pos and (code[pos - 1].isalnum() or code[pos - 1] == "_"):
            continue
        alias = f"PC{pointer[1]}"
        declaration = _ALIAS.match(code, pointer.end())
        if (
            declaration
            and declaration[1] == alias
            and code[:pos].rstrip().endswith("typedef")
        ):
            continue
        issues.append(
            Violation(
                bisect_right(starts, pointer.start()),
                "pc-pointer-typedef",
                f"Use {alias} instead of const {pointer[1]} *",
            )
        )
    _check_layout(code, starts, layout, issues)
    issues.sort()
    return issues


# OS compatibility constants and error codes use external naming conventions.
FLAG_EXEMPT = frozenset(
    {
        "include/PerfectHash/PerfectHashCompat.h",
        "src/PerfectHash/PerfectHashCompatPrivate.h",
        "include/PerfectHash/PerfectHashErrors.h",
    }
)

# The preflight workflow uses a shallow checkout. Freeze *only* the files
# with existing violations so additions and clean files are strict without
# needing a base ref or network access. This never exempts flag macros.
# Remove names as files are converted.
_LEGACY = frozenset(
    f"{directory}/{name}"
    for directory, names in {
        "include/PerfectHash": """
            CompiledPerfectHash.h CompiledPerfectHashMacroGlue.h FunctionHook.h
            PerfectHash.h PerfectHashAlgebraicCuda.h
            PerfectHashCompat.h PerfectHashCuda.h PerfectHashCudaDecompression.h
            PerfectHashErrors.h
            PerfectHashOnlineJit.h no_sal2.h
        """,
        "src/CompiledPerfectHashTable": """
            CompiledPerfectHashTableBenchmarkFull.c
            CompiledPerfectHashTableBenchmarkFullExe.c
            CompiledPerfectHashTableBenchmarkIndex.c
            CompiledPerfectHashTableBenchmarkIndexExe.c
            CompiledPerfectHashTableBenchmarkIndexInline.c
            CompiledPerfectHashTableChm01IndexMulshrolate2RXAnd.c
            CompiledPerfectHashTableChm01IndexMulshrolate4RXAnd.c
            CompiledPerfectHashTableChm01IndexMultiplyShiftRAnd.c
            CompiledPerfectHashTableChm01IndexMultiplyShiftRXAnd.c
            CompiledPerfectHashTableChm01IndexMultiplyXorShiftMultiplyRXAnd.c
            CompiledPerfectHashTableChm01IndexXorShiftMultiplyRXAnd.c
            CompiledPerfectHashTableRoutines.c CompiledPerfectHashTableRoutinesPost.c
            CompiledPerfectHashTableRoutinesPre.c CompiledPerfectHashTableSupport.c
            CompiledPerfectHashTableSupport.h CompiledPerfectHashTableTest.c
            CompiledPerfectHashTableTestExe.c CompiledPerfectHashTableTypesPost.h
            CompiledPerfectHashTableTypesPre.h
        """,
        "src/FunctionHook": """
            dllmain.c stdafx.c stdafx.h targetver.h
        """,
        "src/PerfectHash": """
            BitManipulation.c BitManipulation.h BulkCreateBestCsv.h BulkCreateCsv.h
            Chm01.c Chm01.h Chm01Compat.c Chm01FileWork.c Chm01FileWork.h
            Chm01FileWorkBatchBuildSolutionFile.c
            Chm01FileWorkCHeaderCompiledPerfectHashFile.c
            Chm01FileWorkCHeaderCompiledPerfectHashMacroGlueFile.c
            Chm01FileWorkCHeaderFile.c Chm01FileWorkCHeaderNoSal2File.c
            Chm01FileWorkCHeaderStdAfxFile.c Chm01FileWorkCHeaderSupportFile.c
            Chm01FileWorkCHeaderTypesFile.c Chm01FileWorkCMakeListsTextFile.c
            Chm01FileWorkCSourceBenchmarkFullExeFile.c
            Chm01FileWorkCSourceBenchmarkFullFile.c
            Chm01FileWorkCSourceBenchmarkIndexExeFile.c
            Chm01FileWorkCSourceBenchmarkIndexFile.c
            Chm01FileWorkCSourceDownsizedKeysFile.c Chm01FileWorkCSourceFile.c
            Chm01FileWorkCSourceKeysFile.c Chm01FileWorkCSourceStdAfxFile.c
            Chm01FileWorkCSourceSupportFile.c Chm01FileWorkCSourceTableDataFile.c
            Chm01FileWorkCSourceTableValuesFile.c Chm01FileWorkCSourceTestExeFile.c
            Chm01FileWorkCSourceTestFile.c Chm01FileWorkCSourceUnityFile.c
            Chm01FileWorkCppHeaderOnlyFile.c Chm01FileWorkCppHeaderOnlyTestFile.c
            Chm01FileWorkCppSourceUnityFile.c Chm01FileWorkCudaSourceFile.c
            Chm01FileWorkMakefileBenchmarkFullMkFile.c
            Chm01FileWorkMakefileBenchmarkIndexMkFile.c Chm01FileWorkMakefileFile.c
            Chm01FileWorkMakefileLibMkFile.c Chm01FileWorkMakefileMainMkFile.c
            Chm01FileWorkMakefileSoMkFile.c Chm01FileWorkMakefileTestMkFile.c
            Chm01FileWorkModuleDefFile.c Chm01FileWorkPythonFile.c
            Chm01FileWorkPythonTestFile.c Chm01FileWorkRustBenchFile.c
            Chm01FileWorkRustCargoTomlFile.c Chm01FileWorkRustLibFile.c
            Chm01FileWorkRustTestFile.c Chm01FileWorkStub.c
            Chm01FileWorkSystemVerilogTestFile.c Chm01FileWorkTableFile.c
            Chm01FileWorkTableInfoStream.c
            Chm01FileWorkVCProjectBenchmarkFullExeFile.c
            Chm01FileWorkVCProjectBenchmarkIndexExeFile.c
            Chm01FileWorkVCProjectDllFile.c Chm01FileWorkVCProjectTestExeFile.c
            Chm01FileWorkVCPropsCompiledPerfectHashFile.c
            Chm01FileWorkVSSolutionFile.c Chm01Index.c Chm01Private.h Chm01Shared.c
            Chm02.c Chm02Compat.c Chm02Private.h Chm02Shared.c ChmOnline01.c
            ChmOnline01.h ChmOnline01HashJit.c ChmOnline01RawDog.c
            ChmOnline01RawDogEmit.c ChmOnline01RawDogEmit.h ChmOnline01Stub.c Chunk.c
            Chunk.h CompiledPerfectHashTableIndexRoutines.h Component.c Component.h
            Cu.c Cu.h CuDeviceAttributes.h CuLocality.h Debugger.c Debugger.h
            Downsize128.c Downsize64.c Downsize64.h Downsize64Sve2.c ExtractArg.c
            ExtractArg.h Graph.c Graph.h GraphCounters.h GraphCu.c GraphCu.h
            GraphImpl.h GraphImpl1.c GraphImpl1.h GraphImpl2.c GraphImpl2.h
            GraphImpl3.h GraphTune.h GuardedList.c GuardedList.h Math.c Math.h
            PerfectHashAllocator.c PerfectHashAllocator.h PerfectHashCliQos.h
            PerfectHashCompat.c PerfectHashCompatPrivate.h PerfectHashConstants.c
            PerfectHashConstants.h PerfectHashContext.c PerfectHashContext.h
            PerfectHashContextBulkCreate.c PerfectHashContextCreateStub.c
            PerfectHashContextTableCreate.c PerfectHashCu.c PerfectHashCu.h
            PerfectHashCudaPtxEmit.c PerfectHashCudaPtxEmit.h
            PerfectHashCudaSourceEmit.h PerfectHashDirectory.c PerfectHashDirectory.h
            PerfectHashErrorHandling.c PerfectHashErrorHandling.h
            PerfectHashEventsPrivate.h PerfectHashFile.c PerfectHashFile.h
            PerfectHashFileWork.h PerfectHashKeys.c PerfectHashKeys.h
            PerfectHashKeysLoad.c PerfectHashLLVMLoader.c PerfectHashNames.c
            PerfectHashNames.h PerfectHashOnline.c PerfectHashOnline.h
            PerfectHashOnlineCompile.c PerfectHashOnlineCreate.c
            PerfectHashOnlineJit.c PerfectHashOnlineJitPrivate.h
            PerfectHashOnlineRawdog.c PerfectHashPath.c PerfectHashPath.h
            PerfectHashPcoreSelect.h PerfectHashPrivate.h PerfectHashTable.c
            PerfectHashTable.h PerfectHashTableCompile.c
            PerfectHashTableCompileCompat.c PerfectHashTableCreate.c
            PerfectHashTableDelete.c PerfectHashTableHash.c PerfectHashTableHash16Ex.c
            PerfectHashTableHashEx.c PerfectHashTableInsert.c
            PerfectHashTableJitInterface.c PerfectHashTableLoad.c
            PerfectHashTableLookup.c PerfectHashTableMask.c PerfectHashTableNames.c
            PerfectHashTableTest.c PerfectHashTimestamp.h PerfectHashTls.c
            PerfectHashTls.h PhAes.h PilotMphf.h PilotMphfHash.h Rng.c Rng.h Rtl.c
            Rtl.h RtlBuffers.c RtlErrorHandling.c RtlLargePages.c RtlMemory.c
            RtlOutput.c RtlOutput.h RtlPrivilege.c RtlRandom.c RtlUuid.c Security.c
            Security.h SymbolLoader.c TableCreateBestCsv.h TableCreateCsv.h
            VCProjectFileChunks.c VCProjectFileChunks.h _dtoa.c _pow.c _strtod.c
            bitmap.c bsthreadpool.h dllmain.c mem.c stdafx.c stdafx.h targetver.h
        """,
        "src/PerfectHashAlgebraic": """
            AlgebraicRot31.h AlgebraicTwoEq64.h
        """,
        "src/PerfectHashBulkCreateExe": """
            PerfectHashBulkCreateExe.c stdafx.c stdafx.h targetver.h
        """,
        "src/PerfectHashCreateExe": """
            PerfectHashCreateExe.c stdafx.c stdafx.h targetver.h
        """,
        "src/PerfectHashCuda": """
            CuLocality.c
        """,
        "src/PerfectHashLut6": """
            Index.h
        """,
        "src/PerfectHashWasm": """
            PerfectHashWasmCore.c
        """,
        "src/PhDict": """
            File.c Lookup.c PhDict.c
        """,
    }.items()
    for name in names.split()
)

# CMake FetchContent dependencies are visible in archives without Git ignores.
_VENDOR_DIRS = frozenset(
    {"_deps", "vendor", "vendored", "third_party", "thirdparty", "third-party"}
)
_INSTALL_ROOTS = (
    "build/",
    "build-",
    "install/",
    ".perfecthash-prefix/",
    "out/",
    "sdk/",
)


def is_source(path: str) -> bool:
    """Accept C files and headers except generated or third-party sources."""
    # Source archives can contain local SDK installs. Skip the copied
    # header tree under the documented prefixes, keeping client code in scope.
    if path.startswith(_INSTALL_ROOTS) and "/include/PerfectHash/" in path:
        return False
    return (
        path.endswith((".c", ".h"))
        and not path.startswith("examples/")
        and not path.endswith("RawCString.h")
        and path
        not in {
            "include/PerfectHash/PerfectHashEvents.h",
            "include/PerfectHash/debugbreak.h",
        }
        and not _VENDOR_DIRS.intersection(path.lower().split("/")[:-1])
        and not tsa.is_vendored_source(path)
    )


def is_strict(rel: str, *, added: bool = False) -> bool:
    """Apply the repository policy to a source path relative to its root."""
    if rel.startswith(("include/", "src/")):
        return added or rel not in _LEGACY
    return rel.startswith("tests/PhTelemetry/") and rel.endswith(".c")


def pruned(rel: str) -> bool:
    """Keep source paths named target, while skipping Rust output and caches."""
    source = rel.startswith(("include/", "src/", "tests/PhTelemetry/"))
    return any(
        name in tsa.PRUNED_DIR_NAMES and not (source and name == "target")
        for name in rel.split("/")
    )


def sources(path: Path, repo: Path) -> Iterator[Path]:
    """Walk an explicit directory without descending into build or vendor trees."""
    if not path.is_dir():
        if path.suffix not in {".c", ".h"}:
            raise ValueError(f"Expected a C file or header: {path}")
        yield path
        return
    roots = (repo / "include", repo / "src", repo / "tests/PhTelemetry")
    for parent, directories, names in path.walk():
        # A source directory such as src/target is not a Rust build tree.
        directories[:] = [
            name
            for name in directories
            if name.lower() not in _VENDOR_DIRS
            and (
                not tsa._should_prune_dir(parent / name, path)
                or (name == "target" and any(parent.is_relative_to(r) for r in roots))
            )
        ]
        for name in names:
            if name.endswith((".c", ".h")):
                yield parent / name
