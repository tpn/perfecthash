# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Public declarations in the Python, JavaScript and Rust bindings."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .c_headers import c_header

type Record = dict[str, Any]


def _module(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=path.name)


def python_exports(root: Path) -> list[str]:
    for node in _module(root / "python/perfecthash/__init__.py").body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__":
            return list(ast.literal_eval(node.value))
    raise ValueError("Missing perfecthash.__all__")


def _members(body: list[ast.stmt]) -> Iterator[Record]:
    classes = {n.name: n for n in body if isinstance(n, ast.ClassDef)}
    for node in body:
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            if node.name.startswith("_"):
                continue
            item: Record = {
                "name": node.name,
                "line": node.lineno,
                "doc": ast.get_docstring(node),
            }
            if isinstance(node, ast.ClassDef):
                bases = [ast.unparse(base) for base in node.bases]
                members = [
                    member
                    for base in bases
                    if base in classes
                    for member in _members(classes[base].body)
                ]
                item.update(
                    kind="class",
                    bases=bases,
                    members=members + list(_members(node.body)),
                )
            else:
                item.update(
                    kind="function",
                    parameters=ast.unparse(node.args),
                    returns=ast.unparse(node.returns) if node.returns else None,
                    decorators=[ast.unparse(d) for d in node.decorator_list],
                )
            yield item
        elif isinstance(node, ast.AnnAssign | ast.Assign):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            if isinstance(target, ast.Name) and not target.id.startswith("_"):
                yield {
                    "name": target.id,
                    "kind": "attribute",
                    "line": node.lineno,
                    "declaration": ast.unparse(node),
                }


def _commands(command: Any, name: str) -> Iterator[Record]:
    # Inspect the assembled CLI so Annotated aliases, boolean pairs and
    # optional subcommands use the same spellings that Typer presents.
    yield {
        "name": name,
        "help": command.help,
        "options": [
            {
                "name": p.name,
                "flags": p.opts + p.secondary_opts,
                "help": p.help,
                "required": p.required,
            }
            for p in command.params
            if p.param_type_name == "option"
        ],
        "arguments": [
            {"name": p.name, "help": p.help, "required": p.required}
            for p in command.params
            if p.param_type_name == "argument"
        ],
    }
    for key, child in sorted(getattr(command, "commands", {}).items()):
        yield from _commands(child, f"{name} {key}")


def python_api(root: Path) -> Record:
    from typer.main import get_command

    from perfecthash.cli import app

    package = root / "python/perfecthash"
    return {
        "__all__": python_exports(root),
        "modules": {
            name: list(_members(_module(package / f"{name}.py").body))
            for name in ("table", "advisor", "wasm", "hash_functions", "models")
        },
        "commands": list(_commands(get_command(app), "ph")),
    }


def _esm_exports(text: str) -> Iterator[Record]:
    for match in re.finditer(
        r"^export (?:async )?(?:(const|function|class) (\w+)|\{([^}]+)\})", text, re.M
    ):
        kind, name, names = match.groups()
        line = text.count("\n", 0, match.start()) + 1
        if names:
            for entry in names.split(","):
                if entry.strip():
                    yield {
                        "kind": "reexport",
                        "name": entry.strip().split()[-1],
                        "line": line,
                    }
            continue
        item: Record = {"name": name, "kind": kind, "line": line}
        if kind == "class":
            body = text[match.end() :].split("\n}", 1)[0]
            item["methods"] = re.findall(
                r"(?m)^  (?:static )?(?:async )?([A-Za-z]\w*)\(", body
            )
        elif kind == "function":
            item["signature"] = text[match.start() :].split(") {", 1)[0] + ")"
        yield item


def wasm(root: Path) -> Record:
    modules = {}
    for filename in ("perfecthash-wasm.mjs", "rawdog-wasm-jit.mjs"):
        text = (root / "wasm/js" / filename).read_text(encoding="utf-8")
        modules[filename] = list(_esm_exports(text))
    return {"modules": modules, "c_abi": c_header(root, "PerfectHashWasm.h")}


_RUST_ITEM = re.compile(
    r"^ *(pub (?:const |unsafe |async )*(fn|struct|enum|trait|type|const) "
    r"(\w+)[^;{]*)[;{]",
    re.M,
)


def _rust_items(root: Path, crate: str, filename: str) -> Iterator[Record]:
    path = Path("rust") / crate / "src" / filename
    text = (root / path).read_text(encoding="utf-8")
    lines = text.splitlines()
    for match in _RUST_ITEM.finditer(text):
        line = text.count("\n", 0, match.start())
        signature, kind, name = match.groups()
        docs: list[str] = []
        owner = None
        for index in range(line - 1, -1, -1):
            above = lines[index].strip()
            if above.startswith("///"):
                docs.append(above[3:].strip())
            elif not above.startswith("#["):
                break
        if lines[line].startswith(" "):
            # An extern block contains free functions. Associated items
            # belong to an impl block, even if the method name is shared.
            for index in range(line - 1, -1, -1):
                if lines[index] and not lines[index].startswith(" "):
                    impl = re.match(r"impl(?:<[^>]+>)?\s+(\w+)", lines[index])
                    if impl:
                        owner = impl[1]
                    break
        yield {
            "crate": crate,
            "path": path.as_posix(),
            "line": line + 1,
            "kind": kind,
            "name": name,
            "owner": owner,
            "qualified_name": f"{owner}::{name}" if owner else name,
            "signature": " ".join(signature.split()),
            "doc": "\n".join(reversed(docs)),
        }


def rust(root: Path) -> list[Record]:
    items = []
    for crate, files in (
        ("perfecthash", ("lib.rs", "error.rs", "key.rs")),
        ("perfecthash-sys", ("lib.rs",)),
    ):
        # A pub declaration in a private module can still be re-exported
        # from the crate root (Error), or kept private to seal a trait (Native).
        lib = (root / "rust" / crate / "src/lib.rs").read_text(encoding="utf-8")
        modules = {"lib", *re.findall(r"^pub mod (\w+);", lib, re.M)}
        exports = set(re.findall(r"^pub use (\w+)::(\w+);", lib, re.M))
        for filename in files:
            module = Path(filename).stem
            for item in _rust_items(root, crate, filename):
                name = item["owner"] or item["name"]
                item["exported"] = module in modules or (module, name) in exports
                items.append(item)
    return items
