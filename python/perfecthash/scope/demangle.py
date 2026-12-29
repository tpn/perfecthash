# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency C++ symbol demangler for MSVC, ARM64EC and Itanium ABIs.

Scope artifacts and linker exports store raw decorated symbols so overload
identities, BOLT profiles and LLD/MSVC order files remain exact. Viewers,
reports and symbol filters call this module to format human-readable names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

type SymbolMode = Literal["qualified", "signature", "raw"]
SYMBOL_MODES: tuple[SymbolMode, ...] = ("qualified", "signature", "raw")

_MAX_INPUT = 4096
_MAX_DEPTH = 64
_MAX_STEPS = 4096
_MAX_OUTPUT = 8192
_MAX_SUBS = 512
_ARM64EC_C_IDENT = re.compile(r"^#([A-Za-z_$][A-Za-z0-9_$]*)$")
_CLONE_SUFFIX = re.compile(
    r"((?:\.(?:cold|part|isra|constprop|lto_priv|llvm|omp_fn)(?:\.\d+)?)+)$"
)


@dataclass(frozen=True, slots=True)
class SymbolDisplay:
    """All three display representations for one recorded symbol table entry."""

    raw: str
    qualified: str
    signature: str

    def get(self, mode: SymbolMode) -> str:
        if mode == "qualified":
            return self.qualified
        if mode == "signature":
            return self.signature
        if mode == "raw":
            return self.raw
        raise ValueError(f"unknown symbol display mode: {mode!r}")


class _DemangleError(ValueError):
    """Internal parse failure; callers fall back to the raw symbol."""


def _guard(text: str) -> str:
    if len(text) > _MAX_OUTPUT:
        raise _DemangleError("demangled output exceeds limit")
    return text


def _wrap_declarator(target: str, sigil: str) -> str:
    """Apply outer pointer/reference sigils to the top-level declarator only."""
    angle_depth = 0
    in_quote = False
    open_idx = -1
    close_idx = -1
    for i, ch in enumerate(target):
        if ch == "`":
            in_quote = True
        elif ch == "'" and in_quote:
            in_quote = False
        elif not in_quote:
            if ch == "<":
                angle_depth += 1
            elif ch == ">" and angle_depth > 0:
                angle_depth -= 1
            elif angle_depth == 0 and ch == "(" and open_idx < 0:
                rest = target[i + 1 :]
                # Match `(*...)` / `(&...)` / `(Scope::*...)` before `(` or `[`.
                m = re.match(r"^(?:[^()<>]+::)?([*&][*&A-Za-z_ ]*)\)(?=\(|\[)", rest)
                if m:
                    open_idx = i
                    close_idx = i + 1 + len(m.group(0)) - 1
                    break
    if open_idx >= 0 and close_idx > open_idx:
        prefix = target[:close_idx]
        suffix = target[close_idx:]
        if sigil.startswith("&"):
            is_lref = not sigil.startswith("&&")
            tail = sigil.lstrip("&")
            if prefix.endswith("&&"):
                collapsed = prefix[:-1] if is_lref else prefix
                return _guard(f"{collapsed}{tail}{suffix}")
            if prefix.endswith("&"):
                return _guard(f"{prefix}{tail}{suffix}")
        return _guard(f"{prefix}{sigil}{suffix}")
    if sigil.startswith("&"):
        return _apply_ref(target, sigil)
    return _guard(f"{target}{sigil}")


def _apply_ref(target: str, ref_sigil: str) -> str:
    """Apply C++ reference-collapsing rules (& + && -> &, && + && -> &&)."""
    is_lref = ref_sigil.startswith("&") and not ref_sigil.startswith("&&")
    tail = ref_sigil.lstrip("&")
    if target.endswith("&&"):
        collapsed = target[:-1] if is_lref else target
        return _guard(f"{collapsed}{tail}")
    if target.endswith("&"):
        return _guard(f"{target}{tail}")
    return _guard(f"{target}{ref_sigil}")


def _strip_template_args(name: str) -> str:
    # Do not mistake operator>, operator>>, operator->, or operator<=> for templates.
    if name.startswith("operator"):
        return name
    depth = 0
    start = -1
    for i, ch in enumerate(name):
        if ch == "<":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ">":
            if depth == 0:
                return name
            depth -= 1
            if depth == 0 and i == len(name) - 1 and start >= 0:
                return name[:start]
    return name


def _unqualified_class_name(scope: str) -> str:
    base = _strip_template_args(scope)
    in_quote = False
    depth = 0
    last_sep = -1
    i = 0
    while i < len(base):
        ch = base[i]
        if ch == "`":
            in_quote = True
        elif ch == "'" and in_quote:
            in_quote = False
        elif not in_quote:
            if ch == "<":
                depth += 1
            elif ch == ">" and depth > 0:
                depth -= 1
            elif depth == 0 and base.startswith("::", i):
                last_sep = i
                i += 2
                continue
        i += 1
    return base[last_sep + 2 :] if last_sep >= 0 else base


# ---------------------------------------------------------------------------
# MSVC x64 / x86 & CHPEv2 ARM64EC demangler
# ---------------------------------------------------------------------------

_MSVC_OPS: dict[str, str] = {
    "2": "operator new",
    "3": "operator delete",
    "4": "operator=",
    "5": "operator>>",
    "6": "operator<<",
    "7": "operator!",
    "8": "operator==",
    "9": "operator!=",
    "A": "operator[]",
    "C": "operator->",
    "D": "operator*",
    "E": "operator++",
    "F": "operator--",
    "G": "operator-",
    "H": "operator+",
    "I": "operator&",
    "J": "operator->*",
    "K": "operator/",
    "L": "operator%",
    "M": "operator<",
    "N": "operator<=",
    "O": "operator>",
    "P": "operator>=",
    "Q": "operator,",
    "R": "operator()",
    "S": "operator~",
    "T": "operator^",
    "U": "operator|",
    "V": "operator&&",
    "W": "operator||",
    "X": "operator*=",
    "Y": "operator+=",
    "Z": "operator-=",
}

_MSVC_EXT_OPS: dict[str, str] = {
    "0": "operator/=",
    "1": "operator%=",
    "2": "operator>>=",
    "3": "operator<<=",
    "4": "operator&=",
    "5": "operator|=",
    "6": "operator^=",
    "7": "`vftable'",
    "8": "`vbtable'",
    "9": "`vcall'",
    "A": "`typeof'",
    "B": "`local static guard'",
    "D": "`vbase destructor'",
    "E": "`vector deleting destructor'",
    "F": "`default constructor closure'",
    "G": "`scalar deleting destructor'",
    "H": "`vector constructor iterator'",
    "I": "`vector destructor iterator'",
    "J": "`vector vbase constructor iterator'",
    "K": "`virtual displacement map'",
    "L": "`eh vector constructor iterator'",
    "M": "`eh vector destructor iterator'",
    "N": "`eh vector vbase constructor iterator'",
    "O": "`copy constructor closure'",
    "P": "`udt returning'",
    "S": "`local vftable'",
    "T": "`local vftable constructor closure'",
    "U": "operator new[]",
    "V": "operator delete[]",
    "X": "`placement delete closure'",
    "Y": "`placement delete[] closure'",
}

_MSVC_DOUBLE_EXT_OPS: dict[str, str] = {
    "A": "`managed vector constructor iterator'",
    "B": "`managed vector destructor iterator'",
    "C": "`eh vector copy constructor iterator'",
    "D": "`eh vector vbase copy constructor iterator'",
    "G": "`scalar deleting destructor'",
    "H": "`vector deleting destructor'",
    "M": "operator<=>",
}

_MSVC_PRIMITIVES: dict[str, str] = {
    "C": "signed char",
    "D": "char",
    "E": "unsigned char",
    "F": "short",
    "G": "unsigned short",
    "H": "int",
    "I": "unsigned int",
    "J": "long",
    "K": "unsigned long",
    "M": "float",
    "N": "double",
    "O": "long double",
    "X": "void",
    "Z": "...",
}

_MSVC_EXT_PRIMITIVES: dict[str, str] = {
    "D": "__int8",
    "E": "unsigned __int8",
    "F": "__int16",
    "G": "unsigned __int16",
    "H": "__int32",
    "I": "unsigned __int32",
    "J": "__int64",
    "K": "unsigned __int64",
    "L": "__int128",
    "M": "unsigned __int128",
    "N": "bool",
    "Q": "char8_t",
    "S": "char16_t",
    "U": "char32_t",
    "W": "wchar_t",
}


class _MsvcContext:
    __slots__ = ("names", "types")

    def __init__(self) -> None:
        self.names: list[str] = []
        self.types: list[str] = []

    def remember_name(self, name: str) -> None:
        if name and len(self.names) < 10:
            self.names.append(name)

    def remember_type(self, text: str) -> None:
        if text and len(self.types) < 10:
            self.types.append(text)


class _MsvcParser:
    __slots__ = ("budget", "ctx", "depth", "pos", "text")

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.depth = 0
        self.budget = [_MAX_STEPS]
        self.ctx = _MsvcContext()

    def _step(self) -> None:
        self.budget[0] -= 1
        if self.budget[0] <= 0:
            raise _DemangleError("MSVC step budget exceeded")

    def _enter(self) -> None:
        self._step()
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise _DemangleError("recursion limit")

    def _leave(self) -> None:
        self.depth -= 1

    def peek(self, offset: int = 0) -> str:
        idx = self.pos + offset
        return self.text[idx] if idx < len(self.text) else ""

    def get(self) -> str:
        if self.pos >= len(self.text):
            raise _DemangleError("unexpected end of MSVC symbol")
        ch = self.text[self.pos]
        self.pos += 1
        return ch

    def consume(self, prefix: str) -> bool:
        if self.text.startswith(prefix, self.pos):
            self.pos += len(prefix)
            return True
        return False

    def expect(self, prefix: str) -> None:
        if not self.consume(prefix):
            raise _DemangleError(f"expected {prefix!r}")

    def read_source_name(self, *, remember: bool = True) -> str:
        end = self.text.find("@", self.pos)
        if end <= self.pos:
            raise _DemangleError("empty source identifier")
        name = _guard(self.text[self.pos : end])
        self.pos = end + 1
        if remember:
            self.ctx.remember_name(name)
        return name

    def read_number(self) -> int:
        sign = -1 if self.consume("?") else 1
        ch = self.get()
        if "0" <= ch <= "9":
            return sign * (ord(ch) - ord("0") + 1)
        value = 0
        while "A" <= ch <= "P":
            value = (value << 4) | (ord(ch) - ord("A"))
            ch = self.get()
        if ch != "@":
            raise _DemangleError("unterminated MSVC number")
        return sign * value

    def read_cv(self) -> str:
        while self.peek() in ("E", "I", "F"):
            self.pos += 1
        if self.consume("_"):
            self.get()
        code = self.get()
        idx = ord(code) - ord("A")
        if idx < 0 or idx > 25:
            raise _DemangleError("invalid CV code")
        quals = []
        if idx & 1:
            quals.append("const")
        if idx & 2:
            quals.append("volatile")
        return " ".join(quals)

    def read_template_instantiation(
        self, *, remember_in_outer: bool
    ) -> tuple[str, str]:
        self._enter()
        saved = self.ctx
        self.ctx = _MsvcContext()
        sub_kind = "template"
        try:
            if self.consume("?"):
                base, sub_kind = self.read_unqualified_name(is_root=False)
            else:
                base = self.read_source_name(remember=True)
            args = self.read_template_args()
            targs = _guard(f"<{', '.join(args)}>")
            if sub_kind in ("ctor", "dtor", "conv"):
                rendered = targs
            else:
                rendered = _guard(f"{base}{targs}")
                sub_kind = "template"
        finally:
            self.ctx = saved
            self._leave()
        if remember_in_outer and sub_kind == "template":
            self.ctx.remember_name(rendered)
        return rendered, sub_kind

    def read_template_args(self) -> list[str]:
        args: list[str] = []
        total = 0
        while not self.consume("@"):
            if not self.peek():
                raise _DemangleError("unterminated template argument list")
            if self.consume("$$V") or self.consume("$$Z") or self.consume("$S"):
                continue
            if self.consume("$$T"):
                arg = "std::nullptr_t"
            elif self.consume("$$Y"):
                arg = self.read_qualified_type_name()
            elif self.consume("$0"):
                arg = str(self.read_number())
            elif self.consume("$1") or self.consume("$E") or self.consume("$H"):
                if self.peek() == "?":
                    nested_q, _ = self.read_embedded_symbol()
                    arg = f"&{nested_q}"
                else:
                    arg = str(self.read_number())
            elif self.consume("$2"):
                mantissa = self.read_number()
                exponent = self.read_number()
                arg = f"{mantissa}e{exponent}"
            elif self.consume("?$"):
                arg, _ = self.read_template_instantiation(remember_in_outer=True)
            else:
                arg = self.read_type(allow_backref=True, record_backref=False)
            total += len(arg) + 2
            if total > _MAX_OUTPUT:
                raise _DemangleError("template argument list exceeds limit")
            args.append(arg)
        return args

    def read_unqualified_name(self, *, is_root: bool) -> tuple[str, str]:
        """Return (name_or_targs, special_kind)."""
        if self.consume("$"):
            return self.read_template_instantiation(remember_in_outer=not is_root)
        if self.consume("?A0x"):
            self.read_source_name(remember=True)
            return "`anonymous namespace'", "anon"
        ch = self.get()
        if ch == "0":
            return "", "ctor"
        if ch == "1":
            return "", "dtor"
        if ch == "B":
            return "", "conv"
        if ch in _MSVC_OPS:
            return _MSVC_OPS[ch], "op"
        if ch == "_":
            ext = self.get()
            if ext == "C":
                self.expect("@_")
                self.pos = len(self.text)
                return "`string'", "string"
            if ext == "R":
                return self._read_rtti(), "rtti"
            if ext == "_":
                dext = self.get()
                if dext in ("E", "F"):
                    self._enter()
                    try:
                        inner = self._read_name_piece()
                    finally:
                        self._leave()
                    label = (
                        "dynamic initializer"
                        if dext == "E"
                        else "dynamic atexit destructor"
                    )
                    return f"`{label} for '{inner}''", "special"
                if dext == "K":
                    lit = self.read_source_name(remember=False)
                    return f'operator "" {lit}', "op"
                if dext in _MSVC_DOUBLE_EXT_OPS:
                    return _MSVC_DOUBLE_EXT_OPS[dext], "op"
                raise _DemangleError(f"unknown MSVC ??__ code {dext!r}")
            if ext in _MSVC_EXT_OPS:
                return _MSVC_EXT_OPS[ext], "ext_op"
            raise _DemangleError(f"unknown MSVC ??_ code {ext!r}")
        raise _DemangleError(f"unknown MSVC special code {ch!r}")

    def _read_rtti(self) -> str:
        kind = self.get()
        if kind == "0":
            self.consume("?A")
            tname = self.read_type(allow_backref=False, record_backref=False)
            return f"{tname} `RTTI Type Descriptor'"
        if kind == "1":
            for _ in range(4):
                self.read_number()
            return "`RTTI Base Class Descriptor'"
        if kind == "2":
            return "`RTTI Base Class Array'"
        if kind == "3":
            return "`RTTI Class Hierarchy Descriptor'"
        if kind == "4":
            return "`RTTI Complete Object Locator'"
        raise _DemangleError("unknown RTTI code")

    def _read_name_piece(self) -> str:
        self._step()
        ch = self.peek()
        if not ch:
            raise _DemangleError("missing name piece")
        if "0" <= ch <= "9":
            idx = ord(self.get()) - ord("0")
            if idx >= len(self.ctx.names):
                raise _DemangleError("MSVC name backref out of range")
            return self.ctx.names[idx]
        if self.consume("?$"):
            rendered, sub_kind = self.read_template_instantiation(
                remember_in_outer=True
            )
            if sub_kind != "template":
                raise _DemangleError("unexpected special template in scope")
            return rendered
        if self.consume("?A0x"):
            self.read_source_name(remember=True)
            return "`anonymous namespace'"
        if self.peek() == "?" and (
            "0" <= self.peek(1) <= "9"
            or "A" <= self.peek(1) <= "P"
            or (self.peek(1) == "?" and self.peek(2) != "$")
        ):
            saved_pos = self.pos
            try:
                self.pos += 1
                disc = self.read_number()
                self.expect("?")
                outer_q, _ = self.read_embedded_symbol()
                return _guard(f"`{outer_q}'::`{disc}'")
            except _DemangleError:
                self.pos = saved_pos
        if self.consume("?"):
            piece, _ = self.read_unqualified_name(is_root=False)
            return piece
        return self.read_source_name(remember=True)

    def read_scope_chain(self) -> list[str]:
        scopes: list[str] = []
        total = 0
        while not self.consume("@"):
            if not self.peek():
                raise _DemangleError("unterminated scope chain")
            piece = self._read_name_piece()
            total += len(piece) + 2
            if total > _MAX_OUTPUT:
                raise _DemangleError("MSVC scope chain exceeds limit")
            scopes.append(piece)
        scopes.reverse()
        return scopes

    def read_qualified_type_name(self) -> str:
        first = self._read_name_piece()
        scopes = self.read_scope_chain()
        scopes.append(first)
        return _guard("::".join(scopes))

    def read_embedded_symbol(self) -> tuple[str, str]:
        """Parse an embedded ?... symbol (sharing outer name backrefs)."""
        self._enter()
        saved_types = self.ctx.types
        self.ctx.types = []
        try:
            return self.parse_symbol(is_root=False)
        finally:
            self.ctx.types = saved_types
            self._leave()

    def parse_symbol(self, *, is_root: bool = True) -> tuple[str, str]:
        self.expect("?")
        if self.consume("?"):
            leaf, kind = self.read_unqualified_name(is_root=is_root)
        else:
            leaf = self.read_source_name(remember=True)
            kind = "ident"

        if kind == "string":
            return leaf, leaf
        if kind == "rtti" and leaf.endswith("`RTTI Type Descriptor'"):
            self.expect("@8")
            return leaf, leaf

        scopes = self.read_scope_chain()
        targs_suffix = leaf  # Non-empty for templated ctor/dtor/conversion operator.
        if kind == "ctor":
            if not scopes:
                raise _DemangleError("MSVC constructor without enclosing class")
            cls = _unqualified_class_name(scopes[-1])
            leaf = _guard(f"{cls}{targs_suffix}")
        elif kind == "dtor":
            if not scopes:
                raise _DemangleError("MSVC destructor without enclosing class")
            cls = _unqualified_class_name(scopes[-1])
            leaf = _guard(f"~{cls}{targs_suffix}")

        prefix = "::".join(scopes)
        qualified = _guard(f"{prefix}::{leaf}" if prefix and leaf else (prefix or leaf))

        # ARM64EC hybrid marker sits immediately at the function-encoding boundary.
        has_ec_tag = self.consume("$$h")
        nxt = self.peek()
        if not has_ec_tag and (not nxt or nxt in ("6", "7", "8", "9")):
            if not nxt and is_root:
                raise _DemangleError("missing MSVC encoding tail")
            self._skip_data_tail()
            return qualified, qualified
        if not has_ec_tag and "0" <= nxt <= "5":
            self._skip_variable_encoding()
            return qualified, qualified

        ret_type, params, this_quals = self._read_function_encoding(
            need_return=(kind == "conv")
        )
        if kind == "conv":
            if not ret_type:
                raise _DemangleError("missing conversion operator target type")
            leaf = _guard(f"operator {ret_type}{targs_suffix}")
            qualified = _guard(f"{prefix}::{leaf}" if prefix else leaf)

        suffix = f" {this_quals}" if this_quals else ""
        signature = _guard(f"{qualified}({', '.join(params)}){suffix}")
        return qualified, signature

    def _skip_data_tail(self) -> None:
        if not self.peek():
            return
        code = self.get()
        if code in ("6", "7"):
            self.read_cv()
            while not self.consume("@"):
                if not self.peek():
                    raise _DemangleError("unterminated vftable/vbtable target")
                self.read_qualified_type_name()
        elif code in ("8", "9"):
            return

    def _skip_variable_encoding(self) -> None:
        storage = self.get()
        if storage == "5":
            self.read_number()
            return
        self.read_type(allow_backref=True, record_backref=False)
        self.read_cv()

    def _read_function_encoding(
        self, *, need_return: bool
    ) -> tuple[str, list[str], str]:
        self.consume("$$h")
        is_member, is_static = self._read_access_and_thunk()
        ref_qual = ""
        this_cv = ""
        if is_member and not is_static:
            while self.peek() in ("E", "I", "F"):
                self.pos += 1
            if self.consume("G"):
                ref_qual = "&"
            elif self.consume("H"):
                ref_qual = "&&"
            this_cv = self.read_cv()

        self._read_calling_convention()

        if self.consume("@"):
            ret_type = ""
        else:
            ret_cv = ""
            if self.consume("?"):
                ret_cv = self.read_cv()
            ret_type = self.read_type(allow_backref=True, record_backref=False)
            if ret_cv and need_return and not ret_type.endswith(ret_cv):
                ret_type = f"{ret_cv} {ret_type}"

        params = self._read_param_list()
        self._require_exception_spec()
        quals = " ".join(q for q in (this_cv, ref_qual) if q)
        return ret_type, params, quals

    def _read_access_and_thunk(self) -> tuple[bool, bool]:
        if self.consume("$"):
            kind = self.get()
            if kind == "B":
                self.read_number()
                self.get()
                return False, True
            if kind == "R":
                sub = self.get()
                for _ in range(4):
                    self.read_number()
                return True, sub in ("C", "D", "K", "L", "S", "T")
            if "0" <= kind <= "5":
                self.read_number()
                self.read_number()
                return True, False
            raise _DemangleError(f"unknown MSVC $-access {kind!r}")

        ch = self.get()
        if ch in ("Y", "Z"):
            return False, False
        if ch in ("G", "H", "O", "P", "W", "X"):
            self.read_number()
            return True, False
        if ch in ("C", "D", "K", "L", "S", "T"):
            return True, True
        if ch in ("A", "B", "E", "F", "I", "J", "M", "N", "Q", "R", "U", "V"):
            return True, False
        raise _DemangleError(f"unknown MSVC access code {ch!r}")

    def _read_calling_convention(self) -> None:
        self.consume("$$h")
        ch = self.get()
        if not ("A" <= ch <= "W"):
            raise _DemangleError(f"unknown MSVC calling convention {ch!r}")

    def _read_param_list(self) -> list[str]:
        if self.consume("X"):
            return []
        params: list[str] = []
        total = 0
        while not self.consume("@"):
            if self.consume("Z"):
                params.append("...")
                break
            if not self.peek():
                raise _DemangleError("unterminated parameter list")
            arg = self.read_type(allow_backref=True, record_backref=True)
            total += len(arg) + 2
            if total > _MAX_OUTPUT:
                raise _DemangleError("parameter list exceeds limit")
            params.append(arg)
        return params

    def _require_exception_spec(self) -> str:
        if self.consume("Z"):
            return ""
        if self.consume("_E"):
            return " noexcept"
        raise _DemangleError("missing MSVC exception specification")

    def read_type(self, *, allow_backref: bool, record_backref: bool) -> str:
        self._enter()
        start = self.pos
        try:
            ch = self.peek()
            if not ch:
                raise _DemangleError("expected MSVC type")
            if allow_backref and "0" <= ch <= "9":
                idx = ord(self.get()) - ord("0")
                if idx >= len(self.ctx.types):
                    raise _DemangleError("MSVC type backref out of range")
                return self.ctx.types[idx]
            result = self._read_non_backref_type()
        finally:
            self._leave()
        if record_backref and (self.pos - start) > 1:
            self.ctx.remember_type(result)
        return _guard(result)

    def _read_non_backref_type(self) -> str:
        if self.consume("$$Q"):
            return self._read_pointer_like("&&")
        if self.consume("$$R"):
            return self._read_pointer_like("&& volatile")
        if self.consume("$$A6"):
            return self._read_func_type("")
        if self.consume("$$A8@@"):
            return self._read_func_type("")
        if self.consume("$$C"):
            cv = self.read_cv()
            inner = self.read_type(allow_backref=False, record_backref=False)
            return f"{inner} {cv}".strip() if cv else inner
        if self.consume("$$B"):
            self.consume("Y")
            return self._read_array_type("")
        if self.consume("$$T"):
            return "std::nullptr_t"

        ch = self.get()
        if ch in _MSVC_PRIMITIVES:
            return _MSVC_PRIMITIVES[ch]
        if ch == "_":
            ext = self.get()
            if ext in _MSVC_EXT_PRIMITIVES:
                return _MSVC_EXT_PRIMITIVES[ext]
            raise _DemangleError(f"unknown MSVC extended primitive _{ext}")
        if ch in ("T", "U", "V"):
            return self.read_qualified_type_name()
        if ch == "W":
            if self.get() != "4":
                raise _DemangleError("expected W4 enum")
            return self.read_qualified_type_name()
        if ch in ("P", "Q", "R", "S"):
            outer_cv = {
                "P": "",
                "Q": " const",
                "R": " volatile",
                "S": " const volatile",
            }[ch]
            return self._read_pointer_like("*" + outer_cv)
        if ch in ("A", "B"):
            outer_cv = "" if ch == "A" else " volatile"
            return self._read_pointer_like("&" + outer_cv)
        if ch == "Y":
            return self._read_array_type("")
        if ch == "?":
            cv = self.read_cv()
            inner = self.read_type(allow_backref=False, record_backref=False)
            return f"{inner} {cv}".strip() if cv else inner
        raise _DemangleError(f"unsupported MSVC type {ch!r}")

    def _read_pointer_like(self, sigil: str) -> str:
        while self.peek() in ("E", "I", "F"):
            self.pos += 1
        self.consume("$$h")
        if self.peek() == "6":
            self.pos += 1
            return self._read_func_type(sigil)
        if self.peek() == "8":
            self.pos += 1
            return self._read_member_func_ptr(sigil)
        if sigil.startswith("*") and self.peek() in ("Q", "R", "S", "T"):
            mcv_code = self.get()
            mcv = {
                "Q": "",
                "R": " const",
                "S": " volatile",
                "T": " const volatile",
            }[mcv_code]
            cls = self.read_qualified_type_name()
            target = self.read_type(allow_backref=False, record_backref=False)
            return f"{target}{mcv} {cls}::{sigil}"

        pointee_cv = self.read_cv()
        if self.consume("Y"):
            return self._read_array_type(sigil, elem_cv=pointee_cv)
        pointee_is_ptr = self.peek() in ("P", "Q", "R", "S")
        target = self.read_type(allow_backref=False, record_backref=False)
        if pointee_cv and not pointee_is_ptr:
            target = f"{target} {pointee_cv}"
        return _wrap_declarator(target, sigil)

    def _read_array_type(self, ptr_sigil: str, *, elem_cv: str = "") -> str:
        ndim = self.read_number()
        if ndim <= 0 or ndim > 32:
            raise _DemangleError("invalid array dimension count")
        dims = "".join(f"[{self.read_number()}]" for _ in range(ndim))
        elem = self.read_type(allow_backref=False, record_backref=False)
        if elem_cv and not elem.endswith(elem_cv):
            elem = f"{elem} {elem_cv}"
        if ptr_sigil:
            return f"{elem} ({ptr_sigil}){dims}"
        return f"{elem}{dims}"

    def _read_func_type(self, ptr_sigil: str) -> str:
        self._read_calling_convention()
        ret_cv = self.read_cv() if self.consume("?") else ""
        ret = self.read_type(allow_backref=True, record_backref=False)
        if ret_cv:
            ret = f"{ret} {ret_cv}"
        params = self._read_param_list()
        exc = self._require_exception_spec()
        declarator = f"({ptr_sigil})" if ptr_sigil else ""
        return f"{ret} {declarator}({', '.join(params)}){exc}".replace("  ", " ")

    def _read_member_func_ptr(self, ptr_sigil: str) -> str:
        cls = self.read_qualified_type_name()
        self.consume("$$h")
        while self.peek() in ("E", "I", "F"):
            self.pos += 1
        ref_qual = "&" if self.consume("G") else ("&&" if self.consume("H") else "")
        this_cv = self.read_cv()
        self._read_calling_convention()
        ret_cv = self.read_cv() if self.consume("?") else ""
        ret = self.read_type(allow_backref=True, record_backref=False)
        if ret_cv:
            ret = f"{ret} {ret_cv}"
        params = self._read_param_list()
        exc = self._require_exception_spec()
        quals = " ".join(q for q in (this_cv, ref_qual) if q)
        suffix = f" {quals}{exc}" if quals else exc
        sigil = ptr_sigil or "*"
        return f"{ret} ({cls}::{sigil})({', '.join(params)}){suffix}"


def _demangle_msvc(raw: str) -> SymbolDisplay:
    normalized = raw[1:] if raw.startswith("#?") else raw
    parser = _MsvcParser(normalized)
    qualified, signature = parser.parse_symbol(is_root=True)
    if parser.pos != len(normalized):
        raise _DemangleError("trailing unparsed MSVC characters")
    return SymbolDisplay(raw=raw, qualified=qualified, signature=signature)


# ---------------------------------------------------------------------------
# Itanium C++ ABI (_Z / __Z) demangler
# ---------------------------------------------------------------------------

_ITANIUM_STD_SUBS: dict[str, str] = {
    "t": "std",
    "a": "std::allocator",
    "b": "std::basic_string",
    "s": "std::string",
    "i": "std::istream",
    "o": "std::ostream",
    "d": "std::iostream",
}

_ITANIUM_BUILTINS: dict[str, str] = {
    "v": "void",
    "w": "wchar_t",
    "b": "bool",
    "c": "char",
    "a": "signed char",
    "h": "unsigned char",
    "s": "short",
    "t": "unsigned short",
    "i": "int",
    "j": "unsigned int",
    "l": "long",
    "m": "unsigned long",
    "x": "long long",
    "y": "unsigned long long",
    "n": "__int128",
    "o": "unsigned __int128",
    "f": "float",
    "d": "double",
    "e": "long double",
    "g": "__float128",
    "z": "...",
}

_ITANIUM_EXT_BUILTINS: dict[str, str] = {
    "a": "auto",
    "c": "decltype(auto)",
    "d": "decimal64",
    "e": "decimal128",
    "f": "decimal32",
    "h": "half",
    "i": "char32_t",
    "n": "std::nullptr_t",
    "s": "char16_t",
    "u": "char8_t",
}

_ITANIUM_OPS: dict[str, str] = {
    "nw": "operator new",
    "na": "operator new[]",
    "dl": "operator delete",
    "da": "operator delete[]",
    "ps": "operator+",
    "ng": "operator-",
    "ad": "operator&",
    "de": "operator*",
    "co": "operator~",
    "pl": "operator+",
    "mi": "operator-",
    "ml": "operator*",
    "dv": "operator/",
    "rm": "operator%",
    "an": "operator&",
    "or": "operator|",
    "eo": "operator^",
    "aS": "operator=",
    "pL": "operator+=",
    "mI": "operator-=",
    "mL": "operator*=",
    "dV": "operator/=",
    "rM": "operator%=",
    "aN": "operator&=",
    "oR": "operator|=",
    "eO": "operator^=",
    "ls": "operator<<",
    "rs": "operator>>",
    "lS": "operator<<=",
    "rS": "operator>>=",
    "eq": "operator==",
    "ne": "operator!=",
    "lt": "operator<",
    "gt": "operator>",
    "le": "operator<=",
    "ge": "operator>=",
    "ss": "operator<=>",
    "nt": "operator!",
    "aa": "operator&&",
    "oo": "operator||",
    "pp": "operator++",
    "mm": "operator--",
    "cm": "operator,",
    "pm": "operator->*",
    "pt": "operator->",
    "cl": "operator()",
    "ix": "operator[]",
    "qu": "operator?",
}

type _TemplateEntry = str | tuple[str, ...]


class _ItaniumParser:
    __slots__ = (
        "allow_unbound_tparam",
        "budget",
        "data",
        "depth",
        "observed_pack_len",
        "pack_index",
        "pos",
        "stop_tparam_targs",
        "subs",
        "templates",
    )

    def __init__(
        self,
        data: bytes,
        pos: int = 0,
        *,
        depth: int = 0,
        budget: list[int] | None = None,
    ) -> None:
        self.data = data
        self.pos = pos
        self.depth = depth
        self.budget = budget if budget is not None else [_MAX_STEPS]
        self.subs: list[_TemplateEntry] = []
        self.templates: list[_TemplateEntry] | None = None
        self.pack_index: int | None = None
        self.observed_pack_len: int | None = None
        self.allow_unbound_tparam = False
        self.stop_tparam_targs = False

    def _step(self) -> None:
        self.budget[0] -= 1
        if self.budget[0] <= 0:
            raise _DemangleError("Itanium step budget exceeded")

    def _enter(self) -> None:
        self._step()
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise _DemangleError("Itanium recursion limit")

    def _leave(self) -> None:
        self.depth -= 1

    def peek(self, offset: int = 0) -> str:
        idx = self.pos + offset
        if idx < len(self.data):
            b = self.data[idx]
            return chr(b) if b < 0x80 else "\x80"
        return ""

    def slice_ascii(self, length: int) -> str:
        chunk = self.data[self.pos : self.pos + length]
        if any(b >= 0x80 for b in chunk):
            return ""
        return chunk.decode("ascii")

    def get(self) -> str:
        if self.pos >= len(self.data):
            raise _DemangleError("unexpected end of Itanium symbol")
        b = self.data[self.pos]
        if b >= 0x80:
            raise _DemangleError("unexpected non-ASCII grammar byte")
        self.pos += 1
        return chr(b)

    def consume(self, prefix: str) -> bool:
        raw = prefix.encode("ascii")
        if self.data.startswith(raw, self.pos):
            self.pos += len(raw)
            return True
        return False

    def expect(self, prefix: str) -> None:
        if not self.consume(prefix):
            raise _DemangleError(f"expected {prefix!r}")

    def remember(self, entity: _TemplateEntry) -> None:
        if entity or isinstance(entity, tuple):
            if len(self.subs) >= _MAX_SUBS:
                raise _DemangleError("Itanium substitution table limit")
            if isinstance(entity, tuple):
                self.subs.append(entity)
            else:
                self.subs.append(_guard(entity))

    def read_length(self) -> int:
        start = self.pos
        while self.pos < len(self.data) and 48 <= self.data[self.pos] <= 57:
            self.pos += 1
        if self.pos == start:
            raise _DemangleError("expected decimal length")
        return int(self.data[start : self.pos].decode("ascii"))

    def read_source_name(self) -> str:
        length = self.read_length()
        if length <= 0:
            raise _DemangleError("zero-length Itanium source name")
        end = self.pos + length
        if end > len(self.data):
            raise _DemangleError("truncated Itanium source name")
        try:
            name = self.data[self.pos : end].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _DemangleError("invalid UTF-8 source identifier") from exc
        self.pos = end
        if name.startswith("_GLOBAL__N_"):
            return "(anonymous namespace)"
        return _guard(name)

    def read_abi_tags(self, base: str) -> str:
        while self.consume("B"):
            tag = self.read_source_name()
            base = _guard(f"{base}[abi:{tag}]")
        return base

    def _resolve_pack_or_str(self, entry: _TemplateEntry) -> str:
        if isinstance(entry, tuple):
            self.observed_pack_len = len(entry)
            if self.pack_index is not None:
                if len(entry) == 0 and self.pack_index == 0:
                    return "void"
                if self.pack_index >= len(entry):
                    raise _DemangleError("pack expansion index out of range")
                return entry[self.pack_index]
            return ", ".join(entry)
        return entry

    def read_substitution(self) -> str:
        self.expect("S")
        ch = self.peek()
        if ch in _ITANIUM_STD_SUBS:
            self.pos += 1
            return _ITANIUM_STD_SUBS[ch]
        if self.consume("_"):
            if not self.subs:
                raise _DemangleError("empty Itanium substitution table")
            return self._resolve_pack_or_str(self.subs[0])
        start = self.pos
        while self.pos < len(self.data) and self.data[self.pos] != 95:  # '_'
            b = self.data[self.pos]
            if not ((48 <= b <= 57) or (65 <= b <= 90)):
                raise _DemangleError("invalid base36 substitution")
            self.pos += 1
        self.expect("_")
        idx = (
            int(self.data[start : self.pos - 1].decode("ascii"), 36) + 1
            if self.pos - 1 > start
            else 0
        )
        if idx >= len(self.subs):
            raise _DemangleError("Itanium substitution out of range")
        return self._resolve_pack_or_str(self.subs[idx])

    def _template_entry(self, idx: int) -> _TemplateEntry:
        if self.templates is None:
            if self.allow_unbound_tparam:
                return f"T{idx}"
            raise _DemangleError("unbound Itanium template parameter")
        if idx >= len(self.templates):
            raise _DemangleError("Itanium template parameter out of range")
        return self.templates[idx]

    def read_template_param(self) -> tuple[str, _TemplateEntry]:
        self.expect("T")
        if self.consume("_"):
            idx = 0
        else:
            idx = self.read_length() + 1
            self.expect("_")
        entry = self._template_entry(idx)
        return self._resolve_pack_or_str(entry), entry

    def read_cv_ref(self) -> tuple[str, str]:
        cv: list[str] = []
        while self.peek() in ("r", "V", "K"):
            ch = self.get()
            if ch == "K":
                cv.append("const")
            elif ch == "V":
                cv.append("volatile")
            elif ch == "r":
                cv.append("__restrict")
        ref = ""
        if self.consume("R"):
            ref = "&"
        elif self.consume("O"):
            ref = "&&"
        return " ".join(cv), ref

    def parse_encoding(self) -> tuple[str, str]:
        self._enter()
        try:
            for code, label in (
                ("TV", "vtable for "),
                ("TI", "typeinfo for "),
                ("TS", "typeinfo name for "),
                ("TT", "VTT for "),
            ):
                if self.consume(code):
                    t = self.read_type()
                    res = _guard(label + t)
                    return res, res
            if self.consume("GV"):
                name, _, _ = self.read_name(bind_templates=False)
                res = _guard("guard variable for " + name)
                return res, res
            if self.consume("GTt"):
                q, s = self.parse_encoding()
                return _guard(f"transaction clone for {q}"), _guard(
                    f"transaction clone for {s}"
                )
            if self.consume("TH"):
                name, _, _ = self.read_name(bind_templates=False)
                res = _guard(f"TLS init function for {name}")
                return res, res
            if self.consume("TW"):
                name, _, _ = self.read_name(bind_templates=False)
                res = _guard(f"TLS wrapper function for {name}")
                return res, res
            if self.consume("GR"):
                name, _, _ = self.read_name(bind_templates=False)
                self._skip_call_offset()
                res = _guard(f"reference temporary for {name}")
                return res, res
            if self.consume("Th"):
                self._skip_call_offset()
                q, s = self.parse_encoding()
                return _guard(f"non-virtual thunk to {q}"), _guard(
                    f"non-virtual thunk to {s}"
                )
            if self.consume("Tv"):
                self._skip_call_offset()
                self._skip_call_offset()
                q, s = self.parse_encoding()
                return _guard(f"virtual thunk to {q}"), _guard(f"virtual thunk to {s}")
            if self.consume("Tc"):
                self._skip_tagged_call_offset()
                self._skip_tagged_call_offset()
                q, s = self.parse_encoding()
                return _guard(f"covariant return thunk to {q}"), _guard(
                    f"covariant return thunk to {s}"
                )

            name, quals, has_return_type = self.read_name(bind_templates=True)
            if self.pos >= len(self.data) or self.peek() == "E":
                return name, name

            types = self._read_param_types()
            if has_return_type and types:
                # Template functions (except ctors/dtors) encode return type first.
                types = types[1:]
            if types == ["void"]:
                types = []

            suffix = f" {quals}" if quals else ""
            sig = _guard(f"{name}({', '.join(types)}){suffix}")
            return name, sig
        finally:
            self._leave()

    def _read_param_types(self) -> list[str]:
        types: list[str] = []
        total = 0
        while self.pos < len(self.data) and self.peek() != "E":
            if self.consume("Dp"):
                expanded = self._expand_pack_type()
                for item in expanded:
                    total += len(item) + 2
                    if total > _MAX_OUTPUT:
                        raise _DemangleError("Itanium parameter list exceeds limit")
                    types.append(item)
            else:
                item = self.read_type()
                total += len(item) + 2
                if total > _MAX_OUTPUT:
                    raise _DemangleError("Itanium parameter list exceeds limit")
                types.append(item)
        return types

    def _expand_pack_type(self) -> list[str]:
        pattern_start = self.pos
        saved_subs_len = len(self.subs)
        saved_pack = self.pack_index
        saved_observed = self.observed_pack_len
        try:
            self.pack_index = 0
            self.observed_pack_len = None
            first = self.read_type()
            pack_len = self.observed_pack_len
            end_pos = self.pos
            if pack_len is None:
                res = _guard(f"{first}...")
                self.remember(res)
                return [res]
            if pack_len == 0:
                del self.subs[saved_subs_len:]
                self.remember("")
                return []
            subs_after_first = list(self.subs)
            result = [first]
            total = len(first)
            for i in range(1, pack_len):
                self.pos = pattern_start
                self.subs = list(subs_after_first[:saved_subs_len])
                self.pack_index = i
                item = self.read_type()
                total += len(item) + 2
                if total > _MAX_OUTPUT:
                    raise _DemangleError("Itanium pack expansion exceeds limit")
                result.append(item)
                end_pos = self.pos
            self.pos = end_pos
            self.subs = subs_after_first
            self.remember(tuple(result))
            return result
        finally:
            self.pack_index = saved_pack
            self.observed_pack_len = saved_observed

    def _skip_call_offset(self) -> None:
        while self.pos < len(self.data) and self.data[self.pos] != 95:  # '_'
            self.pos += 1
        self.expect("_")

    def _skip_tagged_call_offset(self) -> None:
        kind = self.get()
        if kind == "h":
            self._skip_call_offset()
        elif kind == "v":
            self._skip_call_offset()
            self._skip_call_offset()
        else:
            raise _DemangleError("invalid Itanium thunk call-offset")

    def read_name(self, *, bind_templates: bool) -> tuple[str, str, bool]:
        self._enter()
        try:
            if self.consume("N"):
                return self._read_nested_name(bind_templates=bind_templates)
            if self.consume("Z"):
                return self._read_local_name(bind_templates=bind_templates)
            return self._read_unscoped_name(bind_templates=bind_templates)
        finally:
            self._leave()

    def _format_targs(self, entries: list[_TemplateEntry]) -> str:
        flat: list[str] = []
        for entry in entries:
            if isinstance(entry, tuple):
                flat.extend(entry)
            else:
                flat.append(entry)
        return _guard(f"<{', '.join(flat)}>")

    def _read_unscoped_name(self, *, bind_templates: bool) -> tuple[str, str, bool]:
        prefix = ""
        if self.consume("St"):
            prefix = "std::"
        is_conv = self.slice_ascii(2) == "cv" and not prefix
        cv_pos = self.pos
        cv_subs_len = len(self.subs)
        if self.peek() == "S" and not prefix:
            base = self.read_substitution()
        else:
            unqual = self.read_unqualified_name(last_class="", defer_conv_targs=is_conv)
            base = f"{prefix}{unqual}"
        base = self.read_abi_tags(base)
        if self.peek() == "I":
            self.remember(base)
            entries = self.read_template_args()
            if bind_templates:
                self.templates = entries
            if is_conv:
                base = self._resolve_templated_conv(cv_pos, cv_subs_len, entries)
            full = _guard(f"{base}{self._format_targs(entries)}")
            return full, "", True
        return _guard(base), "", False

    def _read_nested_name(self, *, bind_templates: bool) -> tuple[str, str, bool]:
        cv, ref = self.read_cv_ref()
        quals = " ".join(q for q in (cv, ref) if q)
        parts: list[str] = []
        total_len = 0
        is_template_last = False
        is_ctor_dtor_last = False

        if self.peek() == "S":
            sub = self.read_substitution()
            total_len += len(sub)
            parts.append(sub)
        elif self.peek() == "T":
            tp, tp_entry = self.read_template_param()
            total_len += len(tp)
            parts.append(tp)
            self.remember(tp_entry)
        elif self.consume("Dt") or self.consume("DT"):
            self._skip_until_e()
            parts.append("decltype(...)")
            total_len += 13

        last_conv_span: tuple[int, int] | None = None
        while not self.consume("E"):
            if not self.peek():
                raise _DemangleError("unterminated Itanium nested-name")
            if self.peek() == "I":
                if not parts:
                    raise _DemangleError("missing template prefix in nested-name")
                entries = self.read_template_args()
                if bind_templates:
                    self.templates = entries
                if last_conv_span is not None:
                    parts[-1] = self._resolve_templated_conv(
                        last_conv_span[0], last_conv_span[1], entries
                    )
                    last_conv_span = None
                formatted = self._format_targs(entries)
                total_len += len(formatted)
                if total_len > _MAX_OUTPUT:
                    raise _DemangleError("Itanium nested-name exceeds limit")
                parts[-1] = _guard(f"{parts[-1]}{formatted}")
                is_template_last = True
                if self.peek() != "E":
                    self.remember("::".join(parts))
                continue
            if self.consume("M"):
                continue
            last_cls = _unqualified_class_name(parts[-1]) if parts else ""
            two = self.slice_ascii(2)
            three = self.slice_ascii(3)
            is_ctor_dtor_last = two in (
                "C1",
                "C2",
                "C3",
                "D0",
                "D1",
                "D2",
            ) or three in ("CI1", "CI2")
            last_conv_span = (self.pos, len(self.subs)) if two == "cv" else None
            piece = self.read_unqualified_name(
                last_class=last_cls, defer_conv_targs=(two == "cv")
            )
            piece = self.read_abi_tags(piece)
            total_len += len(piece) + 2
            if total_len > _MAX_OUTPUT:
                raise _DemangleError("Itanium nested-name exceeds limit")
            parts.append(piece)
            is_template_last = False
            if self.peek() != "E":
                self.remember("::".join(parts))

        if not parts:
            raise _DemangleError("empty Itanium nested-name")

        return (
            _guard("::".join(parts)),
            quals,
            is_template_last and not is_ctor_dtor_last,
        )

    def _read_local_name(self, *, bind_templates: bool) -> tuple[str, str, bool]:
        saved_templates = self.templates
        outer_q, _ = self.parse_encoding()
        self.templates = saved_templates
        self.expect("E")
        if self.consume("s"):
            return _guard(f"{outer_q}::string literal"), "", False
        inner, quals, is_tmpl = (
            self.read_name(bind_templates=bind_templates)
            if self.peek() != "d"
            else ("default arg", "", False)
        )
        if self.consume("_"):
            while self.pos < len(self.data) and 48 <= self.data[self.pos] <= 57:
                self.pos += 1
        return _guard(f"{outer_q}::{inner}"), quals, is_tmpl

    def _resolve_templated_conv(
        self, cv_pos: int, cv_subs_len: int, entries: list[_TemplateEntry]
    ) -> str:
        end_pos = self.pos
        saved_subs = list(self.subs)
        saved_templates = self.templates
        saved_stop = self.stop_tparam_targs
        try:
            self.pos = cv_pos + 2
            del self.subs[cv_subs_len:]
            self.templates = entries
            self.stop_tparam_targs = True
            t = self.read_type()
            resolved = self.read_abi_tags(f"operator {t}")
            return _guard(resolved)
        finally:
            self.pos = end_pos
            self.subs = saved_subs
            self.templates = saved_templates
            self.stop_tparam_targs = saved_stop

    def read_unqualified_name(
        self, *, last_class: str, defer_conv_targs: bool = False
    ) -> str:
        if self.consume("L"):
            name = self.read_source_name()
            if self.consume("_"):
                while self.pos < len(self.data) and 48 <= self.data[self.pos] <= 57:
                    self.pos += 1
            return name
        ch = self.peek()
        if "0" <= ch <= "9":
            return self.read_source_name()
        if self.consume("CI1") or self.consume("CI2"):
            base_cls = _unqualified_class_name(self.read_type())
            return base_cls or last_class or "ctor"
        if self.consume("C1") or self.consume("C2") or self.consume("C3"):
            return last_class or "ctor"
        if self.consume("D0") or self.consume("D1") or self.consume("D2"):
            return f"~{last_class}" if last_class else "~dtor"
        if self.consume("cv"):
            saved_allow = self.allow_unbound_tparam
            saved_stop = self.stop_tparam_targs
            if defer_conv_targs and self.templates is None:
                self.allow_unbound_tparam = True
            if defer_conv_targs:
                self.stop_tparam_targs = True
            try:
                t = self.read_type()
            finally:
                self.allow_unbound_tparam = saved_allow
                self.stop_tparam_targs = saved_stop
            return f"operator {t}"
        if self.consume("li"):
            return f'operator"" {self.read_source_name()}'
        if self.consume("Ut"):
            num = self._read_opt_digits_underscore()
            return f"{{unnamed type#{num}}}"
        if self.consume("Ul"):
            params: list[str] = []
            total = 0
            while not self.consume("E"):
                item = self.read_type()
                total += len(item) + 2
                if total > _MAX_OUTPUT:
                    raise _DemangleError("Itanium lambda signature exceeds limit")
                params.append(item)
            if params == ["void"]:
                params = []
            num = self._read_opt_digits_underscore()
            return f"{{lambda({', '.join(params)})#{num}}}"
        two = self.slice_ascii(2)
        if two in _ITANIUM_OPS:
            self.pos += 2
            return _ITANIUM_OPS[two]
        raise _DemangleError(f"unsupported Itanium unqualified name at {two!r}")

    def _read_opt_digits_underscore(self) -> int:
        start = self.pos
        while self.pos < len(self.data) and 48 <= self.data[self.pos] <= 57:
            self.pos += 1
        val = (
            int(self.data[start : self.pos].decode("ascii")) + 2
            if self.pos > start
            else 1
        )
        self.expect("_")
        return val

    def read_template_args(self) -> list[_TemplateEntry]:
        self.expect("I")
        args: list[_TemplateEntry] = []
        total = 0
        while not self.consume("E"):
            if not self.peek():
                raise _DemangleError("unterminated Itanium template-args")
            if self.consume("J"):
                pack: list[str] = []
                while not self.consume("E"):
                    if not self.peek():
                        raise _DemangleError("unterminated Itanium argument pack")
                    item = self._read_single_template_arg()
                    total += len(item) + 2
                    if total > _MAX_OUTPUT:
                        raise _DemangleError("Itanium template-args exceed limit")
                    pack.append(item)
                args.append(tuple(pack))
            else:
                item = self._read_single_template_arg()
                total += len(item) + 2
                if total > _MAX_OUTPUT:
                    raise _DemangleError("Itanium template-args exceed limit")
                args.append(item)
        return args

    def _read_single_template_arg(self) -> str:
        if self.consume("L"):
            return self._read_expr_primary()
        if self.consume("X"):
            self._skip_until_e()
            return "..."
        return self.read_type()

    def _read_expr_primary(self) -> str:
        if self.consume("_Z"):
            sub = _ItaniumParser(
                self.data, self.pos, depth=self.depth, budget=self.budget
            )
            q, _ = sub.parse_encoding()
            self.pos = sub.pos
            self.expect("E")
            return q
        t = self.read_type()
        neg = "-" if self.consume("n") else ""
        start = self.pos
        while self.pos < len(self.data) and self.data[self.pos] != 69:  # 'E'
            self.pos += 1
        val = self.data[start : self.pos].decode("utf-8", "replace")
        self.expect("E")
        if t == "bool":
            return "true" if val == "1" else "false"
        return f"{neg}{val}" if val else f"({t})0"

    def _skip_until_e(self) -> None:
        depth = 1
        while depth > 0:
            ch = self.get()
            if ch in ("I", "J", "N", "Z", "L", "X", "F"):
                depth += 1
            elif ch == "E":
                depth -= 1

    def _read_array_dims_and_elem(self, *, remember_all: bool) -> tuple[str, str]:
        dims: list[str] = []
        while self.consume("A"):
            dim_start = self.pos
            while self.pos < len(self.data) and self.data[self.pos] != 95:  # '_'
                self.pos += 1
            dim = self.data[dim_start : self.pos].decode("utf-8", "replace")
            self.expect("_")
            dims.append(f"[{dim}]")
        elem = self.read_type()
        stop = 0 if remember_all else 1
        for k in range(len(dims) - 1, stop - 1, -1):
            self.remember(_guard(f"{elem}{''.join(dims[k:])}"))
        return elem, _guard("".join(dims))

    def _read_array_if_present(self, sigil: str) -> str | None:
        saved = self.pos
        cv, _ = self.read_cv_ref()
        if self.peek() != "A":
            self.pos = saved
            return None
        elem, dims = self._read_array_dims_and_elem(remember_all=True)
        if cv and not elem.endswith(cv):
            elem = f"{elem} {cv}"
            self.remember(_guard(f"{elem}{dims}"))
        if sigil:
            return _guard(f"{elem} ({sigil}){dims}")
        return _guard(f"{elem}{dims}")

    def read_type(self) -> str:
        self._enter()
        saved_templates = self.templates
        try:
            ch = self.peek()
            if not ch:
                raise _DemangleError("expected Itanium type")
            if ch in _ITANIUM_BUILTINS:
                self.pos += 1
                return _ITANIUM_BUILTINS[ch]
            if ch == "D":
                if self.consume("Dp"):
                    expanded = self._expand_pack_type()
                    return ", ".join(expanded)
                if self.consume("Dt") or self.consume("DT"):
                    self._skip_until_e()
                    return "decltype(...)"
                if self.consume("DF"):
                    bits = self.read_length()
                    sfx = (
                        "x" if self.consume("x") else ("f" if self.consume("f") else "")
                    )
                    self.consume("_")
                    return f"_Float{bits}{sfx}"
                self.pos += 1
                ext = self.get()
                if ext in _ITANIUM_EXT_BUILTINS:
                    return _ITANIUM_EXT_BUILTINS[ext]
                raise _DemangleError(f"unknown Itanium D{ext} type")
            if ch in ("r", "V", "K"):
                cv, _ = self.read_cv_ref()
                if self.peek() == "A":
                    elem, dims = self._read_array_dims_and_elem(remember_all=True)
                    res = _guard(f"{elem} {cv}{dims}")
                elif self.peek() == "F":
                    res = self._read_function_type(
                        ptr_sigil="", fn_cv=cv, remember_bare=False
                    )
                else:
                    inner = self.read_type()
                    res = _guard(f"{inner} {cv}")
                self.remember(res)
                return res
            if self.consume("P"):
                if self.peek() == "F":
                    res = self._read_function_type(ptr_sigil="*", remember_bare=True)
                elif (arr := self._read_array_if_present("*")) is not None:
                    res = arr
                else:
                    res = _wrap_declarator(self.read_type(), "*")
                self.remember(res)
                return res
            if self.consume("R"):
                if self.peek() == "F":
                    res = self._read_function_type(ptr_sigil="&", remember_bare=True)
                elif (arr := self._read_array_if_present("&")) is not None:
                    res = arr
                else:
                    res = _wrap_declarator(self.read_type(), "&")
                self.remember(res)
                return res
            if self.consume("O"):
                if self.peek() == "F":
                    res = self._read_function_type(ptr_sigil="&&", remember_bare=True)
                elif (arr := self._read_array_if_present("&&")) is not None:
                    res = arr
                else:
                    res = _wrap_declarator(self.read_type(), "&&")
                self.remember(res)
                return res
            if ch == "A":
                elem, dims = self._read_array_dims_and_elem(remember_all=False)
                res = _guard(f"{elem}{dims}")
                self.remember(res)
                return res
            if ch == "F":
                res = self._read_function_type(ptr_sigil="")
                self.remember(res)
                return res
            if self.consume("M"):
                cls = self.read_type()
                saved_m = self.pos
                fn_cv, _ = self.read_cv_ref()
                if self.peek() == "F":
                    res = self._read_function_type(
                        ptr_sigil=f"{cls}::*",
                        fn_cv=fn_cv,
                        remember_bare=True,
                    )
                else:
                    self.pos = saved_m
                    mem = self.read_type()
                    res = _guard(f"{mem} {cls}::*")
                self.remember(res)
                return res
            if ch == "T":
                tp, tp_entry = self.read_template_param()
                self.remember(tp_entry)
                if not self.stop_tparam_targs and self.peek() == "I":
                    saved_stop = self.stop_tparam_targs
                    self.stop_tparam_targs = False
                    try:
                        entries = self.read_template_args()
                    finally:
                        self.stop_tparam_targs = saved_stop
                    tp = _guard(f"{tp}{self._format_targs(entries)}")
                    self.remember(tp)
                return tp
            if ch == "S" and self.peek(1) != "t":
                sub = self.read_substitution()
                if self.peek() == "I":
                    entries = self.read_template_args()
                    sub = _guard(f"{sub}{self._format_targs(entries)}")
                    self.remember(sub)
                return sub
            name, _, _ = self.read_name(bind_templates=False)
            self.remember(name)
            return name
        finally:
            self.templates = saved_templates
            self._leave()

    def _read_function_type(
        self,
        *,
        ptr_sigil: str,
        fn_cv: str = "",
        remember_bare: bool = False,
    ) -> str:
        self.expect("F")
        self.consume("Y")  # extern "C"
        items: list[str] = []
        total = 0
        ref = ""
        while not self.consume("E"):
            if self.peek() in ("R", "O") and self.peek(1) == "E":
                ref = "&" if self.get() == "R" else "&&"
                self.expect("E")
                break
            if self.consume("Dp"):
                for item in self._expand_pack_type():
                    total += len(item) + 2
                    if total > _MAX_OUTPUT:
                        raise _DemangleError("Itanium function type exceeds limit")
                    items.append(item)
            else:
                item = self.read_type()
                total += len(item) + 2
                if total > _MAX_OUTPUT:
                    raise _DemangleError("Itanium function type exceeds limit")
                items.append(item)
        if not items:
            raise _DemangleError("empty Itanium function type")
        ret = items[0]
        params = [] if items[1:] == ["void"] else items[1:]
        quals = " ".join(q for q in (fn_cv, ref) if q)
        suffix = f" {quals}" if quals else ""
        if remember_bare:
            self.remember(_guard(f"{ret} ({', '.join(params)}){suffix}"))
        decl = f"({ptr_sigil})" if ptr_sigil else ""
        return _guard(f"{ret} {decl}({', '.join(params)}){suffix}".replace("  ", " "))


def _demangle_itanium_core(core: str) -> tuple[str, str]:
    body = core[3:] if core.startswith("__Z") else core[2:]
    raw_bytes = body.encode("utf-8")
    parser = _ItaniumParser(raw_bytes)
    qualified, signature = parser.parse_encoding()
    if parser.pos != len(raw_bytes):
        raise _DemangleError("trailing unparsed Itanium characters")
    return qualified, signature


def _demangle_itanium(raw: str) -> SymbolDisplay:
    core = raw
    at_suffix = ""
    if "@" in core:
        idx = core.find("@")
        core, at_suffix = core[:idx], core[idx:]
    clone_suffix = ""
    if match := _CLONE_SUFFIX.search(core):
        clone_suffix = f" [clone {match.group(1)}]"
        core = core[: match.start()]
    qualified, signature = _demangle_itanium_core(core)
    tail = f"{clone_suffix}{at_suffix}"
    return SymbolDisplay(
        raw=raw,
        qualified=_guard(qualified + tail),
        signature=_guard(signature + tail),
    )


# ---------------------------------------------------------------------------
# Public cached entry points
# ---------------------------------------------------------------------------


@lru_cache(maxsize=262144)
def describe_symbol(symbol: str) -> SymbolDisplay:
    """Return raw, concise qualified and signature spellings for one symbol."""
    if not symbol:
        return SymbolDisplay("", "", "")
    if len(symbol) > _MAX_INPUT:
        return SymbolDisplay(raw=symbol, qualified=symbol, signature=symbol)
    try:
        if symbol.startswith("?") or symbol.startswith("#?"):
            return _demangle_msvc(symbol)
        if symbol.startswith("#") and _ARM64EC_C_IDENT.match(symbol):
            clean = symbol[1:]
            return SymbolDisplay(raw=symbol, qualified=clean, signature=clean)
        if symbol.startswith(("_Z", "__Z")):
            return _demangle_itanium(symbol)
    except (_DemangleError, IndexError, ValueError, RecursionError):
        pass
    return SymbolDisplay(raw=symbol, qualified=symbol, signature=symbol)


def demangle_symbol(symbol: str, mode: SymbolMode = "qualified") -> str:
    """Format a symbol in ``qualified`` (default), ``signature`` or ``raw`` mode."""
    if mode == "raw" or not symbol:
        if mode not in SYMBOL_MODES:
            raise ValueError(f"unknown symbol display mode: {mode!r}")
        return symbol
    return describe_symbol(symbol).get(mode)
