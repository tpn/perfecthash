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

_MAX_DEPTH = 64
_MAX_OUTPUT = 8192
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
    __slots__ = ("ctx", "depth", "pos", "text")

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.depth = 0
        self.ctx = _MsvcContext()

    def _enter(self) -> None:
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
        name = self.text[self.pos : end]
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
        # Optional extended pointer modifiers before the A..Z CV code.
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

    def read_template_instantiation(self, *, remember_in_outer: bool) -> str:
        self._enter()
        saved = self.ctx
        self.ctx = _MsvcContext()
        try:
            if self.consume("?"):
                base, _ = self.read_unqualified_name(is_root=False)
            else:
                base = self.read_source_name(remember=True)
            args = self.read_template_args()
            rendered = _guard(f"{base}<{', '.join(args)}>")
        finally:
            self.ctx = saved
            self._leave()
        if remember_in_outer:
            self.ctx.remember_name(rendered)
        return rendered

    def read_template_args(self) -> list[str]:
        args: list[str] = []
        while not self.consume("@"):
            if not self.peek():
                raise _DemangleError("unterminated template argument list")
            if self.consume("$$V") or self.consume("$$Z") or self.consume("$S"):
                continue
            if self.consume("$$T"):
                args.append("std::nullptr_t")
                continue
            if self.consume("$$Y"):
                args.append(self.read_qualified_type_name())
                continue
            if self.consume("$0"):
                args.append(str(self.read_number()))
                continue
            if self.consume("$1") or self.consume("$E") or self.consume("$H"):
                if self.peek() == "?":
                    nested_q, _ = self.read_embedded_symbol()
                    args.append(f"&{nested_q}")
                else:
                    args.append(str(self.read_number()))
                continue
            if self.consume("$2"):
                mantissa = self.read_number()
                exponent = self.read_number()
                args.append(f"{mantissa}e{exponent}")
                continue
            if self.consume("?$"):
                args.append(self.read_template_instantiation(remember_in_outer=True))
                continue
            args.append(self.read_type(allow_backref=True, record_backref=False))
        return args

    def read_unqualified_name(self, *, is_root: bool) -> tuple[str, str]:
        """Return (name_or_marker, special_kind)."""
        if self.consume("$"):
            return (
                self.read_template_instantiation(remember_in_outer=not is_root),
                "template",
            )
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
                # String literal: ??_C@_0... Ignore trailing payload.
                self.pos = len(self.text)
                return "`string'", "string"
            if ext == "R":
                return self._read_rtti(), "rtti"
            if ext == "_":
                dext = self.get()
                if dext in ("E", "F"):
                    inner = self._read_name_piece()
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
            if self.consume("?A"):
                pass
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
        ch = self.peek()
        if not ch:
            raise _DemangleError("missing name piece")
        if "0" <= ch <= "9":
            idx = ord(self.get()) - ord("0")
            if idx >= len(self.ctx.names):
                raise _DemangleError("MSVC name backref out of range")
            return self.ctx.names[idx]
        if self.consume("?$"):
            return self.read_template_instantiation(remember_in_outer=True)
        if self.consume("?A0x"):
            self.read_source_name(remember=True)
            return "`anonymous namespace'"
        if self.peek() == "?" and (
            "0" <= self.peek(1) <= "9"
            or "A" <= self.peek(1) <= "P"
            or (self.peek(1) == "?" and self.peek(2) != "$")
        ):
            # Numbered local scope: ?<num>?<embedded_mangled_symbol>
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
        while not self.consume("@"):
            if not self.peek():
                raise _DemangleError("unterminated scope chain")
            scopes.append(self._read_name_piece())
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
            return leaf, leaf

        scopes = self.read_scope_chain()
        if kind == "ctor":
            cls = _strip_template_args(scopes[-1]) if scopes else "ctor"
            leaf = cls
        elif kind == "dtor":
            cls = _strip_template_args(scopes[-1]) if scopes else "dtor"
            leaf = f"~{cls}"

        prefix = "::".join(scopes)
        qualified = _guard(f"{prefix}::{leaf}" if prefix and leaf else (prefix or leaf))

        # Data, vftables, vbtables, RTTI locators or end of string.
        nxt = self.peek()
        if not nxt or nxt in ("6", "7", "8", "9"):
            self._skip_data_tail()
            return qualified, qualified
        if "0" <= nxt <= "5":
            self._skip_variable_encoding()
            return qualified, qualified

        ret_type, params, this_quals = self._read_function_encoding(
            need_return=(kind == "conv")
        )
        if kind == "conv" and ret_type:
            leaf = f"operator {ret_type}"
            qualified = _guard(f"{prefix}::{leaf}" if prefix else leaf)

        suffix = f" {this_quals}" if this_quals else ""
        signature = _guard(f"{qualified}({', '.join(params)}){suffix}")
        return qualified, signature

    def _skip_data_tail(self) -> None:
        self.pos = len(self.text)

    def _skip_variable_encoding(self) -> None:
        self.get()  # storage class 0..5
        self.read_type(allow_backref=True, record_backref=False)
        self.pos = len(self.text)

    def _read_function_encoding(
        self, *, need_return: bool
    ) -> tuple[str, list[str], str]:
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
        self._skip_exception_spec()
        quals = " ".join(q for q in (this_cv, ref_qual) if q)
        return ret_type, params, quals

    def _read_access_and_thunk(self) -> tuple[bool, bool]:
        if self.consume("$"):
            kind = self.get()
            if kind == "B":
                self.read_number()
                self.get()  # flat vcall code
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
        ch = self.get()
        if not ("A" <= ch <= "W"):
            raise _DemangleError(f"unknown MSVC calling convention {ch!r}")

    def _read_param_list(self) -> list[str]:
        if self.consume("X"):
            return []
        params: list[str] = []
        while not self.consume("@"):
            if self.consume("Z"):
                params.append("...")
                break
            if not self.peek():
                raise _DemangleError("unterminated parameter list")
            params.append(self.read_type(allow_backref=True, record_backref=True))
        return params

    def _skip_exception_spec(self) -> None:
        if self.consume("Z"):
            return
        if self.consume("_E"):
            return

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
        if self.consume("$$Q") or self.consume("$$R"):
            return self._read_pointer_like("&&")
        if self.consume("$$A6"):
            return self._read_func_type("")
        if self.consume("$$A8@@"):
            return self._read_func_type("")
        if self.consume("$$C"):
            cv = self.read_cv()
            inner = self.read_type(allow_backref=False, record_backref=False)
            return f"{inner} {cv}".strip() if cv else inner
        if self.consume("$$B"):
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
        if self.peek() == "6":
            self.pos += 1
            return self._read_func_type(sigil)
        if self.peek() == "8":
            self.pos += 1
            return self._read_member_func_ptr(sigil)
        # Member data pointers use Q/R/S/T CV codes after E.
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
        target = self.read_type(allow_backref=False, record_backref=False)
        if pointee_cv:
            target = f"{target} {pointee_cv}"
        return f"{target}{sigil}"

    def _read_array_type(self, ptr_sigil: str, *, elem_cv: str = "") -> str:
        ndim = self.read_number()
        if ndim < 0 or ndim > 32:
            raise _DemangleError("invalid array dimension count")
        dims = "".join(f"[{self.read_number()}]" for _ in range(ndim))
        elem = self.read_type(allow_backref=False, record_backref=False)
        if elem_cv and not elem.endswith(elem_cv):
            elem = f"{elem} {elem_cv}"
        if ptr_sigil:
            return f"{elem} ({ptr_sigil}){dims}"
        return f"{elem}{dims}"

    def _read_func_type(self, ptr_sigil: str) -> str:
        saved_types = self.ctx.types
        self.ctx.types = []
        try:
            self._read_calling_convention()
            ret_cv = self.read_cv() if self.consume("?") else ""
            ret = self.read_type(allow_backref=True, record_backref=False)
            if ret_cv:
                ret = f"{ret} {ret_cv}"
            params = self._read_param_list()
            self._skip_exception_spec()
        finally:
            self.ctx.types = saved_types
        declarator = f"({ptr_sigil})" if ptr_sigil else ""
        return f"{ret} {declarator}({', '.join(params)})".replace("  ", " ")

    def _read_member_func_ptr(self, ptr_sigil: str) -> str:
        cls = self.read_qualified_type_name()
        while self.peek() in ("E", "I", "F"):
            self.pos += 1
        ref_qual = "&" if self.consume("G") else ("&&" if self.consume("H") else "")
        this_cv = self.read_cv()
        saved_types = self.ctx.types
        self.ctx.types = []
        try:
            self._read_calling_convention()
            ret_cv = self.read_cv() if self.consume("?") else ""
            ret = self.read_type(allow_backref=True, record_backref=False)
            if ret_cv:
                ret = f"{ret} {ret_cv}"
            params = self._read_param_list()
            self._skip_exception_spec()
        finally:
            self.ctx.types = saved_types
        quals = " ".join(q for q in (this_cv, ref_qual) if q)
        suffix = f" {quals}" if quals else ""
        sigil = ptr_sigil or "*"
        return f"{ret} ({cls}::{sigil})({', '.join(params)}){suffix}"


def _demangle_msvc(raw: str) -> SymbolDisplay:
    normalized = raw.removeprefix("#").replace("$$h", "")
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
    "n": "std::nullptr_t",
    "s": "char16_t",
    "i": "char32_t",
    "u": "char8_t",
    "h": "_Float16",
    "f": "_Float32",
    "d": "double",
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


class _ItaniumParser:
    __slots__ = ("depth", "pos", "subs", "templates", "text")

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.depth = 0
        self.subs: list[str] = []
        self.templates: list[str] = []

    def _enter(self) -> None:
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise _DemangleError("Itanium recursion limit")

    def _leave(self) -> None:
        self.depth -= 1

    def peek(self, offset: int = 0) -> str:
        idx = self.pos + offset
        return self.text[idx] if idx < len(self.text) else ""

    def get(self) -> str:
        if self.pos >= len(self.text):
            raise _DemangleError("unexpected end of Itanium symbol")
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

    def remember(self, entity: str) -> None:
        if entity:
            self.subs.append(entity)

    def read_length(self) -> int:
        start = self.pos
        while self.pos < len(self.text) and "0" <= self.text[self.pos] <= "9":
            self.pos += 1
        if self.pos == start:
            raise _DemangleError("expected decimal length")
        return int(self.text[start : self.pos])

    def read_source_name(self) -> str:
        length = self.read_length()
        end = self.pos + length
        if end > len(self.text):
            raise _DemangleError("truncated Itanium source name")
        name = self.text[self.pos : end]
        self.pos = end
        if name.startswith("_GLOBAL__N_"):
            return "(anonymous namespace)"
        return name

    def read_abi_tags(self, base: str) -> str:
        while self.consume("B"):
            tag = self.read_source_name()
            base = _guard(f"{base}[abi:{tag}]")
        return base

    def read_substitution(self) -> str:
        self.expect("S")
        ch = self.peek()
        if ch in _ITANIUM_STD_SUBS:
            self.pos += 1
            return _ITANIUM_STD_SUBS[ch]
        if self.consume("_"):
            if not self.subs:
                raise _DemangleError("empty Itanium substitution table")
            return self.subs[0]
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] != "_":
            c = self.text[self.pos]
            if not (("0" <= c <= "9") or ("A" <= c <= "Z")):
                raise _DemangleError("invalid base36 substitution")
            self.pos += 1
        self.expect("_")
        idx = (
            (int(self.text[start : self.pos - 1], 36) + 1)
            if self.pos - 1 > start
            else 0
        )
        if idx >= len(self.subs):
            raise _DemangleError("Itanium substitution out of range")
        return self.subs[idx]

    def read_template_param(self) -> str:
        self.expect("T")
        if self.consume("_"):
            idx = 0
        else:
            idx = self.read_length() + 1
            self.expect("_")
        if idx >= len(self.templates):
            return f"T{idx}"
        return self.templates[idx]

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
            # Special names: vtables, typeinfo, guard variables, thunks.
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
                name, _, _ = self.read_name()
                res = _guard("guard variable for " + name)
                return res, res
            if self.consume("GTt"):
                q, s = self.parse_encoding()
                return _guard(f"transaction clone for {q}"), _guard(
                    f"transaction clone for {s}"
                )
            if self.consume("TH"):
                name, _, _ = self.read_name()
                res = _guard(f"TLS init function for {name}")
                return res, res
            if self.consume("TW"):
                name, _, _ = self.read_name()
                res = _guard(f"TLS wrapper function for {name}")
                return res, res
            if self.consume("GR"):
                name, _, _ = self.read_name()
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
                self._skip_call_offset()
                self._skip_call_offset()
                q, s = self.parse_encoding()
                return _guard(f"covariant thunk to {q}"), _guard(
                    f"covariant thunk to {s}"
                )

            name, quals, has_return_type = self.read_name()
            if self.pos >= len(self.text) or self.peek() == "E":
                return name, name

            types: list[str] = []
            while self.pos < len(self.text) and self.peek() != "E":
                types.append(self.read_type())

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

    def _skip_call_offset(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos] != "_":
            self.pos += 1
        self.expect("_")

    def read_name(self) -> tuple[str, str, bool]:
        self._enter()
        try:
            if self.consume("N"):
                return self._read_nested_name()
            if self.consume("Z"):
                return self._read_local_name()
            return self._read_unscoped_name()
        finally:
            self._leave()

    def _read_unscoped_name(self) -> tuple[str, str, bool]:
        prefix = ""
        if self.consume("St"):
            prefix = "std::"
        if self.peek() == "S" and not prefix:
            base = self.read_substitution()
        else:
            unqual = self.read_unqualified_name(last_class="")
            base = f"{prefix}{unqual}"
        base = self.read_abi_tags(base)
        if self.peek() == "I":
            self.remember(base)
            targs = self.read_template_args()
            self.templates = targs
            full = _guard(f"{base}<{', '.join(targs)}>")
            return full, "", True
        return _guard(base), "", False

    def _read_nested_name(self) -> tuple[str, str, bool]:
        cv, ref = self.read_cv_ref()
        quals = " ".join(q for q in (cv, ref) if q)
        parts: list[str] = []
        is_template_last = False
        is_ctor_dtor_last = False

        if self.peek() == "S":
            sub = self.read_substitution()
            parts.append(sub)
        elif self.peek() == "T":
            tp = self.read_template_param()
            parts.append(tp)
            self.remember(tp)
        elif self.consume("Dt") or self.consume("DT"):
            self._skip_until_e()
            parts.append("decltype(...)")

        while not self.consume("E"):
            if not self.peek():
                raise _DemangleError("unterminated Itanium nested-name")
            if self.peek() == "I":
                if not parts:
                    raise _DemangleError("missing template prefix in nested-name")
                targs = self.read_template_args()
                self.templates = targs
                parts[-1] = _guard(f"{parts[-1]}<{', '.join(targs)}>")
                is_template_last = True
                if self.peek() != "E":
                    self.remember("::".join(parts))
                continue
            if self.consume("M"):
                continue
            last_cls = _strip_template_args(parts[-1]) if parts else ""
            is_ctor_dtor_last = self.text[self.pos : self.pos + 2] in (
                "C1",
                "C2",
                "C3",
                "D0",
                "D1",
                "D2",
            ) or self.text[self.pos : self.pos + 3] in ("CI1", "CI2")
            piece = self.read_unqualified_name(last_class=last_cls)
            piece = self.read_abi_tags(piece)
            parts.append(piece)
            is_template_last = False
            if self.peek() != "E":
                self.remember("::".join(parts))

        return (
            _guard("::".join(parts)),
            quals,
            is_template_last and not is_ctor_dtor_last,
        )

    def _read_local_name(self) -> tuple[str, str, bool]:
        outer_q, _ = self.parse_encoding()
        self.expect("E")
        if self.consume("s"):
            return _guard(f"{outer_q}::string literal"), "", False
        inner, quals, is_tmpl = (
            self.read_name() if self.peek() != "d" else ("default arg", "", False)
        )
        if self.consume("_"):
            while self.pos < len(self.text) and "0" <= self.text[self.pos] <= "9":
                self.pos += 1
        return _guard(f"{outer_q}::{inner}"), quals, is_tmpl

    def read_unqualified_name(self, *, last_class: str) -> str:
        ch = self.peek()
        if "0" <= ch <= "9":
            return self.read_source_name()
        if (
            self.consume("C1")
            or self.consume("C2")
            or self.consume("C3")
            or self.consume("CI1")
            or self.consume("CI2")
        ):
            return last_class or "ctor"
        if self.consume("D0") or self.consume("D1") or self.consume("D2"):
            return f"~{last_class}" if last_class else "~dtor"
        if self.consume("cv"):
            t = self.read_type()
            return f"operator {t}"
        if self.consume("li"):
            return f'operator"" {self.read_source_name()}'
        if self.consume("Ut"):
            num = self._read_opt_digits_underscore()
            return f"{{unnamed type#{num}}}"
        if self.consume("Ul"):
            params: list[str] = []
            while not self.consume("E"):
                params.append(self.read_type())
            if params == ["void"]:
                params = []
            num = self._read_opt_digits_underscore()
            return f"{{lambda({', '.join(params)})#{num}}}"
        two = self.text[self.pos : self.pos + 2]
        if two in _ITANIUM_OPS:
            self.pos += 2
            return _ITANIUM_OPS[two]
        raise _DemangleError(f"unsupported Itanium unqualified name at {two!r}")

    def _read_opt_digits_underscore(self) -> int:
        start = self.pos
        while self.pos < len(self.text) and "0" <= self.text[self.pos] <= "9":
            self.pos += 1
        val = int(self.text[start : self.pos]) + 2 if self.pos > start else 1
        self.expect("_")
        return val

    def read_template_args(self) -> list[str]:
        self.expect("I")
        args: list[str] = []
        while not self.consume("E"):
            if not self.peek():
                raise _DemangleError("unterminated Itanium template-args")
            if self.consume("J"):
                while not self.consume("E"):
                    args.append(self._read_single_template_arg())
            else:
                args.append(self._read_single_template_arg())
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
            sub_end = self.text.find("E", self.pos)
            if sub_end < 0:
                raise _DemangleError("unterminated template symbol literal")
            sym = "_Z" + self.text[self.pos : sub_end]
            self.pos = sub_end + 1
            return _demangle_itanium_core(sym)[0]
        t = self.read_type()
        neg = "-" if self.consume("n") else ""
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] != "E":
            self.pos += 1
        val = self.text[start : self.pos]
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

    def read_type(self) -> str:
        self._enter()
        try:
            ch = self.peek()
            if not ch:
                raise _DemangleError("expected Itanium type")
            if ch in _ITANIUM_BUILTINS:
                self.pos += 1
                return _ITANIUM_BUILTINS[ch]
            if ch == "D":
                if self.consume("Dp"):
                    t = self.read_type()
                    res = f"{t}..."
                    self.remember(res)
                    return res
                if self.consume("Dt") or self.consume("DT"):
                    self._skip_until_e()
                    return "decltype(...)"
                self.pos += 1
                ext = self.get()
                if ext in _ITANIUM_EXT_BUILTINS:
                    return _ITANIUM_EXT_BUILTINS[ext]
                raise _DemangleError(f"unknown Itanium D{ext} type")
            if ch in ("r", "V", "K"):
                cv, _ = self.read_cv_ref()
                inner = self.read_type()
                res = _guard(f"{inner} {cv}")
                self.remember(res)
                return res
            if self.consume("P"):
                if self.peek() == "F":
                    res = self._read_function_type(ptr_sigil="*", remember_bare=True)
                else:
                    res = _guard(f"{self.read_type()}*")
                self.remember(res)
                return res
            if self.consume("R"):
                res = _guard(f"{self.read_type()}&")
                self.remember(res)
                return res
            if self.consume("O"):
                res = _guard(f"{self.read_type()}&&")
                self.remember(res)
                return res
            if self.consume("A"):
                dim_start = self.pos
                while self.pos < len(self.text) and self.text[self.pos] != "_":
                    self.pos += 1
                dim = self.text[dim_start : self.pos]
                self.expect("_")
                elem = self.read_type()
                res = _guard(f"{elem}[{dim}]")
                self.remember(res)
                return res
            if self.peek() == "F":
                res = self._read_function_type(ptr_sigil="")
                self.remember(res)
                return res
            if self.consume("M"):
                cls = self.read_type()
                if self.peek() == "F":
                    res = self._read_function_type(ptr_sigil=f"{cls}::*")
                else:
                    mem = self.read_type()
                    res = _guard(f"{mem} {cls}::*")
                self.remember(res)
                return res
            if ch == "T":
                tp = self.read_template_param()
                self.remember(tp)
                if self.peek() == "I":
                    targs = self.read_template_args()
                    tp = _guard(f"{tp}<{', '.join(targs)}>")
                    self.remember(tp)
                return tp
            if ch == "S" and self.peek(1) != "t":
                sub = self.read_substitution()
                if self.peek() == "I":
                    targs = self.read_template_args()
                    sub = _guard(f"{sub}<{', '.join(targs)}>")
                    self.remember(sub)
                return sub
            name, _, _ = self.read_name()
            self.remember(name)
            return name
        finally:
            self._leave()

    def _read_function_type(
        self, *, ptr_sigil: str, remember_bare: bool = False
    ) -> str:
        self.expect("F")
        self.consume("Y")  # extern "C"
        items: list[str] = []
        cv = ""
        ref = ""
        while not self.consume("E"):
            if self.peek() in ("R", "O") and self.peek(1) == "E":
                ref = "&" if self.get() == "R" else "&&"
                self.expect("E")
                break
            items.append(self.read_type())
        if not items:
            raise _DemangleError("empty Itanium function type")
        ret = items[0]
        params = [] if items[1:] == ["void"] else items[1:]
        quals = " ".join(q for q in (cv, ref) if q)
        suffix = f" {quals}" if quals else ""
        if remember_bare:
            self.remember(_guard(f"{ret} ({', '.join(params)}){suffix}"))
        decl = f"({ptr_sigil})" if ptr_sigil else ""
        return _guard(f"{ret} {decl}({', '.join(params)}){suffix}".replace("  ", " "))


def _demangle_itanium_core(core: str) -> tuple[str, str]:
    body = core[3:] if core.startswith("__Z") else core[2:]
    parser = _ItaniumParser(body)
    qualified, signature = parser.parse_encoding()
    if parser.pos != len(body):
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


@lru_cache(maxsize=65536)
def describe_symbol(symbol: str) -> SymbolDisplay:
    """Return raw, concise qualified and signature spellings for one symbol."""
    if not symbol:
        return SymbolDisplay("", "", "")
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
