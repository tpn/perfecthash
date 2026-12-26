#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Find seeds for a fixed-size CHM01 WASM table of distinct unsigned 32-bit keys.

For compact MultiplyShiftRX inputs, first try a modular inverse that maps each
key to its own bucket. Otherwise, score single legs by colliding pairs and test
only the shortlisted pairs of legs for acyclicity. For K1 and K2 candidates,
this takes K1 + K2 histogram passes before the pairwise graph checks.

The optional C accelerator compiles in a temporary directory on POSIX systems.
Without a working compiler the same search runs in Python.
"""

from __future__ import annotations

import argparse
import ctypes
import heapq
import itertools
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

HASH_IDS: dict[str, int] = {
    "MultiplyShiftR": 1,
    "MultiplyShiftRX": 2,
    "Mulshrolate2RX": 3,
    "Mulshrolate4RX": 4,
    "XorShiftMultiplyRX": 5,
    "MultiplyXorShiftMultiplyRX": 6,
}

LAYOUT_FLAGS: dict[str, int] = {
    "classic": 0,
    "bipartite": 1,
    "fastrange": 3,
    "fastrange_skew": 11,
    "fastrange-skew": 11,  # Accept the original CLI spelling.
}

Leg = tuple[int, int, int]  # multiplier, rotate or shift, post-multiplier

_C_SIEVE_SOURCE = r"""
/*++

    Optional accelerator for the offline CHM01 seed sieve.

--*/

#include <stdint.h>
#include <string.h>

#define _In_
#define _In_reads_(Count)
#define _Inout_
#define _Out_writes_(Count)

static uint32_t
LegVertex(
    _In_ uint32_t Key,
    _In_ uint32_t HashId,
    _In_ uint32_t Flags,
    _In_ uint32_t Seed,
    _In_ uint32_t Rotate,
    _In_ uint32_t PostSeed,
    _In_ uint32_t Shift,
    _In_ uint32_t Bank
    )
{
    uint32_t Value;

    Value = Key * Seed;
    if (HashId == 1 && !(Flags & 2)) {
        return (Value >> Rotate) & (Bank - 1);
    }
    if (HashId == 1 || HashId == 3 || HashId == 4) {
        Value = (Value >> Rotate) | (Value << ((32 - Rotate) & 31));
        if (HashId == 4) {
            Value *= PostSeed;
        }
    } else if (HashId == 5) {
        Value = (Key ^ (Key >> Rotate)) * Seed;
    } else if (HashId == 6) {
        Value = (Value ^ (Value >> Rotate)) * PostSeed;
    }
    if (Flags & 2) {
        return (uint32_t)(((uint64_t)Value * Bank) >> 32);
    }
    return Value >> Shift;
}

uint64_t
LegC2(
    _In_reads_(Count) const uint32_t *Keys,
    _In_ uint32_t Count,
    _In_ uint32_t HashId,
    _In_ uint32_t Flags,
    _In_ uint32_t Seed,
    _In_ uint32_t Rotate,
    _In_ uint32_t PostSeed,
    _In_ uint32_t Shift,
    _In_ uint32_t Bank,
    _Out_writes_(Bank) uint32_t *Counts
    )
{
    uint32_t Index;
    uint32_t Vertex;
    uint64_t Pairs;

    memset(Counts, 0, Bank * sizeof(*Counts));
    Pairs = 0;
    for (Index = 0; Index < Count; Index++) {
        Vertex = LegVertex(Keys[Index], HashId, Flags, Seed, Rotate,
                           PostSeed, Shift, Bank);
        Pairs += Counts[Vertex]++;
    }
    return Pairs;
}

static uint32_t
FindRoot(
    _Inout_ uint32_t *Parent,
    _In_ uint32_t Vertex
    )
{
    while (Parent[Vertex] != Vertex) {
        Parent[Vertex] = Parent[Parent[Vertex]];
        Vertex = Parent[Vertex];
    }
    return Vertex;
}

int
IsAcyclic(
    _In_reads_(Count) const uint32_t *Keys,
    _In_ uint32_t Count,
    _In_ uint32_t HashId,
    _In_ uint32_t Flags,
    _In_ uint32_t Seed1,
    _In_ uint32_t Seed2,
    _In_ uint32_t Rotate1,
    _In_ uint32_t Rotate2,
    _In_ uint32_t Seed4,
    _In_ uint32_t Seed5,
    _In_ uint32_t Shift,
    _In_ uint32_t Bank1,
    _In_ uint32_t Bank2,
    _Out_writes_(Bank1 + Bank2) uint32_t *Parent
    )
{
    uint32_t Index;
    uint32_t Offset;
    uint32_t Root1;
    uint32_t Root2;

    for (Index = 0; Index < Bank1 + Bank2; Index++) {
        Parent[Index] = Index;
    }
    Offset = Bank2 ? Bank1 : 0;
    for (Index = 0; Index < Count; Index++) {
        Root1 = LegVertex(Keys[Index], HashId, Flags, Seed1, Rotate1,
                          Seed4, Shift, Bank1);
        Root2 = LegVertex(Keys[Index], HashId, Flags, Seed2, Rotate2,
                          Seed5, Shift, Bank2 ? Bank2 : Bank1);
        Root1 = FindRoot(Parent, Root1);
        Root2 = FindRoot(Parent, Offset + Root2);
        if (Root1 == Root2) {
            return 0;
        }
        Parent[Root1] = Root2;
    }
    return 1;
}
"""


def _load_accelerator() -> ctypes.CDLL | None:
    """Load a private temporary library on systems that can unlink it while mapped."""
    if os.name != "posix":
        return None
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        return None
    try:
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / "sieve.c"
            so = Path(directory) / "sieve.so"
            src.write_text(_C_SIEVE_SOURCE, encoding="utf-8")
            shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            subprocess.run(
                [cc, "-O3", shared, "-fPIC", str(src), "-o", str(so)],
                check=True,
                capture_output=True,
            )
            lib = ctypes.CDLL(str(so))
            u32 = ctypes.c_uint32
            ptr = ctypes.POINTER(u32)
            lib.LegC2.argtypes = [ptr, *([u32] * 8), ptr]
            lib.LegC2.restype = ctypes.c_uint64
            lib.IsAcyclic.argtypes = [ptr, *([u32] * 12), ptr]
            lib.IsAcyclic.restype = ctypes.c_int
            return lib
    except (OSError, subprocess.CalledProcessError, AttributeError):
        return None


@dataclass(frozen=True)
class SieveResult:
    method: str
    hash_function: str
    layout: str
    flags: int
    number_of_keys: int
    bank1_elements: int
    bank2_elements: int
    seeds: tuple[int, int, int, int, int]

    def format_hex_list(self) -> str:
        return "[" + ", ".join(f"0x{s:08x}" for s in self.seeds) + "]"

    def format_cli_seeds(self) -> str:
        count = (
            5
            if self.hash_function in {"Mulshrolate4RX", "MultiplyXorShiftMultiplyRX"}
            else 3
        )
        words = list(self.seeds[:count])
        if self.hash_function == "MultiplyShiftR":
            # GraphApplyUserSeeds skips zero bytes. Pin a zero shift with
            # a nonzero byte that GraphApplySeedMasks maps to zero.
            for offset in (0, 8):
                if not (words[2] >> offset) & 31:
                    words[2] |= 0x20 << offset
        return "--Seeds=" + ",".join(f"0x{s:08X}" for s in words)

    def format_cli_layout(self) -> str:
        if self.flags & 2:
            # The sizes already include WASM alignment and any first-bank skew.
            return (
                "--UseFastRange --DisableCacheSkew "
                f"--FastRangeBank1Elements={self.bank1_elements} "
                f"--FastRangeBank2Elements={self.bank2_elements}"
            )
        prefix = "--Bipartite " if self.flags & 1 else ""
        return f"{prefix}--TableElements={self.bank1_elements + self.bank2_elements}"


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _next_pow2(val: int) -> int:
    if val <= 1:
        return 1
    return 1 << (val - 1).bit_length()


def compute_banks(number_of_keys: int, layout: str) -> tuple[int, int, int]:
    """Return (Bank1Elements, Bank2Elements, HashShift) matching Chm01 / WASM."""
    flags = LAYOUT_FLAGS[layout]
    if flags & 2:
        assigned16 = number_of_keys <= 65536
        half = max(16, _align_up(number_of_keys + (number_of_keys + 19) // 20 + 8, 16))
        if assigned16:
            half = _align_up(half, 32)
        b1, b2 = half, half
        if flags & 8:
            page = 2048 if assigned16 else 1024
            target = 1056 if assigned16 else 528
            if b1 > 8 * page:
                b1 += (target - b1) & (page - 1)
        return b1, b2, 0
    edges = 8 if number_of_keys < 8 else _next_pow2(number_of_keys)
    vertices = edges << 1
    if flags & 1:
        half = vertices >> 1
        shift = 32 - (half.bit_length() - 1)
        return half, half, shift
    shift = 32 - (vertices.bit_length() - 1)
    return vertices, 0, shift


def _rotr32(x: int, r: int) -> int:
    x &= 0xFFFFFFFF
    r &= 31
    if r == 0:
        return x
    return ((x >> r) | ((x << (32 - r)) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _leg_vertex_py(
    k: int,
    hash_id: int,
    fast_range: bool,
    s: int,
    r: int,
    sp: int,
    shift: int,
    bank: int,
) -> int:
    value = (k * s) & 0xFFFFFFFF
    if hash_id == 1 and not fast_range:
        return (value >> r) & (bank - 1)
    if hash_id in (1, 3, 4):
        value = _rotr32(value, r)
        if hash_id == 4:
            value = (value * sp) & 0xFFFFFFFF
    elif hash_id == 5:
        value = ((k ^ (k >> r)) * s) & 0xFFFFFFFF
    elif hash_id == 6:
        value = ((value ^ (value >> r)) * sp) & 0xFFFFFFFF
    return (value * bank) >> 32 if fast_range else value >> shift


def is_acyclic_py(
    keys: tuple[int, ...],
    hash_id: int,
    flags: int,
    s1: int,
    s2: int,
    r1: int,
    r2: int,
    s4: int,
    s5: int,
    shift: int,
    b1: int,
    b2: int,
) -> bool:
    fast_range = (flags & 2) != 0
    bipartite = (flags & 1) != 0 or fast_range
    v_total = (b1 + b2) if bipartite else b1
    off2 = b1 if bipartite else 0
    bank2 = b2 if bipartite else b1
    parent = list(range(v_total))
    for k in keys:
        v1 = _leg_vertex_py(k, hash_id, fast_range, s1, r1, s4, shift, b1)
        v2 = off2 + _leg_vertex_py(k, hash_id, fast_range, s2, r2, s5, shift, bank2)
        if not bipartite and v1 == v2:
            return False
        root1 = v1
        while parent[root1] != root1:
            parent[root1] = parent[parent[root1]]
            root1 = parent[root1]
        root2 = v2
        while parent[root2] != root2:
            parent[root2] = parent[parent[root2]]
            root2 = parent[root2]
        if root1 == root2:
            return False
        parent[root1] = root2
    return True


def pack_seed3(hash_id: int, fast_range: bool, shift: int, r1: int, r2: int) -> int:
    if hash_id == 1:
        return ((r2 & 31) << 8) | (r1 & 31)
    b1 = 0 if fast_range else (shift & 31)
    if hash_id == 2:
        return b1
    return ((r2 & 31) << 16) | ((r1 & 31) << 8) | b1


def try_analytic_farey_msrx(
    keys: tuple[int, ...],
    layout: str,
) -> SieveResult | None:
    """Derive two multipliers in constant time after a linear span and GCD scan."""
    flags = LAYOUT_FLAGS[layout]
    n = len(keys)
    if not (flags & 1) or n < 2:
        return None
    span = max(keys) - min(keys)
    g = 0
    for key in keys:
        g = math.gcd(g, key - keys[0])
    if not g:
        return None

    # For delta = g*t, multiplying by (odd_part(g)*q)^-1 gives
    # (power_of_two*t + j*2^32)/q. An odd q > span/g forces j != 0 mod q.
    # Leave room for power_of_two*t so the circular distance between products
    # is at least one bucket width, even for the smaller bank.
    odd_part = g // (g & -g)
    b1, b2, shift = compute_banks(n, layout)
    bank = min(b1, b2)
    margin = (bank * (span // odd_part) + 0xFFFFFFFF) >> 32
    q = bank - margin
    if q % 2 == 0:
        q -= 1
    if q - 2 <= span // g:
        return None

    s1 = pow(odd_part * q, -1, 1 << 32)
    s2 = pow(odd_part * (q - 2), -1, 1 << 32)
    if not is_acyclic_py(keys, 2, flags, s1, s2, 0, 0, 0, 0, shift, b1, b2):
        return None
    return SieveResult(
        method="analytic-farey-inverse",
        hash_function="MultiplyShiftRX",
        layout=layout.replace("-", "_"),
        flags=flags,
        number_of_keys=n,
        bank1_elements=b1,
        bank2_elements=b2,
        seeds=(s1, s2, shift, 0, 0),
    )


def sieve_seeds(
    keys: tuple[int, ...],
    hash_function: str = "Mulshrolate4RX",
    layout: str = "fastrange",
    leg_candidates: int = 20000,
    top_legs: int = 150,
    rng_seed: int = 20261225,
) -> SieveResult | None:
    """Find an acyclic seed tuple via Farey inversion or a single-leg c2 sieve."""
    hash_id = HASH_IDS[hash_function]
    flags = LAYOUT_FLAGS[layout]
    n = len(keys)
    if not 1 <= n <= 1 << 26:
        raise ValueError("CHM01 WASM requires 1 to 2^26 keys")
    if any(k < 0 or k > 0xFFFFFFFF for k in keys) or len(set(keys)) != n:
        raise ValueError("Expected distinct unsigned 32-bit keys")
    if not flags and 0 in keys:
        raise ValueError("Key zero always gives a self-loop in Classic")
    if leg_candidates < 1 or top_legs < 1:
        raise ValueError("Candidate and retained leg counts must be positive")

    if hash_id == 2:
        analytic = try_analytic_farey_msrx(keys, layout)
        if analytic is not None:
            return analytic

    fast_range = bool(flags & 2)
    b1, b2, shift = compute_banks(n, layout)
    lib = _load_accelerator() if n >= 256 else None
    if lib is not None:
        c_keys = (ctypes.c_uint32 * n)(*keys)
        c_counts = (ctypes.c_uint32 * max(b1, b2))()
        c_parent = (ctypes.c_uint32 * (b1 + b2))()

    rng = random.Random(rng_seed)

    def draw_leg(idx: int) -> Leg:
        s = rng.getrandbits(32) | 1
        if not b2 and hash_id == 2 and idx % 2 == 0:
            # Two odd Classic multipliers force a self-loop for key 0x80000000.
            s = (s | 2) & ~1
        if hash_id == 1 and not fast_range:
            r = rng.randint(0, shift)
        elif hash_id == 2:
            r = shift
        else:
            r = rng.randint(1, 31)
        sp = (rng.getrandbits(32) | 1) if hash_id in (4, 6) else 0
        return s, r, sp

    def score(leg: Leg, bank: int) -> int:
        if lib is not None:
            return int(
                lib.LegC2(c_keys, n, hash_id, flags, *leg, shift, bank, c_counts)
            )
        counts = [0] * bank
        pairs = 0
        for key in keys:
            vertex = _leg_vertex_py(key, hash_id, fast_range, *leg, shift, bank)
            # Each earlier key in the bucket makes one new colliding pair.
            pairs += counts[vertex]
            counts[vertex] += 1
        return pairs

    def shortlist(bank: int, draws: range) -> list[Leg]:
        # Keep draw order on ties in both implementations.
        return heapq.nsmallest(
            top_legs,
            (draw_leg(i) for i in draws),
            key=lambda leg: score(leg, bank),
        )

    draws = range(leg_candidates)
    if not b2 and hash_id == 2 and 0x80000000 in keys:
        # This key requires opposite parities. Ranking the two together
        # can eliminate every even multiplier before the graph check.
        first = shortlist(b1, draws[::2])
        second = shortlist(b1, draws[1::2])
    else:
        first = shortlist(b1, draws)
        second = shortlist(b2, draws) if b2 and b1 != b2 else first

    # Swapping legs in a shared pool preserves acyclicity.
    pairs = (
        itertools.combinations(first, 2)
        if second is first
        else itertools.product(first, second)
    )
    for (s1, r1, s4), (s2, r2, s5) in pairs:
        args = (hash_id, flags, s1, s2, r1, r2, s4, s5, shift, b1, b2)
        if lib is not None:
            solved = bool(lib.IsAcyclic(c_keys, n, *args, c_parent))
        else:
            solved = is_acyclic_py(keys, *args)
        if solved:
            return SieveResult(
                method="decoupled-1leg-c2-sieve",
                hash_function=hash_function,
                layout=layout.replace("-", "_"),
                flags=flags,
                number_of_keys=n,
                bank1_elements=b1,
                bank2_elements=b2,
                seeds=(s1, s2, pack_seed3(hash_id, fast_range, shift, r1, r2), s4, s5),
            )
    return None


def load_u32_keys(path: Path) -> tuple[int, ...]:
    raw = path.read_bytes()
    if len(raw) == 0 or (len(raw) % 4) != 0:
        raise ValueError(f"Expected non-empty 4-byte aligned u32 .keys file: {path}")
    return struct.unpack(f"<{len(raw) // 4}I", raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "keys_file", type=Path, help="Path to 32-bit binary .keys file."
    )
    parser.add_argument(
        "--hash-function",
        choices=tuple(HASH_IDS),
        default="Mulshrolate4RX",
    )
    parser.add_argument(
        "--layout",
        choices=tuple(LAYOUT_FLAGS),
        default="fastrange",
    )
    parser.add_argument("--leg-candidates", type=int, default=20000)
    parser.add_argument(
        "--top-legs",
        type=int,
        default=150,
        help="Legs retained per pool (a shared pool needs at least two)",
    )
    parser.add_argument("--rng-seed", type=int, default=20261225)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        keys = load_u32_keys(args.keys_file)
        res = sieve_seeds(
            keys,
            hash_function=args.hash_function,
            layout=args.layout,
            leg_candidates=args.leg_candidates,
            top_legs=args.top_legs,
            rng_seed=args.rng_seed,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if res is None:
        print(
            f"No acyclic seed found for {args.keys_file.name} "
            f"({args.hash_function}, {args.layout}) within "
            f"leg_candidates={args.leg_candidates}, top_legs={args.top_legs}.",
            file=sys.stderr,
        )
        return 1
    if args.json:
        print(json.dumps(asdict(res), indent=2))
    else:
        print(f"Method : {res.method}")
        print(
            f"Layout : {res.layout} "
            f"(flags={res.flags}, B1={res.bank1_elements}, B2={res.bank2_elements})"
        )
        print(f"Hash   : {res.hash_function}")
        print(f"Seeds  : {res.format_hex_list()}")
        print(f"CLI    : {res.format_cli_layout()} {res.format_cli_seeds()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
