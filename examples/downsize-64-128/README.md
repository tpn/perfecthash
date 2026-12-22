# Checked lookup of wide keys

A perfect hash gives each member a distinct slot. A nonmember can still
produce a member's slot. The examples return a build row only after checking
the original key. The CPU executable compares projected CHM with CompactPilot.
The optional controls use Abseil with XXH3 and a cuCollections set with a
fingerprint and row ID. Both controls compare all 128 bits.

## Using the SDK

Represent a key as two numeric words in `PH_KEY128{Low, High}` order. Decode
network-order bytes before assigning the words. `PhDownsizeKeys128` selects
an injective projection for one set. The low word contributes the least
significant extracted bits. The two candidate masks are the varying bits and
the highest differing bits of sorted neighbors, with gaps closed within each
limb when space permits. Each mask preserves the order of every adjacent
pair. An explicit low window and at most four seeded folds are tried when
those masks exceed the budget. Each of these alternatives must pass an
independent sort and collision check. The 32-bit fold search stops at
262,144 keys. No such cutoff applies to the structured cases.

`PhOnlineJitCreateTable128` uses a 32-bit projection with a bipartite CHM
graph so a projected zero is legal. If the constructor returns
`PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED`, try
`PhOnlineJitCreateTable128Ex` with `PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT`
for 64 bits. CHM accepts at most 2,000,000,000 keys. Duplicate inputs
are errors. Compile the resulting table
normally. RawDog runs on the projected word. The wrapper owns both original
words per slot and checks them in `PhOnlineJitFind128` and
`PhOnlineJitFind128Batch`. Check the return status before using the output.
A successful miss yields `UINT32_MAX`. Release with `PhOnlineJitReleaseTable`.
The inner index API and generated code take projected words.

For device keys, provide a host plan and the original device array to
`PhOnlineJitCreateTableFromDeviceKeys128Ex`. The builder validates the plan
against the device set. A projected collision returns the duplicate status.
Use `device_view128::make` with the borrowed snapshot and call `find128` on
the device. Order the final release after all uses. See [gpu.cu](gpu.cu).

For an existing 64-bit table, supply a slot-ordered array of the original
keys to `PhOnlineJitFind64`. Legacy fitting masks are unchanged. The loader
tries dropping constant ones and then selecting critical positions only if
the old mask exceeds 32 bits. A spare bit can keep a nonzero minimum
from becoming zero. The loader skips that guard if it would produce
`0x80000000`, which maps to the same vertex on both legs with odd
multipliers and equal shifts. A new projection of nonzero keys that
includes zero selects a bipartite graph for multiplicative CHM with And
masking. The CLI rejects the retired Modulus mask before loading keys.
Direct table creation returns `PH_E_INVALID_MASK_FUNCTION_ID` before
graph preparation, even for keys the caller already projected. Literal
zero still requires a bipartite graph or FastRange.

An odd multiplier permutes all 32-bit words with a given number of
trailing zeros. For example, multiplying `0x40000000` and `0xc0000000`
by an odd value can only preserve or exchange the pair. With identical
shifts the two edges always loop or coincide on an ordinary graph.
When a new projection contains a complete such class, CHM uses separate
vertex ranges for pinned cycles, including odd multipliers with equal
shifts in MultiplyShiftR. A nonzero seed byte pins the corresponding
five-bit count, so even `0x20` pins a shift of zero before RX clamping. Fully
pinned legs are also checked for individual self-loops at the largest
reachable And graph after resolving the cached size and resize policy.
For Mulshrolate4RX, an odd multiplier leaves both zero and `0x80000000`
unchanged. The planner checks the high bit before a free initial factor
and after a fixed rotation before a free final factor. This applies only
when the search budget guarantees normalized draws. Starting at attempt
68, periodic raw draws can change the parity and break the loop.
If a pinned self-loop at the starting size can disappear after growth,
the ordinary graph keeps both legs at full width and defaults to 4,096
attempts per size. Explicit attempt and resize settings still apply.
Other cycles can still exhaust a constrained search. Use
`PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE` to select split ranges explicitly.

For best-graph scoring, `--KeysSubset` takes 32-bit table keys. Apply the
table's mask to extract those bits from the original 64-bit keys first.
Keep using the original keys for membership verification.

## Reproduce

Use an installed Release SDK with RawDog enabled. The standalone CMake
project builds the CPU driver by default. For both controls, install CUDA,
a CUDA-enabled SDK, Abseil and xxHash development headers and supply a
cuCollections checkout. The `native` architecture selector needs CMake
3.24 or newer. On CMake 3.20–3.23 use an explicit architecture such as
`-DCMAKE_CUDA_ARCHITECTURES=90` for Hopper. Use a matching
SDK and toolkit architecture and CUDA major version. The toolkit minor
version must be at least the one used to build the SDK. With Python 3.7
or newer, CTest also exercises the projection exhaustion path.

```sh
cmake -S examples/downsize-64-128 -B build/wide -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$PWD/install" -DWIDE_KEYS_ABSL=ON \
    -DWIDE_KEYS_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native \
    -DCUCO_ROOT="$HOME/src/cucollections"
cmake --build build/wide
ctest --test-dir build/wide --output-on-failure
build/wide/wide-cpu > cpu.csv
build/wide/wide-gpu > gpu.csv
```

If cuCollections requires a newer CCCL than the CUDA toolkit provides,
pass `-DCCCL_ROOT=/path/to/cccl` at configure time. Use the checkout root
containing `cub`, `thrust` and `libcudacxx`.

With a multi-configuration generator such as Visual Studio, omit
`-DCMAKE_BUILD_TYPE=Release` and select the configuration at build and
test time. For shared Abseil builds on Windows, add the directory with
the Abseil DLLs to `PATH` before running CTest or either executable.
For example, in a Windows developer command prompt run

```bat
cmake --build build/wide --config Release
ctest --test-dir build/wide -C Release --output-on-failure
build\wide\Release\wide-cpu.exe > cpu.csv
build\wide\Release\wide-gpu.exe > gpu.csv
```

The optional first argument is a binary file of distinct native
`PH_KEY128` records with bit 127 clear, for example zero-padded ASCII symbols
of at most 16 bytes on a little-endian host. If a CPU index exceeds its
key or graph capacity or a CPU or GPU projection exhausts its search, the driver reports
the skipped index on standard error and continues with the remaining
methods. The driver generates 32,768
keys for each synthetic case, including IPv6 host identifiers, UUID-shaped
inputs, and the same 15 counter bits spread over different numbers of runs.
Each pass uses at least 65,536 queries with one in four missing. Each
constructor first runs on 4,096 keys to warm up. The driver checks every
returned row against an independently constructed oracle.

`build_ns` includes the projection, solve, JIT compilation where applicable
and payload setup. Inputs are resident, with a host copy for projection
planning. Context creation and input transfers are excluded. `plan_ns` is
the projection component, timed separately after all CPU methods for an
input have released their tables. Do not add it to build time. A zero
denotes no separate measurement. `pass_ns` is the median of 11 warm
passes on CPU or 11 groups of 100 CUDA passes timed with events
and normalized per pass. Divide probe count by pass time in ns to get
Gkeys/s. `bytes` reports logical storage for the table, exact verification
and row mapping, including unused capacity for the controls. It excludes
allocator overhead, descriptors, executable code, scratch and query buffers.
The Abseil estimate counts one control byte per slot.

For a lower per-pass cost p than the reference, the first positive integer
reuse count giving a strictly lower total cost A + Kp is
`max(1, floor((A - A_ref) / (p_ref - p)) + 1)`. Equal or higher per-pass
cost cannot amortize a larger setup cost.
