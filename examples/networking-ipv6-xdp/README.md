# Offline IPv6 longest-prefix match and XDP experiments

Build the standalone scalar reference with CMake 3.20+, C++17 and Python
3.8+ for the extraction and rule generator tests. CTest uses synthetic
data only by default. The Python temporary directory and all fixture
output directories must support hard links. Use private scratch space
for the tests and generators.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## Replay a public snapshot

Run from this directory on a Unix-like host with a single-config build.
Use fresh output paths. Each binary fixture is published with a hard
link after the writer closes it. Choose a filesystem that supports hard
links. An interrupted writer can leave a hidden staging directory.
The two collectors below are separate views.

```sh
(
set -e
archive=https://archive.routeviews.org
rib=bgpdata/2025.12/RIBS/rib.20251201.0000.bz2
curl -fSL "$archive/route-views6/$rib" -o build/v6.bz2
curl -fSL "$archive/$rib" -o build/v4.bz2
if command -v sha256sum >/dev/null; then
    (cd build && sha256sum -c ../rib.sha256)
else
    (cd build && shasum -a 256 -c ../rib.sha256)
fi
python3 extract_rib.py 6 build/v6.bz2 build/v6.bin >build/v6.csv
python3 extract_rib.py 4 build/v4.bz2 build/v4.bin >build/v4.csv
build/route-check 6 build/v6.bin
build/route-check 4 build/v4.bin
)
```

The extractor reads [TABLE_DUMP_V2](https://www.rfc-editor.org/rfc/rfc6396#section-4.3)
unicast records, ignores empty entries, clears host bits and deduplicates
networks across peers. It checks entry sizes but does not parse path
attributes, select best paths or infer traffic from announcement counts.
Each sorted binary record holds a length byte followed by 4 or 16 network
bytes in big-endian order. Supply the matching address family when reading
this headerless file. The one-based record number is the synthetic payload.

The CSV suggests up to 16 lanes by frequency among lengths through /64,
breaking ties by shorter length. The scalar simulation looks up full masked
addresses per length. Even after a common match it checks all potentially
longer lengths in the other tier. A binary radix trie independently checks
both endpoints of every network and 4,096 pseudorandom addresses. Both
collectors include /0, so use synthetic fixtures for genuine misses.
The same probes also check a multibit trie with an 8-bit root and
4-bit strides. IPv4 adds a DIR-24-8 reference with a 64 MiB root and
256-entry extension tables. These two indexes require canonical networks
in nondecreasing prefix length and fewer than 2^31 routes. They reserve
the high bit of each 32-bit entry for child references. The byte counts
include vector capacities and the index objects, excluding the input,
test oracles and allocator overhead. These checks measure no throughput.

| Snapshot at 2025-12-01 00:00 UTC | Unique networks | Lengths | Top 16 through /64 | Longer than /64 |
|---|---:|---:|---:|---:|
| RouteViews v6 | 245,009 | 52 | 239,768 | 21 |
| RouteViews v4 (route-views2) | 1,076,659 | 26 | 1,076,021 | 0 |

## Build the online SDK

Build the SDK from this checkout with a C and C++ toolchain, Ninja and
NASM on x86-64. Run from this example directory.

```sh
(
set -e
cmake -S ../.. -B build/ph -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit \
  -DPERFECTHASH_ENABLE_INSTALL=ON -DPERFECTHASH_ENABLE_TESTS=OFF \
  -DPERFECTHASH_BUILD_EXES=OFF -DCMAKE_INSTALL_PREFIX="$PWD/build/ph-sdk"
cmake --build build/ph --target install
)
```

## Compare SIMD and scalar prefix probes

PhPrefix does not require uBPF. These commands assume the online SDK
from the previous section is installed in `build/ph-sdk`, the snapshot
files above are present, and the executing CPU supports AVX-512F.

```sh
cmake -S . -B build/prefix -DCMAKE_BUILD_TYPE=Release \
  -DNETWORKING_TEST_PHPREFIX=ON -DCMAKE_PREFIX_PATH="$PWD/build/ph-sdk" \
  -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CXX_FLAGS=-mavx512f
cmake --build build/prefix
ctest --test-dir build/prefix --output-on-failure
build/prefix/route-check 6 build/v6.bin
build/prefix/route-check 4 build/v4.bin
```

The option compiles [PhString.cpp](../string-prefix-perfecthash/src/PhString.cpp)
directly into `route-check`. It can be combined with `NETWORKING_TEST_XDP`.
Instruction selection is compile-time. For AVX2 use `-mavx2` instead.
Omit the x86 flag on ARM64 and for a baseline compiler target.

PhPrefix matches byte strings. To retain partial octets, the encoder
emits one byte at every populated bit length and every octet boundary.
For example, with only /13 and /24 routes, the query 192.43.2.1 begins
with 192, 40 (the high five bits of 43), 43 and 2. Each stored string
stops at its own prefix boundary. All preceding octets are represented,
including those without a route boundary. The empty string represents /0.
The encoder preserves embedded zeros and needs at most 128 bytes per query.

A single PhPrefix index covers every length independently of the two-tier
reference. The test checks each exact route ordinal with `Find`, then
compares `Longest` and `LongestScalar` with the radix result on every
probe. Both paths check short keys and use PhPrefix's bitmap to rule
out lengths. With at most 64 eligible lengths beyond the short keys,
a sparse bitmap selects individual probes. Above 64, lengths share
bits and even a sparse nonempty bitmap can lead to vector probes.
With `index=CHM`, `Longest` can check groups of 16 lengths on AVX-512F
or 8 on AVX2, NEON or SVE2. It checks the tail one length at a time.
`LongestScalar` and the sorted fallback (`index=sorted`) use scalar
probes throughout. The byte count includes the encoder, root filter,
index, encoded verification keys and original ordinals. It excludes
temporary construction buffers.

Building with a SIMD target does not guarantee a vector probe. With the
root filter from #185, Clang source coverage showed that the synthetic
boundary test reached the vector candidate loop on AVX-512F and AVX2.
Neither of the two snapshots above entered that loop on those builds.
Use these replays for correctness checks.

## Synthetic exact keys

```sh
python3 make_flows.py build/rules --count 5000000
```

This creates a new directory with two headerless, network-order files.
The output filesystem must support hard links. Each file is published
separately. Use a fresh directory on retry.
Each row of `ipv4.bin` is a four-byte address. Each row of `flows.bin` is a
13-byte IPv4 source, destination, source port, destination port and protocol
tuple. The ports together form a permutation of the input row numbers, so
the tuples are unique and a protocol-only change guarantees a miss. This
makes an easy projection for testing. Do not infer real flow compressibility
from it. These files are offline lookup keys only.

## Optional XDP bytecode test

On little-endian 64-bit Linux, install Linux UAPI and libbpf headers,
Clang with BPF support and LLVM object tools. Use a uBPF build with ELF
support. The emitter needs the online SDK's deterministic seed and CUDA
table export APIs. Earlier SDKs such as v0.74.0 lack them. CMake
checks that the selected SDK can compile and link the emitter.

Build the [online SDK](#build-the-online-sdk) first. From this example
directory, install uBPF and build the offline tests.

```sh
(
set -e
PH_SDK="$PWD/build/ph-sdk"
git clone https://github.com/iovisor/ubpf.git build/ubpf
git -C build/ubpf switch --detach 59f74ef200ccb346a9d6e0b67bfc361f8afea12e
cmake -S build/ubpf -B build/vm -DCMAKE_BUILD_TYPE=Release \
  -DUBPF_ENABLE_INSTALL=ON -DUBPF_SKIP_EXTERNAL=ON \
  -DUBPF_INSTALL_GIT_HOOKS=OFF -DCMAKE_INSTALL_PREFIX="$PWD/build/sdk"
cmake --build build/vm --config Release --target install
cmake -S . -B build/xdp -DNETWORKING_TEST_XDP=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="${PH_SDK:?};$PWD/build/sdk"
cmake --build build/xdp --config Release
ctest --test-dir build/xdp -C Release --output-on-failure -V
)
```

Override `BPF_CLANG`, `BPF_OBJDUMP`, `BPF_OBJCOPY`, `BPF_INCLUDE` (parent
of `bpf/bpf_helpers.h`) or `ARCH_INCLUDE` (parent of `asm/types.h`) at
configure time for nonstandard installations. Use absolute paths for
overrides. The build checks the unversioned Clang first and then versioned
names from 23 through 14. It probes object tools beside Clang first,
then beside its resolved path, then in the normal search directories.
At each location it prefers the matching major version, then the
unversioned name, then other suffixes from 23 through 14.

CMake 3.25+ can reject individual executables during discovery. On
3.20–3.24, if a rejected tool reappears, the example retries the
remaining `PATH` directories when environment searches are enabled.
Use absolute tool overrides if discovery still fails. For example,
older CMake versions cannot exclude multiple search roots with
unmatched brackets together or reliably distinguish tools with the
same relative path under different sysroots.

The VM needs an available address
below 4 GiB to represent the XDP context's data pointers. If the initial
hints are busy, the harness checks gaps in `/proc/self/maps` with
non-replacing hints. If procfs is unavailable it tries individual
pages.

BPF Clang uses `BPF_INCLUDE` only for quoted helper headers. To select
a Linux UAPI tree explicitly, set `BPF_UAPI_INCLUDE` to the parent of
`linux/bpf.h`. For a combined SDK, set both variables to its include
directory. For angle-bracket includes BPF Clang searches that UAPI root
when specified, then `ARCH_INCLUDE` if available, then its default paths.
A complete UAPI tree can supply `asm/types.h` itself. Native replay
uses the uBPF SDK and compiler headers, adding `ARCH_INCLUDE` if explicitly
set or if the initial native build probe fails.

For each backend, `emit-ipv4` takes sorted or unsorted distinct IPv4 keys
and writes a header and a matching map image to new files.
It builds bipartite Chm01 with 32-bit assignments and XorShiftMultiplyRX,
or CompactPilot with a little-endian remap followed by packed pilot bytes.
The latter uses four 32-bit partial products for the high half of a
64-bit multiplication.
The one-element array's value has a ready word, word-aligned index and
one full 32-bit key per occupied slot. The payload is implicit in membership.
The constants and image must come from the same invocation.

`check_bpf.py` specializes `classifier.bpf.c` with each header, disassembles
the object, checks the instruction graph, then runs the same ELF entry
point in the uBPF interpreter with a simulated array lookup. Use verbose
CTest output to inspect the disassembly. The test checks all 1,001
members, mixed probes, a guaranteed miss, every header truncation,
a complete and a truncated payload, the Don't Fragment flag, fragment
offsets, unsupported headers, a missing map value and an uninitialized
value. An additional pass samples only members and checks that the
explicit nonmember accounts for exactly one verified miss.

The `occupied-xdp` test first checks a synthetic mapping list covering
the entire low address range. It then replays both classifiers with
all 15 preferred addresses reserved, repeats the replay with an
unavailable mapping list and checks that reservations are intact. CTest
reports a skip if another mapping, such as sanitizer shadow memory,
prevents the harness from reserving all 15 addresses.

A direct emitter run also checks cleanup after a file size limit
interrupts a map write. This check is skipped for wrapped commands so
the limit cannot affect a launcher's own output. Only use this harness
on trusted, locally generated objects.

The `multipart-xdp` test checks that 262,144 generated keys produce
multiple CompactPilot parts and replays members and misses. The
`relative-xdp` test reads `test-ipv4.keys` as four consecutive network-order
addresses in 16 bytes. A fresh out-of-source build puts an invalid file
of the same name in the working directory to catch path resolution errors.

The emitter stages the header and map before publishing each with a
hard link. Use a private directory and require a successful exit before
using the pair. The two links are separate operations. An interruption
can leave hidden staging files or a single complete output.

The emitter accepts 2 through 5,000,000 distinct addresses. Generate the
files above for the five-million-rule case and reconfigure the same build.
Relative values of `NETWORKING_IPV4_KEYS` start in this example's source
directory. Use an absolute path for fixtures stored elsewhere. The index
and image sizes printed exclude builder scratch and kernel overhead.

```sh
cmake -S . -B build/xdp -DNETWORKING_IPV4_KEYS="$PWD/build/rules/ipv4.bin" &&
  cmake --build build/xdp --config Release &&
  ctest --test-dir build/xdp -C Release --no-tests=error -R '^extra-xdp$' -V
```

The classifier drops matching source addresses in untagged, unfragmented
IPv4 fixtures without IP options. Missing data, unsupported layouts,
truncated frames and nonmembers pass. This example does no checksum
validation. It never attaches to an interface. No kernel map allocation,
verifier acceptance, JIT performance or line rate follows from these tests.
