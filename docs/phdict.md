# PhDict integer dictionaries

Build a CompactPilot index once, then query it directly in a read-only
mapping. The C API is in [PhDict.h](../include/PerfectHash/PhDict.h).
[PhDict.hpp](../include/PerfectHash/PhDict.hpp) adds a move-only C++17
owner. All SDK profiles install the archive and the shared online core.

```cmake
find_package(PerfectHash CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE PerfectHash::PhDict)
target_compile_features(my_app PRIVATE cxx_std_17)
```

```cpp
#include <PerfectHash/PhDict.hpp>

int main()
{
    using perfect_hash::PhDict;
    const uint64_t keys[] = {0, 42, UINT64_MAX};
    const uint32_t rows[] = {12, 19, 35};
    {
        auto index = PhDict::Build(keys, 3, PH_DICT_LAYOUT_COMPACT12, rows);
        index.WriteFile("items.phdict");
    }

    auto mapped = PhDict::OpenFile("items.phdict");
    const uint64_t probes[] = {42, 7};
    uint32_t results[2];
    mapped.FindBatch(probes, 2, results);
    return results[0] != 19 || results[1] != PhDict::Miss;
}
```

Use distinct `uint32_t` or `uint64_t` keys and the same type for queries.
The C++ overloads use these exact types, including for literals such as
`uint64_t{42}`. Another integer type of the same size may be a different
type on another platform. The dictionary must have between 1 and UINT32_MAX
entries. Omit rows to return zero-based input ordinals. Supplied rows
may repeat. Reserve UINT32_MAX for misses. Every hit requires exact key
equality, including after a tag match.

## Lifetimes and validation

`PhDictBytes` returns a span into an owned, borrowed or mapped image.
`PhDictOpenBuffer` borrows even unaligned data, including an embedded
blob. Keep that entire span valid and unchanged until `PhDictClose`.
`PhDictOpenFile` owns a read-only mapping. Never modify or truncate a
mapped file in place. `PhDictWriteFile` stages a sibling and replaces
the destination by rename. Use a trusted, writable parent directory
and keep the path stable during publication. Publication does not
guarantee crash durability.

- On POSIX, the writer checks the destination before renaming. An existing
  entry must be a regular file. A symlink or other file type causes
  `PH_DICT_IO_ERROR`. The replacement is owner-only (0600 subject to umask).
  Set access permissions after publication if other users need to read it.
- On Windows, the staged file inherits permissions from the directory.
  The writer uses `MoveFileExW` without the POSIX file type check.
  Replacement can fail on an open file.

Open checks the header and exact image size in constant time. It neither
scans the payload nor solves or compiles anything. CPU probes bound
remaps before addressing verification data. Damaged arrays can still
produce wrong answers. Check the integrity of the entire image separately
when it comes from an untrusted source.

Queries can run concurrently. The portable C batch loop prefetches pilots
and verification data with a 32-query lookahead. To request native D32
batches, call `PhDictCompile` before starting readers. It imports a copy
of the remaps and pilots, validates remap values and asks RawDog for a
deep prefetch probe. If unavailable, the call fails and the portable
path remains usable. A runtime error from the compiled probe retries the
affected block and the rest of that batch portably. Scalar lookups always
use the portable probe.
Stop readers before compiling or closing. C++ operations report errors
with `PhDict::Error` except that `Compile()` returns a boolean and
`Find()` returns a miss for a width mismatch.

## Image format

All integers are little endian. The image contains no pointers.
The reader supports the original PHDICT64 v1 split format. New builds
use v2 for both widths. `PhDictWriteFile` copies the current image
verbatim, preserving its format version and layout.

| Byte offset | Type | Meaning |
| --- | --- | --- |
| 0 | 8 bytes | ASCII PHDICT32 or PHDICT64 |
| 8 | u32 | Version |
| 12 | u32 | Endian marker 0x01020304 |
| 16 | u32 | Online hash ABI 2 |
| 20 | u32 | Count |
| 24 | u32 | Parts |
| 28 | u32 | Buckets per part |
| 32 | u32 | Slots per part |
| 36 | u32 | Remap count |
| 40 | u64 | Global seed |
| 48 | u64 | Total image bytes including padding |
| 56 | u32 | Layout (v2 only) |
| 60 | 60 bytes | Zero (v2 only) |
| 120 (v2) or 56 (v1) | u64 | FNV-1a-64 over all preceding header bytes |

Immediately after the 128-byte v2 or 64-byte v1 header come the u32
remaps followed without padding by one pilot byte per bucket. The
product of parts and buckets per part must be in [1, UINT32_MAX].
Parts times slots per part must equal count plus remap count. Round
each subsequent section start up to a multiple of 64 bytes relative
to the image base. All sections use CompactPilot slot order. Round the
final length up to a multiple of 4096 bytes.

| ID | Layout | Verification sections | Bytes per key (32 / 64) |
| --- | --- | --- | --- |
| 1 | Split | Keys, then u32 rows | 8 / 12 |
| 2 | Packed | Key-row pairs, padded to twice the key width | 8 / 16 |
| 3 | Compact12 | Key-row pairs without padding | 8 / 12 |
| 4 | QuotientTag8 | One-byte tags, then keys, then u32 rows | 9 / 13 |

Version 1 rows are ordinals below count. Packed pairs fit inside one
64-byte line on a line-aligned mapping. Compact12 saves 25% of the
64-bit packed verification space before section padding. QuotientTag8
uses the high byte of the low 64 bits of key times 0x9E3779B97F4A7C15
(`PH_ONLINE_JIT_TAG8`). For independent uniform tags a miss has a
1/256 chance of reaching the full key comparison. Actual rates depend
on the query distribution.

`PhDictGetSplitView` exposes naturally aligned Split sections and a
CompactPilot descriptor compatible with
[`perfecthash::cuda::device_view`](../include/PerfectHash/PerfectHashCudaDeviceView.cuh).
Supply the table, ordered keys and rows at device-accessible addresses.
An ordinary CPU file mapping does not provide GPU access on its own.
