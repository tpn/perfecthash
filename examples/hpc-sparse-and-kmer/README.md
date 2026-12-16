# Sparse assembly and fixed-width indexing

Standalone C++17 consumer of the installed PerfectHash online SDK. Use a
64-bit build with OpenMP and RawDog enabled. From the repository root:

```sh
cmake -S examples/hpc-sparse-and-kmer -B build/sparse \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build/sparse
ctest --test-dir build/sparse --output-on-failure
export OMP_NUM_THREADS=8 PERFECT_HASH_PILOT_CUDA=0
build/sparse/sparse-bench hex 34
build/sparse/sparse-bench tet 42
build/sparse/sparse-bench matrix sme3Dc.mtx
build/sparse/sparse-bench keys 10000000 10000000 50
```

The mesh side is in cells. Each hex or tet emits all ordered node pairs.
Each pass zeros the CSR values and atomically adds one per pair. The
Matrix Market reader uses one-based square coordinate patterns, expands
symmetric off-diagonals, ignores numerical values and includes explicit
zeros. This is a replay of stored coordinates, without element connectivity.
The independent reference sorts and deduplicates pairs and counts updates.

The last command generates distinct 62-bit integers, probes randomly with
replacement and requests 50% misses. The two input ranges of a bijective
mixer are disjoint. Checked lookups compare full keys and return the sorted
input position or UINT32_MAX. Set the last argument to zero for an additional
known-member test that returns a bare slot and verifies the permutation.

CSV times are wall-clock nanoseconds. Setup starts with resident input keys
and existing CSR for assembly. It includes index construction, compilation
and any slot layout. The build column isolates construction. Pass time is
the median of seven runs after one warmup. Index, verification and payload
columns count logical bytes used by the lookup plus the CSR value array for
assembly. They exclude input streams, query output, code, allocator overhead,
validation and temporary build storage. Cached scatter requires a fixed
contribution order. RawDog requests an AVX-512 or SVE2 cap. The SDK chooses
the actual instruction path, which can include portable batch prefetch.
