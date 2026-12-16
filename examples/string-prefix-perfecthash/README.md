# Static byte strings and prefix matching

Build this consumer with an installed PerfectHash online SDK. The export
functions have CUDA in their names but run on the CPU. No GPU is needed.

```sh
cmake -S examples/string-prefix-perfecthash -B build-strings \
    -DCMAKE_PREFIX_PATH=/path/to/sdk -DCMAKE_BUILD_TYPE=Release
cmake --build build-strings
ctest --test-dir build-strings --output-on-failure
```

Link the static target `PhString`. See `src/TestC.c` for C or use C++17.

```cpp
#include <PerfectHash/PhString.hpp>

perfect_hash::PhString routes({"/v1", "/v1/items"});
auto exact = routes.Find("/v1");                 // 0
auto longest = routes.Longest("/v1/items/7");    // 1
auto shortest = routes.Shortest("/v1/items/7");  // 0
```

The owner copies unique byte strings, including embedded zeros. An empty
key matches every prefix query. A miss returns `UINT32_MAX`. Duplicate
keys, more than INT32_MAX keys, more than UINT32_MAX bytes, oversized
graphs, SDK or allocation failures throw in C++ and return NULL from the
C constructor. Finish all reads before destruction.

Each populated length selects up to eight offsets from its first and last
128 bytes by minimizing remaining equal pairs on up to 512 samples. A
shared MultiplyShiftRX graph indexes distinct 32-bit projections. A sorted
range resolves projection aliases. If the bounded graph search exhausts
its budget, lookup binary-searches the sorted codes. Every candidate
needs exact verification. A hit can read the entire key.

The compiler target selects scalar, AVX2, AVX-512F, NEON or SVE2 at build
time. Target only instructions available on the machine running the binary.
Prefix search processes full blocks of eligible lengths in priority order
and scans the remainder. Work grows with the number of populated lengths.
