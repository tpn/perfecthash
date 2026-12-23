# Phone prefix lookup with PhPrefix

Which rule applies to `+12005550100`? Three prefixes match. The longest
is `1200555`. Change the seventh digit to 1 and the answer changes to a
different row, even though both rows say **East**.

[PhonePrefix.cpp](PhonePrefix.cpp) shows how to keep labels in your own
array. Pass the prefixes in row order to `perfect_hash::PhPrefix` once.
For each query, `Longest` returns the original row index or `PhPrefix::Miss`.
Index zero is a hit. Keep the table for as many queries as you need.

## Run the offline example

Use a C++17 compiler and the [installed SDK](../string-prefix-perfecthash/README.md).
The default example uses four synthetic rules and needs no downloads.
From the repository root, skip the first three commands if you already
have a Release SDK in `sdk`.

```sh
cmake -S . -B build-sdk -DCMAKE_BUILD_TYPE=Release \
    -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit -DBUILD_TESTING=OFF
cmake --build build-sdk --config Release
cmake --install build-sdk --config Release --prefix "$PWD/sdk"

example=examples/phone-prefix-perfecthash
cmake -S "$example" -B build-phone -DCMAKE_PREFIX_PATH="$PWD/sdk" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CONFIGURATION_TYPES=Release
cmake --build build-phone --config Release
ctest --test-dir build-phone -C Release --output-on-failure
./build-phone/phone-prefix
./build-phone/phone-prefix 12005550100
```

Multi-configuration generators put the executable in `build-phone/Release`.
The optional argument must contain eleven digits starting with `1`, without
a plus sign or punctuation. The demo expects normalized digits. It does
no phone number validation. With no arguments it checks all five answers.

```text
+12005550100 -> 1200555 (East)
+12005500000 -> 1200550 (West)
+12005510000 -> 120055 (East)
+12005600000 -> 1200 (Regional)
+13005550100 -> no route
```

## Compare with Google's C++ libphonenumber

The optional Linux benchmark uses the same inputs as
[How much of a phone lookup is the prefix?](https://trent.me/posts/libphonenumber-perfecthash/).
It links the installed `PerfectHash::PhString` target. The original article
compiled an earlier example directly.

Use GCC, CMake 3.20 or newer, Ninja, Python 3.10 or newer and pkg-config.
On Ubuntu 24.04 the Google build also needs `libabsl-dev`, `libicu-dev`,
`libprotobuf-dev` and `protobuf-compiler`. Configure with network access.
[CMake](bench/CMakeLists.txt) checks the downloaded source and exchange
snapshot against pinned SHA-256 digests.

```sh
example=examples/phone-prefix-perfecthash
cmake -S "$example" -B build-phone-bench -G Ninja \
    -DCMAKE_PREFIX_PATH="$PWD/sdk" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS=-march=native -DPHONE_BENCHMARK=ON
cmake --build build-phone-bench
ctest --test-dir build-phone-bench --output-on-failure

# Choose an idle logical CPU and a new output directory.
cpu=2
taskset -c "$cpu" python3 "$example/bench/run.py" build-phone-bench/bench phone-results
```

Append `--map-only` to skip the two geocoding stages. CTest runs the
untimed row checks on both streams. The timing driver repeats these
checks before starting the measurements.

### Inputs and controls

The [NANPA assignment report](https://nanpa.com/reports/co-code-reports/cocodes_assign)
for December 21, 2026 yielded 198,011 distinct US exchanges in service.
The [snapshot](https://github.com/tpn/website/tree/c39e3e7100655961141fea998da2f6b1f71bb937/posts/libphonenumber-perfecthash/bench)
stores one membership bit per six-digit exchange. Each gets equal weight.
The driver prepends country code 1 and appends four synthetic zeros.
The suffix can affect number classification. The longest map key ends
before it. These are test inputs without subscriber data or call volume.

[Google's English +1 table](https://github.com/google/libphonenumber/blob/48eba20d8b96f304d59d0a0f268949cb68b1103f/resources/geocoding/en/1.txt)
has 32,498 prefixes of four to seven digits. [The adapters](bench/Maps.cpp)
reuse its description pointers.

| Method | Lookup |
| --- | --- |
| `stock` | Google's original `AreaCodeMap::Lookup` |
| `ph` | Format digits with Google, call `PhPrefix::Longest`, then use the returned row. Require a solved graph. |
| `numeric` | Strip four digits from the parsed integer and binary-search Google's array at each eligible length. This assumes ten national digits and this exact prefix table. |
| `control` | A second stock instance to show run-to-run variation |

The [driver](bench/run.py) checks the sorted and seeded shuffled streams
against the original digests. The [C++ probe](bench/Probe.cpp) walks the
prefixes independently. It substitutes a unique label per row to catch
a wrong match even when two descriptions share storage. Expect 196,657
hits covering 29,673 rows and 1,354 misses per stream.

### Read the measurements

| Stage | Timed operation |
| --- | --- |
| `map` | Direct map lookup on a parsed number, including format conversion where needed |
| `geo` | `GetDescriptionForNumber` on a parsed number with the English locale |
| `parse` | Parse a prepared international string into a fresh number and geocode it |

CMake compiles two extra copies of Google's offline geocoder with the
adapter map types. The parser, type checks, locking and fallback logic
stay in place. Each pass writes to preallocated output vectors. Afterwards
the probe checks every pointer or full string against the expected answer.

Each stage runs both datasets in forward and reverse method order, in
separate processes. The two warmups populate lazy caches. The median uses
the next seven passes. Compare both orders and both stock instances.

- `results.csv` records elapsed nanoseconds per pass, including warmups
  numbered -2 and -1. Divide by `count` for time per number.
- `summary.csv` gives the median and range in nanoseconds per number.
  `stock_over_method` divides the stock median by the method's median.
- `setup.csv` records direct map initialization in nanoseconds and the
  SDK's estimated resident index bytes. Shared metadata and temporary
  construction storage are excluded.

For a short job, add initialization to the per-number cost times the
number of queries. The numeric control needs no extra index and can win
on sorted data. For a service that accepts text, compare the `parse` rows.
A faster map only helps the part of the request spent in lookup.
