# HFT ticker routing

A standalone C++17 consumer of the online RawDog SDK. Build from the
repository root on a 64-bit machine with executable memory enabled.

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release \
  -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/install"
cmake --build build/sdk --config Release
cmake --install build/sdk --config Release
cmake -S examples/hft-ticker-routing -B build/hft -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/install"
cmake --build build/hft --config Release
ctest --test-dir build/hft -C Release --output-on-failure
```

`hft-check` parses synthetic fields and tests all members and an equal number
of misses before and after scalar RawDog compilation. A hit returns the
original zero-based book ID. The two symbol namespaces are separate.

* Equities use eight right-padded bytes with the first byte least significant.
  The example accepts one to eight uppercase letters. Its fixed directory
  has 10,000 four-letter symbols.
* The OSI subset uses a six-byte field with one to four uppercase letters
  and canonical space padding, a real YYMMDD date in 2000–2099, C or P,
  and eight decimal strike digits in thousandths. Base-27 digits 1–26
  fit in 20 bits. Days since 2000-01-01 take 16 bits, the side takes one,
  and the strike takes 27. The fixture has 1,500 roots, ten weekly
  expirations, two sides and 50 strikes. This is a symbol-field exercise.
  Feed framing and corporate action identifiers are out of scope.

CompactPilot sees the complete packed key. Chm01 needs at most 32 selected
bits. Equity keys fit directly and `option_mask` selects 23 bits specific
to this grid before the 64-bit API downsizes them. A different directory
can require a new mask or a different solver. Construction must produce
a permutation, and lookup checks bounds and the **full** original tag.
A perfect index on the build set alone cannot reject unknown symbols.
