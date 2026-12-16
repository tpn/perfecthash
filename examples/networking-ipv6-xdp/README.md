# Offline IPv6 longest-prefix match and XDP experiments

Build the standalone scalar reference with CMake 3.20+, C++17 and Python
3.8+ for the extraction tests. CTest uses synthetic data only.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## Replay a public snapshot

Run from this directory on a Unix-like host with a single-config build.
Use fresh output paths. The two collectors below are separate views.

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
This is a correctness check. It provides no throughput or verifier result.

| Snapshot at 2025-12-01 00:00 UTC | Unique networks | Lengths | Top 16 through /64 | Longer than /64 |
|---|---:|---:|---:|---:|
| RouteViews v6 | 245,009 | 52 | 239,768 | 21 |
| RouteViews v4 (route-views2) | 1,076,659 | 26 | 1,076,021 | 0 |
