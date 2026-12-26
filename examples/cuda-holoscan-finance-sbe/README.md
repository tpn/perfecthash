# Route Holoscan Finance SBE packets on CUDA

A market-data sender can carry a sparse 64-bit key all the way to the GPU.
This standalone example decodes a warp per UDP payload, looks up the original
directory ordinal (`BookId`) with CompactPilot, and maintains five-second
midpoint bars and annualized volatility. The synthetic fixtures cover 10,000
equities and 1,500,000 packed OSI options in the same order as
`hft-ticker-routing`.

## Build and run

From the repository root, use CMake 3.24+, a C++17 host compiler, NVCC
11.3+ and a CUDA device with stream-ordered memory pools. Build the SDK
with the same CUDA major version and at most the client toolkit version.
Both commands below target the visible GPU. For a build without a visible
GPU, replace `native` with the deployment architecture in both commands.
The standalone example leaves the compiler default intact if omitted.

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release \
    -DPERFECTHASH_USE_CUDA=ON -DPERFECTHASH_ENABLE_INSTALL=ON \
    -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build/sdk --config Release --target install --parallel 8
cmake -S examples/cuda-holoscan-finance-sbe -B build/sbe \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native \
    -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build/sbe --config Release --parallel 8
ctest --test-dir build/sbe -C Release --output-on-failure
build/sbe/finance_sbe --test --options-roots 1500
build/sbe/finance_sbe --benchmark --repeats 30
build/sbe/finance_sbe --benchmark --options-roots 1500 --repeats 30
```

Use the `Release` executable directory with multi-configuration generators.
On Windows use the DLLs from the same SDK and toolkit as the import libraries.
The standalone consumer needs the CUDA device-key API. It does no dependency
downloads. CTest exercises equities and four option roots. Each root adds
1,000 options, with 1–1,500 roots supported. GPU tests return 77 for no device,
an insufficient driver or missing memory pool support. Other CUDA errors
fail the test.

```sh
(
    for tool in memcheck initcheck racecheck synccheck; do
        compute-sanitizer --tool "$tool" --error-exitcode 99 \
            build/sbe/finance_sbe --test --options-roots 4 || exit "$?"
    done
)
```

## Wire contract

The reference is [Holoscan Finance at 002f2f1](https://github.com/nvidia-holoscan/holoscan-finance/tree/002f2f12527966b441f0121c9ab8759e179e69a8/python/holoscan_finance/marketdata)
(`sbe_schema.xml`, `gpu_sbe.py`, `gpu_bars.py` and
[methodology](https://github.com/nvidia-holoscan/holoscan-finance/blob/002f2f12527966b441f0121c9ab8759e179e69a8/docs/METHODOLOGY.md)).
Version 1 is a proposed extension for this example. Existing receivers that
require a dense ID will reject its null ID. Negotiate the mode with the sender.

Each 2,048-byte device slot holds one little-endian FIX SBE 1.0
`MarketDataIncrementalRefresh`. Supply the actual UDP payload length separately.
The four uint16 header fields are 12, 1, 18502 and the version. The root is
the first uint64 sequence and four pad bytes. Two uint16 group fields at byte
20 give the stride and count. This profile fixes the root at 12 bytes and
requires exactly `24 + count * stride` bytes with at most 30 entries. An empty
group is a no-op. For nonempty groups the first sequence must be positive
and the next sequence must fit in signed 64 bits.

| Version | Entry bytes | SecurityID at 44 | InstrumentKey at 48 |
| --- | ---: | --- | --- |
| 0 | 48 | uint16, 0–65534 and below directory size | absent |
| 1 and later | 56 or larger, multiple of 8 | 65535 | uint64, all ones invalid |

The common prefix is a uint64 timestamp in nanoseconds, three int64 price
mantissas (bid, offer, last), three uint32 quantities (bid, offer, last),
the ID, the entry type and the trading status. Version 2 tests exercise
both 56 and 64 bytes. At 56 bytes, 25 entries fit in 1,472 payload bytes.
Thirty require 1,704 bytes and a larger MTU. Use little-endian replay hosts.

* `decode.cuh` checks every entry before publishing any. A warp vote rejects
  bad times, types, statuses and IDs. All times must be in the supplied day
  and nondecreasing within a packet. `RejectPacket` rejects a missing key.
  `DropUnknownObservation` counts misses atomically and omits them from
  the clock and analytics. The count includes valid decodes subsequently
  rejected for sequence or time order.
* `router.cuh` builds a packed 16-byte exact map. Each slot stores the
  original 64-bit key and 32-bit directory ordinal. Neither a projected key
  nor a short fingerprint proves membership. Key zero is legal. A reload
  keeps the directory size and surviving ordinals fixed, clears replaced
  books and preserves the session clock and surviving states.
* `sbe_router_pipeline.cu` orders packets as supplied. The sequence advances
  for every wire entry, including dropped unknowns. An overlap or backward
  first retained timestamp rejects the whole packet. Rejections do not
  advance the clock or sequence. A forward gap clears all current marks
  and previous endpoints before processing the next packet.
* A compact output row retains `wire_seq = SeqNum + original lane`. The
  host reads packet summaries and, for a packet spanning bars, its retained
  timestamps. It splits at gaps, rejections and five-second boundaries.
  Within a segment, packet index and compacted lane have the same order as
  wire sequence. Atomic maxima select the final quote or halt and final
  positive trade independently. One thread per touched book commits state.
  Only bar closes and gap invalidation visit the full active list.
  Whole-share volume is summed as uint64. Keep session totals below overflow.
* `bars.cuh` closes a bar **before** processing a boundary event. A quote
  needs positive sizes, positive noncrossed prices, no halt flag and
  `200 * (ask - bid) <= ask + bid` on widened integers. Invalid quotes
  and halt markers invalidate the mark. Resume alone leaves it unchanged.
  Trades have separate price and volume state. Marks at most 30 seconds old
  carry forward. An observation at or beyond the last desired boundary
  closes the final bar.
* `State` stores the latest closed mark in `previous` and 60 log returns
  indexed by zero-based bar number modulo 60. Every book seen since reset
  joins the active list. A close recomputes sample variance in chronological
  order over up to 60 returns after the initial mark. It requires at least
  20, all finite, with variance above 1e-20. Volatility is the square root
  of variance times 252 × 23,400 / 5. Missing outputs are quiet NaNs.

`reference.cpp` independently parses and replays the stream in wire order.
Both paths decode PriceNULL4 as `double(mantissa) / 10000.0`, map the signed
minimum to NaN and disable FP contraction. They share a range-reduced log
series because platform math libraries can round differently. Tests check
its accuracy against host log, probe every key, compare decoded fields,
marks, returns and volatility bit for bit, and exercise malformed frames,
misses, duplicate books and reload. This is a per-book estimator. It omits
the upstream covariance matrix, dashboard and feed transport.

## Timing and controls

Each CSV row averages CUDA event intervals over batches of 4,096 packets
with 25 quotes each after 22 warm-up bars. Each batch advances one bar.
A fixed seed supplies frequent updates to the first 4,096 books plus
uniform and skewed draws across the directory. At 1.5 million books the
active set keeps growing during measurement. Compare runs with the same
repeat count, as the average analytics time depends on that growth.
The default compares
dense v0 where representable, sparse v1 with inline CompactPilot, and
the same sparse input with a separate lookup kernel. Set
`-DCUCO_ROOT=/path/to/cuCollections` for a fourth method using
`cuco::static_map` with target load factor 0.5.

* `decode_route_ms` includes framing, conversion, routing and compaction.
  `separate_lookup_ms` is a subset for the two-stage method only, including
  compaction. Inline lookup has no separate kernel interval. Subtracting
  dense from sparse also includes the extra eight wire bytes per entry.
* `analytics_ms` includes metadata readback, host scheduling between events,
  scatter, bar close and active volatility. Total rates use the sum of the
  two stages. Gbps counts UDP payload bits. Input generation, upload,
  map construction and diagnostic readbacks are outside the intervals.
  These are device-resident replay rates, with no network throughput claim.

## Optional Holoscan operator

Add `-DPH_HOLOSCAN_WITH_SDK=ON` and include the Holoscan 5 SDK prefix
in `CMAKE_PREFIX_PATH`. The `holoscan_sbe` interface target adds the
header-only [operator](include/holoscan_perfecthash_sbe_op.hpp) and the
SDK's C++20 requirement. The [pipeline](include/sbe_router_pipeline.hpp)
stays C++17. With tests enabled, `sbe.operator` runs a sparse quote through
the SDK test harness. See [sdk_smoke.cpp](sdk_smoke.cpp) for a working
ring callback and snapshot.

Use one ordered source and sink. A uint64 token selects a leased batch of
ready, same-device slots and lengths. The operator waits for pipeline
completion and stores the report and requested host snapshots before
emitting that token. Retain the batch through sink acknowledgement and
keep the CUDA device current. Start a new session on a feed restart.
Treat a failed computation or output emission as terminal.
