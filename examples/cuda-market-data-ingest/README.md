# CUDA market data ingest

Route synthetic option updates from 2 KiB slots to dense order-book IDs.
One CompactPilot table stays on the GPU for the trial. Each completed batch
launches a parser on a CUDA stream. A warp handles one packet and checks
the full 64-bit key in a 16-byte record before returning its stored
`uint32_t BookId`. Unknown keys return `UINT32_MAX`.

| Mode | Receive path | Payload offset |
| --- | --- | --- |
| `device-ring` | Pre-staged `cudaMalloc` slots, CUDA event timing | 0, 40, 42 |
| `udp-pinned` | IPv4 socket into mapped pinned slots | 0 |
| `ibverbs-ud` | Optional Linux RoCE v2 unreliable datagrams into registered slots | 40 |

## Build

Use an installed PerfectHash SDK, CMake 3.20+, C++17 and, for routing,
CUDA 11.3+ with memory pools. The SDK must be built with CUDA 11.2 or
newer. Use a toolkit of the same major version and at least the SDK's
minor version. From the repository root with Ninja, CMake 3.24+ and a
visible GPU, run

```sh
cmake -S . -B build/sdk -G Ninja -DPERFECTHASH_USE_CUDA=ON \
  -DPERFECTHASH_ENABLE_TESTS=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build/sdk --target install --config Release -j 8
cmake -S examples/cuda-market-data-ingest -B build/ingest -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/install" \
  -DCMAKE_CUDA_ARCHITECTURES=native -DPH_INGEST_CUDA=ON
cmake --build build/ingest --config Release -j 8
ctest --test-dir build/ingest -C Release --output-on-failure
```

For cross builds or older CMake, replace `native` with the target architecture.
Multi-config generators put the executable in the configuration directory.
Windows uses Winsock and stages the CUDA SDK DLL and toolkit runtime.
Without a CUDA compiler (for example on macOS), or with
`-DPH_INGEST_CUDA=OFF`, build against a host SDK to run `host-test` and
the UDP sender. This configuration omits GPU tests.

Add `-DPH_INGEST_WITH_IBVERBS=ON` to the example configure command on both
Linux endpoints for RoCE. It requires the CUDA build, rdma-core with
`ibv_query_gid_ex`, mlx5 direct verbs with scatter-to-CQE control, a usable
mlx5 device, an active IPv4 RoCE v2 GID and enough lockable memory for
the registered rings. No third-party sources are downloaded.

## Loopback and device ceiling

```sh
app=build/ingest/cuda-market-data-ingest
for entries in 1 8 30 60; do
  "$app" device-ring --entries "$entries"
  "$app" udp-pinned --entries "$entries"
done
```

The default directory uses all 1,500 roots from the
[synthetic OSI fixture](../hft-ticker-routing/symbols.hpp). Each root
contributes 1,000 options. `--options-roots 4` builds 4,000 keys.
Book IDs are zero-based directory ordinals, independent of MPHF slot
assignment. Every 32nd lookup probes a miss, cycling through zero, an
unknown strike, a high-bit change and a root outside the directory.
At 60 entries, 32,768 packets visit all 1,500,000 members.

The device ceiling reports Mpackets/s and million lookups/s for 64 repeated
kernel launches over the same ring after warmup. Allocation, table build,
ring upload, result download and CPU verification are outside that interval.
Each device launch processes the full ring. Socket and verbs runs synchronize
after at most 64 packets per launch and include host work. Loopback uses
two local endpoints and ephemeral UDP ports on 127.0.0.1. Verbs loopback
uses two queue pairs on an active device. Only the two-host experiment
traverses a cable.

CTest checks member and miss results, malformed slots, sequence gaps, burst
drains and ring wrap. The GPU tests cover one and 60 entries per packet.
They use `--test` to omit sequence 17 and require exactly that gap.
Transport tests wait for each seven-packet burst to return before sending
the next. GPU tests skip with code 77 for no device, an insufficient driver
or missing memory pools. Other CUDA initialization failures are errors.
The optional verbs tests also skip without a matching active device.

## Two hosts

Use a dedicated, trusted link. Set `RX` and `TX` to the interface IPv4
addresses on **both** hosts. Start the receiver first and launch the
sender within three seconds of `READY`. For example, on the receiving host run

```sh
app=build/ingest/cuda-market-data-ingest
"$app" udp-pinned --role receive --local "$RX" --peer "$TX" \
  --port 19000 --entries 30 --packets 32768
```

On the sending host run

```sh
app=build/ingest/cuda-market-data-ingest
"$app" udp-pinned --role send --local "$TX" --peer "$RX" \
  --port 19000 --entries 30 --packets 32768 --burst 64 --pps 100000
```

Use `ibverbs-ud` on both sides to measure RoCE UD instead. Both trials use
a UDP control port (18500–65534) for setup and sender duration. UDP data
uses the next port. UD data and replies use the queue pairs directly.
Use a fresh port pair for each run. A dropped control message fails the
bounded trial. No listener stays running.

Try sender targets of 10000, 100000, 500000, 1000000 and 0 packets/s.
Zero runs unthrottled. The sender schedules bursts of 1–64 packets against
a monotonic clock. The first burst starts immediately. Use many bursts per
trial, up to 250,000 packets and four seconds of requested pacing.
The actual rate depends on send calls, completion polling and echo checks.
A single sender may fall short of the target. Link speed alone cannot predict
the delivered payload rate.

## Reading a trial

- `offered_mpps` counts submitted packets over the sender interval ending
  at the last send or the end of the final pacing interval, whichever
  comes later. Packets are generated before timing.
- `received` counts unique, verified sequences after GPU routing.
  `gaps` counts missing sequences across the entire expected range,
  including both ends. Reordering can fill a gap and duplicates count once.
  `loss_pct` excludes intentional test omissions. The receiver drains until
  complete or idle for 100 ms after sender completion, subject to a hard
  five-second deadline. Reaching that deadline fails the trial. UDP retains
  the OS socket buffer defaults and reports their effective sizes in bytes.
  Buffer sizes affect burst loss and queueing delay.
- `achieved_mpps` divides unique routed packets by the longer of the sender
  interval and first receive poll completion through final GPU batch completion.
  `mlookups_s` includes miss probes. `payload_gbps` counts application bytes
  in the forward direction, excluding network headers, control and echoes.
- The receiver echoes the sequence and every GPU BookId after checking them.
  The sender checks each reply independently and reports `echoes` and
  nearest-rank p50, p99 and p99.9 for unique verified replies. RTT runs from
  immediately before burst submission to reply polling on the same host.
  It includes queueing, scheduling, GPU work, host verification and the return
  path. `half_rtt` is a symmetry estimate only. Unequal packet sizes and host
  work can bias it. There are no synchronized one-way NIC timestamps.
  Lost replies reduce the sample count without changing ingress loss.

## Slot contract

`wire.hpp` defines a little-endian eight-byte header (sequence, count,
signature) followed by 1–60 packed keys. The default payload is 248 bytes,
the maximum 488 bytes. UDP checks the interface MTU including IPv4 and UDP
overhead. UD reserves 40 bytes for the GRH and checks the combined size
against both ports' active MTUs. The 42-byte prefix emulates Ethernet,
IPv4 and UDP header space. The parser takes its offset from the descriptor
and handles misalignment with byte loads. This is an emulated device-slot
ABI for GPUNetIO/DAQIRI-style producers. No SDK headers or live capture
from either SDK are used.

A producer owns a slot until completion, then publishes its length, offset,
host receive timestamp and ready status. The GPU fills sequence, entry count,
status and BookIds. The caller waits for the CUDA stream before reposting
or overwriting a slot. Linux uses `recvmmsg` and `sendmmsg` when available.
The fallback uses `recvfrom` and `sendto`.

UD first attempts to register the `cudaMalloc` receive ring and checks
GPUDirect support and write ordering before reporting `gpudirect-device`.
If registration or ordering support is unavailable it registers portable
mapped pinned memory and reports `pinned-mapped`. On NVIDIA GB10, the CPU
and GPU share physical LPDDR5X memory. The allocation and registration
modes remain distinct. Both paths let CUDA read received packets in place.
The CPU handles completions, launch and echo traffic. UDP also uses
`pinned-mapped` and retains the kernel socket copy.
