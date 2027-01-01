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

The CPU verifier derives the first expected hit from each packet's sequence
number. It checks every BookId, advancing by 7,919 modulo the directory
size only on hits. Misses must return the miss sentinel. This avoids a
division per hit and keeps verification independent of packet arrival order.
The UD sender still checks replies against its scalar-generated templates.

The device ceiling reports Mpackets/s and million lookups/s for 64 repeated
kernel launches over the same ring after warmup. Allocation, table build,
ring upload, result download and CPU verification are outside that interval.
Each device launch processes the full ring. Socket and verbs runs include
host work. Each receive poll passes up to 64 UDP packets or 256 UD packets
to the GPU. It returns available packets immediately, so a larger limit
lets the receiver drain bursts without waiting for a full batch.
Loopback uses two IPv4 loopback endpoints and ephemeral UDP ports. Verbs loopback
uses two queue pairs on an active device. Only the two-host experiment
traverses a cable.

CTest checks member and miss results, malformed slots, sequence gaps, burst
drains and ring wrap. The GPU tests cover one and 60 entries per packet.
They use `--test` to omit sequence 17 and require exactly that gap.
Transport tests wait for each seven-packet burst to return before sending
the next. GPU tests skip with code 77 for no device, an insufficient driver
or missing memory pools. Other CUDA initialization failures are errors.
The optional verbs tests also skip without a matching active device.
If discovery fails to find a match after an open or query error, the test
reports that error. The host test checks paced, slow and unpaced submission
intervals and checks repeated packet templates against the original feed.
It exercises the dedicated sender with two full bursts and a one-packet
tail, and checks that a worker error reaches the caller.
Verbs builds also test GID and permission errors, send bank reuse and
rejection of stale and out-of-order completions. In these builds the
device-ring tests route mapped batches of 129 and 256 packets with a
40-byte prefix and check that the router rejects 257. This check runs
even when no active RDMA device is available.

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

Try sender targets of 10000, 100000, 500000, 1000000, 2000000 and 0 packets/s.
Zero runs unthrottled. The sender schedules bursts of 1–64 packets against
a monotonic clock. The first burst starts immediately. Use many bursts per
trial, with up to four seconds of requested pacing. The standard limit is
250,000 packets. For longer UD runs, pass the same nonzero `--pps` and
`--packets` to both endpoints. For example, use `--entries 30 --pps 4500000
--packets 18000000` for four seconds at 4.5 Mpps. UD allows up to 22 million
paced packets and 48 million precomputed keys. With the default feed, keys
and expected BookIds repeat every 1.6 million packets. The sender reuses
those templates with a unique sequence per packet. It compares every
returned BookId, including misses. Other directory and packet sizes can
require a longer period. Reduce the packet count if the key limit is exceeded.
Allow about 1 GiB of sender memory for the example above.

### Dedicated UD sender

By default, one thread alternates between sending bursts and checking
echoes. To keep echo processing off the pacing thread, add
`--dedicated-sender` to the **sending** command only. For example, on
the receiver run

```sh
"$app" ibverbs-ud --role receive --local "$RX" --peer "$TX" \
  --port 19002 --entries 30 --packets 19500000 --pps 6500000
```

On the sender run

```sh
"$app" ibverbs-ud --role send --local "$TX" --peer "$RX" \
  --port 19002 --entries 30 --packets 19500000 --pps 6500000 \
  --burst 64 --dedicated-sender
```

This option requires a nonzero target rate and a two-host UD trial.
It uses an extra CPU thread and prints `dedicated_sender=1`. The worker
paces each burst and waits for its send completion. The calling thread
independently polls replies and checks every returned BookId. Both use
the same monotonic clock. Each packet in a burst shares the timestamp
published before the worker copies its keys, including a short final
burst. The sender interval starts on the worker and excludes thread
startup and the final echo drain. No CPU affinity is set. Leave provider
thread safety enabled because both threads post to the same queue pair.

Both sender modes allow 4.9 seconds from setup through the duration
announcement. This reserves 100 ms of the receiver's five seconds
to drain on loss. Only echo polling can continue up to six seconds
from setup. Neither setup nor the announcement counts toward the
reported send interval. The UDP control packet is unacknowledged.
Check both processes for success before using a result.

The actual rate depends on send calls, completion polling and echo checks.
A single sender may fall short of the target. Link speed alone cannot predict
the delivered payload rate.

## Reading a trial

- `offered_mpps` counts submitted packets over the sender interval ending
  at the last send or the end of the final pacing interval, whichever
  comes later. Key generation precedes timing. UD template copies and
  sequence updates count toward the interval.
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

## Earlier burst measurements

The UD figures below used the original 1,024-slot rings and synchronous
echo sends. They predate asynchronous echo and the deeper UD rings.

Tables report the median of five runs for each metric. Latency columns show
p50 / p99 / p99.9 in microseconds for verified echoes only.
RTT/2 estimates one-way time under a symmetry assumption.
These short runs used Linux, CUDA 13.5, the full 1.5 million options and
64-packet bursts. Rates count forward traffic. Mpps means million packets
per second and Mlookup/s includes misses.

### NVIDIA GeForce RTX 5080 (SM 12.0)

The device column shows the kernel ceiling in Mlookup/s for offsets
0 / 40 / 42. All other columns measure unthrottled UDP loopback. Every run
received all 32,768 packets and verified all replies with 64 MiB socket
buffers. The long tails include host scheduling and queuing.

| Keys | Device Mlookup/s | Offered Mpps | Routed Mpps | UDP Mlookup/s | Payload Gb/s | RTT µs | RTT/2 µs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3,131.5 / 3,131.5 / 2,687.7 | 0.1674 | 0.0928 | 0.093 | 0.0119 | 4,155.7 / 7,109.6 / 317,870.7 | 2,077.8 / 3,554.8 / 158,935.4 |
| 8 | 21,222.8 / 21,222.8 / 19,692.3 | 0.1572 | 0.0942 | 0.754 | 0.0543 | 6,420.3 / 9,042.5 / 312,727.0 | 3,210.1 / 4,521.3 / 156,363.5 |
| 30 | 30,967.7 / 30,536.8 / 30,044.0 | 0.1688 | 0.0911 | 2.732 | 0.1806 | 4,856.4 / 7,643.8 / 324,880.2 | 2,428.2 / 3,821.9 / 162,440.1 |
| 60 | 32,611.5 / 32,370.9 / 32,209.7 | 0.1631 | 0.1044 | 6.266 | 0.4077 | 2,749.4 / 6,219.5 / 278,774.9 | 1,374.7 / 3,109.7 / 139,387.5 |

### Paired NVIDIA GB10 (SM 12.1) nodes connected back-to-back via 200GbE NVIDIA ConnectX-7

One host sent 30 keys per packet (248 bytes) and the other returned 128-byte
BookId replies. Each 10k run sent 16,384 packets. All other runs sent 65,536.
Both NICs reported a 200 Gb/s link, IP MTU 9,000 and active RoCE MTU 4,096.
Physical transmit and receive counters advanced on both ports during each
trial. The reported Gb/s measure application payload after routing.

Both paths used `pinned-mapped`. UDP used batched sockets with 212,992-byte
buffers. RoCE UD registered the mapped ring with the NIC because device
registration or ordering support was unavailable.
No trial reported `gpudirect-device`.

In five 32.768 ms sender intervals at 2 Mpps, UD routed every packet
(60 Mlookup/s). With pacing disabled, the sender offered over 6 Mpps
at the median and the receiver missed about half the sequences. UDP fell
short of the 1 Mpps target. Its p99.9 RTT at that target varied from 1.35
to 36.00 ms across runs. Compare offered rates and loss alongside latency.

Targets are packets/s. Max disables pacing. Ingress loss counts missing
sequences at the application after routing, regardless of where a packet
was dropped. The range in parentheses spans all five trials.

| Mode | Target | Offered Mpps | Routed Mpps | Mlookup/s | Payload Gb/s | Ingress loss % (min–max) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UDP | 10k | 0.0100 | 0.0100 | 0.300 | 0.0198 | 0.000 (0.000–0.000) |
| UD | 10k | 0.0100 | 0.0100 | 0.300 | 0.0198 | 0.000 (0.000–0.000) |
| UDP | 100k | 0.1000 | 0.1000 | 3.000 | 0.1984 | 0.000 (0.000–0.000) |
| UD | 100k | 0.1000 | 0.1000 | 3.000 | 0.1984 | 0.000 (0.000–0.000) |
| UDP | 500k | 0.5000 | 0.4990 | 14.970 | 0.9900 | 0.107 (0.020–2.859) |
| UD | 500k | 0.5000 | 0.5000 | 15.000 | 0.9920 | 0.000 (0.000–0.000) |
| UDP | 1M | 0.8083 | 0.6898 | 20.693 | 1.3685 | 4.800 (0.832–8.771) |
| UD | 1M | 1.0000 | 1.0000 | 30.000 | 1.9840 | 0.000 (0.000–0.000) |
| UDP | 2M | 0.8626 | 0.5818 | 17.454 | 1.1543 | 9.576 (0.330–34.021) |
| UD | 2M | 2.0000 | 2.0000 | 60.000 | 3.9680 | 0.000 (0.000–0.000) |
| UDP | Max | 0.8011 | 0.5611 | 16.833 | 1.1132 | 30.194 (5.191–36.803) |
| UD | Max | 6.0578 | 2.8590 | 85.770 | 5.6722 | 51.367 (48.438–53.058) |

| Mode | Target | Verified echoes | RTT µs | RTT/2 µs |
| --- | ---: | ---: | ---: | ---: |
| UDP | 10k | 16,384 | 1,057.1 / 1,165.3 / 1,241.0 | 528.5 / 582.6 / 620.5 |
| UD | 10k | 16,384 | 33.6 / 46.4 / 226.3 | 16.8 / 23.2 / 113.1 |
| UDP | 100k | 65,536 | 701.3 / 1,125.1 / 1,339.5 | 350.6 / 562.5 / 669.8 |
| UD | 100k | 65,536 | 33.5 / 42.7 / 210.4 | 16.7 / 21.3 / 105.2 |
| UDP | 500k | 65,135 | 701.1 / 1,395.5 / 1,530.9 | 350.6 / 697.7 / 765.5 |
| UD | 500k | 65,536 | 32.8 / 42.7 / 217.6 | 16.4 / 21.3 / 108.8 |
| UDP | 1M | 60,207 | 1,189.8 / 1,714.9 / 1,802.4 | 594.9 / 857.4 / 901.2 |
| UD | 1M | 65,536 | 32.8 / 42.3 / 213.3 | 16.4 / 21.2 / 106.7 |
| UDP | 2M | 44,270 | 921.3 / 1,756.4 / 1,880.8 | 460.7 / 878.2 / 940.4 |
| UD | 2M | 65,536 | 35.5 / 159.3 / 244.5 | 17.7 / 79.6 / 122.2 |
| UDP | Max | 41,727 | 1,033.4 / 1,573.2 / 1,636.2 | 516.7 / 786.6 / 818.1 |
| UD | Max | 31,872 | 366.7 / 412.5 / 458.5 | 183.4 / 206.3 / 229.2 |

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

Each UD endpoint posts 4,096 receive slots. The feed sender submits bursts
of up to 64 packets and polls up to 128 replies at a time. The receiver
allocates its batch buffers before setup. It copies verified BookIds into
one of two registered 256-slot transmit banks and posts a batch with
a signaled tail. While the NIC sends it, the receiver can process the next
GPU batch. A bank becomes reusable only after the matching completion
on the ordered send queue. Idle polls advance completions and the receiver
drains outstanding sends even on a lossy trial. The feed sender waits for
each send batch to complete before reusing its single bank.

UD first attempts to register the `cudaMalloc` receive ring and checks
GPUDirect support and write ordering before reporting `gpudirect-device`.
If registration or ordering support is unavailable it registers portable
mapped pinned memory and reports `pinned-mapped`. On NVIDIA GB10, the CPU
and GPU share physical LPDDR5X memory. The allocation and registration
modes remain distinct. Both paths let CUDA read received packets in place.
The CPU handles completions, launch and echo traffic. UDP also uses
`pinned-mapped` and retains the kernel socket copy.
