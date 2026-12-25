# Checkpoint a resident CompactPilot table

This Linux C++17 example saves selected integer arrays with nvCOMP Bitcomp
and restores them through the PerfectHash CUDA decompression API. It targets
**repeated saves and immediate restores of narrow-range integers**. Pinned
host buffers connect the GPU to eight workers using direct file I/O. The
example uses CUDA cores and requires neither cuFile nor a hardware
decompression engine.

A first save pays for allocations, library initialization and kernel loading.
Small or high-entropy inputs can favor raw storage. Each output is a snapshot
of the same immutable table. The example keeps the producer alive to check
every byte before decoding. Use it to explore a warm workload, not to recover
after a restart or read files from another producer.

## Build and run

Use a little-endian Linux host, a CUDA GPU with memory pool support,
OpenMP for C++ and nvCOMP 5.3 (or a later 5.x release) for the same
CUDA major version as PerfectHash.
Use matching nvCOMP headers and runtime. Set `NVCOMP_INCLUDE_DIR` to the
directory containing `nvcomp.h` and `NVCOMP_LIBRARY` to the full path of
`libnvcomp.so.5`. From the repository root, with a CUDA architecture
appropriate for the GPU, run

```sh
cmake -S . -B build-checkpoint -DCMAKE_BUILD_TYPE=Release \
  -DPERFECTHASH_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DPERFECTHASH_USE_NVCOMP=ON -DPERFECTHASH_ENABLE_TESTS=ON \
  -DBUILD_TESTING=ON -DPERFECTHASH_BUILD_CUDA_CHECKPOINT_EXAMPLE=ON \
  -DNVCOMP_INCLUDE_DIR="$NVCOMP_INCLUDE_DIR" -DNVCOMP_LIBRARY="$NVCOMP_LIBRARY"
cmake --build build-checkpoint --target cpp-cuda-section-checkpoint
ctest --test-dir build-checkpoint -R cpp-cuda-section-checkpoint --output-on-failure
build-checkpoint/bin/cpp-cuda-section-checkpoint first.phc second.phc
build-checkpoint/bin/cpp-cuda-section-checkpoint raw.phc --raw
build-checkpoint/bin/cpp-cuda-section-checkpoint random.phc --random
```

Alternatively, configure this directory directly with `CMAKE_PREFIX_PATH`
pointing at a PerfectHash SDK built with CUDA and nvCOMP enabled. Provide
the same CUDA architecture, nvCOMP paths and build type. Use the same CUDA
toolkit version as the SDK or a newer minor in that major. The executable
links nvCOMP even when using `--raw`, which disables encoding and decoding.

Choose fresh paths on a filesystem supporting 4096-byte aligned `O_DIRECT`.
The self-test uses `TMPDIR` or `/tmp` on such a filesystem. It skips when
no CUDA device, driver or memory pool support is available. Normal runs leave
the named files for inspection. Existing files are never opened for writing.
A successful save includes `fdatasync`. There is no atomic publication or
directory sync.

## What the example checks

1. Generate 4,194,304 distinct 64-bit keys with stride 17, or apply a
   permutation for `--random`. Solve on the GPU with ordered keys and row
   IDs. Copy the resident sections into independent zero-padded allocations
   and look up every key to verify the slot and original row.
2. Store the descriptor and pilots raw. For integer sections of at least
   64 KiB, sample the first 64 KiB. Skip the encoder at byte entropy of
   7.5 bits or higher. The sample is a heuristic. Check all encoder results
   and retain compressed output only if logical bytes divided by the padded
   extent size reaches 1.15. The printed lengths and offsets are in bytes.
3. Read the file back, verify its length and compare the entire index and
   payload, including padding, with the retained image. Only then use the
   producer's known ranges for a fresh decode plan. Never submit unverified
   compressed bytes to the GPU. Poison the destinations before restore and
   compare every logical byte on the device. An invalid output file is
   rejected before saving. Once a save starts, a failure during save or
   device restore prevents further use of the session.
4. The returned section ranges are borrowed from the session. Keep the
   original table and CUDA device alive. Finish reading the restored ranges
   before another restore or session destruction. Reusing the session saves
   allocations at the cost of keeping both the saved and readback images
   in pinned memory, plus device scratch space and output arrays.

## Layout

This example has its own versioned little-endian layout. The 64-byte
`PHCHECK` header records the counts, 64 KiB block size, nvCOMP version,
algorithm and byte totals. A 64-byte record per section gives the name,
absolute offset, logical and padded sizes, element width, codec, numeric
type and chunk range. Each 16-byte chunk entry contains an absolute offset
and two 32-bit lengths for stored and logical data. See `format.hpp`
for field order. The index and every section start on a 4096-byte boundary.
Compressed chunks start on 256-byte boundaries within each section. Raw
chunks are contiguous. The descriptor follows the producing SDK's ABI.

This layout is local to the example. It does not change the PerfectHash
file format, library dependencies or default build.
