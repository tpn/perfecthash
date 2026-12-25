# Loading precompressed sections into CUDA memory

A CUDA consumer can upload a previously compressed array and reconstruct
it in device memory. Examples include the assigned values of a CHM table,
a key column and the ordered keys of a PhDict. The caller selects a
single section and its codec. Existing loaders, file formats and default
raw transfers are unchanged.

**Only use trusted, prevalidated blocks.** Before accepting an artifact,
verify the compressor, format, metadata, exact input bytes and exact
decoded length of every block. For example, at production time, round-trip
each block and compare it against the original section. Preserve the
verified metadata and bytes together. Keep the raw input available.
CUDA treats the expected output size as a scheduling hint. A corrupt,
truncated or misidentified block can overwrite adjacent memory or cause
context loss before any length check can report an error. An untrusted
file needs a separate safe reader.

## Choose a backend

Build with `-DPERFECTHASH_USE_CUDA=ON`. Include
`<PerfectHash/PerfectHashCudaDecompression.h>` and link the CUDA consumer
to `PerfectHash::PerfectHashCuda`. A CPU-only application does not need
this component.

| Backend | Independent block formats | Size limits |
|---|---|---|
| `PhCudaHardware` | `PhCudaDeflate` (raw RFC 1951), `PhCudaLz4` (block), `PhCudaSnappy` (raw block with canonical length prefix) | Both lengths at most the driver limit and 4 MiB |
| `PhCudaNvcomp` | `PhCudaAns`, `PhCudaBitcomp`, `PhCudaCascaded` (nvCOMP low-level API) | At most 64 KiB decoded and 4 MiB compressed |

The hardware implementation requires CUDA 12.8 or newer driver support
and headers that expose the API. It resolves the functions at run time,
checks the algorithm bit and maximum length, and checks hardware
eligibility for the source, destination and result allocations. A nonzero
limit alone does not imply support. For Snappy, save up to the first
four verified bytes of each block in its `SnappyPrefix` metadata and count
the prefix in the compressed size. The plan checks the length varint
against the expected output size without a host mirror and submits
only the tag stream to the hardware. For Deflate, do not include zlib or
gzip headers. For LZ4, do not include a frame header.

For SM decoding on Linux, also set `-DPERFECTHASH_USE_NVCOMP=ON` and set
`NVCOMP_INCLUDE_DIR` to the directory containing `nvcomp/ans.h` if needed.
Use matching nvCOMP headers and `libnvcomp.so.5` (5.3 or later in
the 5.x series). The runtime version must match the header major, minor
and patch versions and use the same CUDA major version. Make the shared
library available to the dynamic loader for the SM tests and at run time.
The first SM request checks the runtime and caches the result, including
an unavailable library. A compatible library stays loaded until process
exit. Restart after changing the runtime.
Preserve codec version, encoding options and integer widths alongside
the blocks. Do not assume cross-version format compatibility.

## Upload a section

Use distinct caller-owned `cudaMalloc` allocations and a dedicated
non-default stream on the current device. The host chunk array records
offset, compressed size excluding padding and exact decoded size, in
bytes. Every input and output chunk starts at a 256-byte boundary.
Output is contiguous, so only the last decoded block may end between
boundaries. Include input padding in the transferred wire size.
For example, these two trusted Deflate blocks occupy 320 and 100
bytes and reconstruct 65,536 and 128 bytes respectively.

```cpp
PH_CUDA_DECOMPRESSION_CHUNK Chunks[] = {
    { 0,   320, 65536, {} },
    { 512, 100,   128, {} }
};
PPH_CUDA_DECOMPRESSION_PLAN Plan = nullptr;
auto Status = PhCudaCreateDecompressionPlan(
    PhCudaHardware, PhCudaDeflate, Chunks, 2,
    DeviceSource, 612, DeviceDestination, 65664, Stream, &Plan);

if (Status == PhCudaDecompressionUnsupported) {
    return UploadRawSection();
}
if (Status != PhCudaDecompressionSuccess) {
    return false;
}
if (cudaMemcpyAsync(DeviceSource, PinnedBlocks, 612,
                    cudaMemcpyHostToDevice, Stream) != cudaSuccess) {
    PhCudaDestroyDecompressionPlan(&Plan);
    return false;
}
Status = PhCudaSubmitDecompression(Plan);
if (Status == PhCudaDecompressionSuccess) {
    // Independent work may run on another stream here.
    Status = PhCudaFinishDecompression(Plan);
}
auto Cleanup = PhCudaDestroyDecompressionPlan(&Plan);
if (Plan) {
    return RetainForCleanup(Plan, Stream, PinnedBlocks,
                            DeviceSource, DeviceDestination);
}
return Status == PhCudaDecompressionSuccess &&
       Cleanup == PhCudaDecompressionSuccess;
```

The example assumes a Boolean upload function and caller-owned buffers.
Here `RetainForCleanup` keeps the plan, stream, pinned host source and
both device buffers alive and returns false. Keep the pinned source
unchanged until the upload completes, even if submission fails. A non-null
handle after destruction means the stream could still be using these
addresses. Only retry destruction, never the decode.
Keep the plan to repeat uploads with the same verified bytes and layout.
The SM backend uploads its descriptors on first submission. Order device
writes before submit on the same stream. Skip the copy if the input is
already resident. Serialize access to each plan and keep its
stream, context and allocations alive until destruction. Stream capture
is unsupported. Finish waits for the stream and checks every reported
length and SM codec status. Only then may the consumer use the result.
Discard a failed result and destroy its plan. An execution error can
indicate loss of the CUDA context. Do not retry work on that context.

## When it helps

Measure the padded transfer, decode and completion against a pinned raw
copy. Charge setup, cold library loading and teardown for a one-time
load. A second device buffer and decoder workspace also cost memory.
Hardware decode can
overlap a busy lookup while still competing for memory bandwidth.
Measure both probe duration and overall wall time.

In the [measurements for #260](https://github.com/tpn/perfecthash/issues/260),
a 128 MiB batch of repeated sparse assignments benefited on a B200.
The original 512 KiB table lost with a fresh plan. High entropy pilot
bytes and random keys are poor candidates. Faster host links and systems
that can read mapped host memory directly can favor raw input. Measure
on the target workload before choosing a path.
