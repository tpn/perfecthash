/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    router.cu

Abstract:

    Keep one exact CompactPilot directory resident across packet batches.
    A warp owns a slot, including the potentially unaligned wire header.

--*/

#include "router.hpp"
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <cuda_runtime.h>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

namespace ingest {
namespace {

using Index = perfecthash::cuda::static_mphf_ref<uint64_t>;

void Check(cudaError_t Error)
{
    if (Error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(Error));
    }
}

void CheckTable(int32_t StatusCode)
{
    if (StatusCode) {
        throw std::runtime_error("CompactPilot status " +
                                 std::to_string(StatusCode));
    }
}

template<class T>
struct Buffer {
    T *Data = nullptr;

    explicit Buffer(size_t Count) { Check(cudaMalloc(&Data, sizeof(T) * Count)); }
    Buffer(const Buffer &) = delete;
    ~Buffer() { cudaFree(Data); }
};

struct Event {
    cudaEvent_t Handle{};
    Event() { Check(cudaEventCreate(&Handle)); }
    Event(const Event &) = delete;
    ~Event() { cudaEventDestroy(Handle); }
};

struct alignas(16) Packed16 {
    uint64_t Key;
    uint32_t BookId;
    uint32_t Pad;
};
static_assert(sizeof(Packed16) == 16);

__global__ void Pack(const uint64_t *Keys, const uint32_t *Rows,
                     Packed16 *Entries, unsigned Count)
{
    const unsigned Pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (Pos < Count) {
        Entries[Pos] = {Keys[Pos], Rows[Pos], 0};
    }
}

// Keep both paths byte-based. The slot base is 8-byte aligned, but
// the first payload byte in an Ethernet/IP/UDP frame is at offset 42.
template<class T>
__device__ T Load(const Slot &Packet, unsigned Offset)
{
    static_assert(sizeof(T) == 8);
    T Value;
    if ((Offset & 7) == 0) {
#if defined(__CUDA_ARCH__) && !defined(_MSC_VER) && CUDART_VERSION >= 12000
        const auto *Ptr = __builtin_assume_aligned(Packet.bytes + Offset, 8);
#else
        const auto *Ptr = Packet.bytes + Offset;
#endif
        memcpy(&Value, Ptr, sizeof(T));
    } else {
        uint64_t Word = 0;
#pragma unroll
        for (unsigned Byte = 0; Byte < 8; ++Byte) {
            Word |= uint64_t(Packet.bytes[Offset + Byte]) << (8 * Byte);
        }
        memcpy(&Value, &Word, sizeof(T));
    }
    return Value;
}

__global__ void Route(Index Slots, const Packed16 *Entries,
                      const Slot *Ring, const Descriptor *Input,
                      Result *Output, unsigned Count)
{
    const unsigned Packet = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned Lane = threadIdx.x % 32;
    if (Packet >= Count) {
        return;
    }
    Descriptor D = Input[Packet];
    Header H{};
    if (D.status == Status::ready && D.payload_len >= sizeof(Header) &&
        unsigned(D.payload_offset) + D.payload_len <= slot_bytes) {
        H = Load<Header>(Ring[Packet], D.payload_offset);
    }
    const bool Valid = H.signature == magic && H.entry_count &&
                       H.entry_count <= max_entries &&
                       D.payload_len == sizeof(Header) + 8 * H.entry_count;
    if (Lane == 0) {
        D.status = Valid ? Status::routed : Status::invalid;
        D.entry_count = Valid ? H.entry_count : 0;
        D.seq_num = H.seq_num;
        Output[Packet].desc = D;
    }
    if (!Valid) {
        return;
    }
    const unsigned Keys = D.payload_offset + sizeof(Header);
    for (unsigned Entry = Lane; Entry < H.entry_count; Entry += 32) {
        const auto Key = Load<uint64_t>(Ring[Packet], Keys + 8 * Entry);
        const auto Pos = Slots.lookup(Key);
        uint32_t Book = book_miss;
        if (Pos < Slots.Count) {
            const Packed16 Item = Entries[Pos];
            if (Item.Key == Key) {
                Book = Item.BookId;
            }
        }
        Output[Packet].books[Entry] = Book;
    }
}

struct Batch {
    Descriptor Input[route_batch_size];
    Result Output[route_batch_size];
};

} // namespace

bool gpu_available()
{
    int Count = 0;
    const auto Error = cudaGetDeviceCount(&Count);
    if (Error == cudaErrorNoDevice || Error == cudaErrorInsufficientDriver) {
        return false;
    }
    Check(Error);
    if (!Count) {
        return false;
    }
    int Pools = 0;
    Check(cudaDeviceGetAttribute(&Pools, cudaDevAttrMemoryPoolsSupported, 0));
    return Pools != 0;
}

struct Router::Impl {
    cudaStream_t Stream{};
    PH_ONLINE_JIT_CUDA_TABLE *Owner = nullptr;
    Index Slots{};
    Buffer<Packed16> Entries;
    Batch *Host = nullptr;
    Batch *Device = nullptr;

    explicit Impl(size_t Count) : Entries(Count) {}

    ~Impl()
    {
        if (Stream) {
            cudaStreamSynchronize(Stream);
            if (Owner) {
                PhOnlineJitReleaseCudaTable(Owner, Stream);
            }
            cudaStreamDestroy(Stream);
        }
        if (Host) {
            cudaFreeHost(Host);
        }
    }

    void Launch(const Slot *Ring, const Descriptor *Input, Result *Output,
                unsigned Count)
    {
        Route<<<(Count + 3) / 4, 128, 0, Stream>>>(
            Slots, Entries.Data, Ring, Input, Output, Count);
        Check(cudaGetLastError());
    }
};

Router::Router(const std::vector<uint64_t> &Directory)
    : impl(std::make_unique<Impl>(Directory.size()))
{
    auto &Gpu = *impl;
    Check(cudaStreamCreateWithFlags(&Gpu.Stream, cudaStreamNonBlocking));
    Check(cudaHostAlloc(&Gpu.Host, sizeof(Batch), cudaHostAllocMapped));
    Check(cudaHostGetDevicePointer(&Gpu.Device, Gpu.Host, 0));
    new (Gpu.Host) Batch{};

    Buffer<uint64_t> Keys(Directory.size());
    Check(cudaMemcpyAsync(Keys.Data, Directory.data(),
                          Directory.size() * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, Gpu.Stream));
    PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Options{};
    Options.SizeOfStruct = sizeof(Options);
    Options.Stream = Gpu.Stream;
    Options.Flags = PH_ONLINE_JIT_CUDA_BUILD_ORDERED_KEYS |
                    PH_ONLINE_JIT_CUDA_BUILD_SLOT_TO_ROW_ID;
    CheckTable(PhOnlineJitCreateTableFromDeviceKeys64Ex(
        Keys.Data, Directory.size(), &Options, &Gpu.Owner));
    PH_ONLINE_JIT_CUDA_DEVICE_TABLE Table{};
    Table.SizeOfStruct = sizeof(Table);
    CheckTable(PhOnlineJitGetCudaDeviceTable(Gpu.Owner, &Table));
    if (!Index::make(Gpu.Slots, Table) || !Table.OrderedKeys ||
        !Table.SlotToRowId || Gpu.Slots.Count != Directory.size()) {
        throw std::runtime_error("Invalid CompactPilot device table");
    }
    Pack<<<(Gpu.Slots.Count + 255) / 256, 256, 0, Gpu.Stream>>>(
        static_cast<const uint64_t *>(Table.OrderedKeys), Table.SlotToRowId,
        Gpu.Entries.Data, Gpu.Slots.Count);
    Check(cudaGetLastError());
    Check(cudaStreamSynchronize(Gpu.Stream));
}

Router::~Router() = default;

void Router::route(const Slot *Device, const Descriptor *Desc, Result *Out,
                   unsigned Count)
{
    if (!Count || Count > route_batch_size) {
        throw std::invalid_argument("Invalid receive batch size");
    }
    // Host owns the mapped descriptors and results outside this launch.
    auto &Gpu = *impl;
    std::memcpy(Gpu.Host->Input, Desc, Count * sizeof(Descriptor));
    Gpu.Launch(Device, Gpu.Device->Input, Gpu.Device->Output, Count);
    Check(cudaStreamSynchronize(Gpu.Stream));
    std::memcpy(Out, Gpu.Host->Output, Count * sizeof(Result));
}

double Router::ceiling_ns(const Slot *Host, const Descriptor *Desc, Result *Out,
                          unsigned Count, unsigned Repeats)
{
    if (!Count || !Repeats) {
        throw std::invalid_argument("Empty device run");
    }
    auto &Gpu = *impl;
    Buffer<Slot> Ring(Count);
    Buffer<Descriptor> Input(Count);
    Buffer<Result> Output(Count);
    Event Begin, End;
    Check(cudaMemcpyAsync(Ring.Data, Host, Count * sizeof(Slot),
                          cudaMemcpyHostToDevice, Gpu.Stream));
    Check(cudaMemcpyAsync(Input.Data, Desc, Count * sizeof(Descriptor),
                          cudaMemcpyHostToDevice, Gpu.Stream));
    Check(cudaMemsetAsync(Output.Data, 0, Count * sizeof(Result), Gpu.Stream));
    Gpu.Launch(Ring.Data, Input.Data, Output.Data, Count);
    Check(cudaEventRecord(Begin.Handle, Gpu.Stream));
    for (unsigned Pass = 0; Pass < Repeats; ++Pass) {
        Gpu.Launch(Ring.Data, Input.Data, Output.Data, Count);
    }
    Check(cudaEventRecord(End.Handle, Gpu.Stream));
    Check(cudaMemcpyAsync(Out, Output.Data, Count * sizeof(Result),
                          cudaMemcpyDeviceToHost, Gpu.Stream));
    Check(cudaStreamSynchronize(Gpu.Stream));
    float Milliseconds = 0;
    Check(cudaEventElapsedTime(&Milliseconds, Begin.Handle, End.Handle));
    return double(Milliseconds) * 1e6;
}

} // namespace ingest
