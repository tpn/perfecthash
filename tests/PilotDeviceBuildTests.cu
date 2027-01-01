/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotDeviceBuildTests.cu

Abstract:

    Exercise the public CUDA builder with stream-ordered allocations.
    Generate keys and verify all slots and exported columns on the GPU.

--*/

#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define PH_PILOT_COMPACTION_TEST
#include "../src/PerfectHashCuda/PilotMphfCuda.cu"
#undef PH_PILOT_COMPACTION_TEST

namespace {

#define REQUIRE(Condition)                                                  \
    do {                                                                    \
        if (!(Condition)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #Condition); \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while (0)

#define CHECK_CUDA(Call) REQUIRE((Call) == cudaSuccess)

constexpr int32_t Invalid = PH_ONLINE_JIT_CUDA_E_INVALID_ARGUMENT;

template<typename KeyType>
__global__
void
Generate(
    KeyType *Keys,
    uint32_t Count,
    bool Duplicate
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < Count) {
        uint32_t Row = Duplicate && Index == Count - 1 ? 0 : Index;
        uint32_t Value = Row * 0x9e3779b9u;

        //
        // Force repeated low words for full-width 64-bit keys.
        //

        if constexpr (sizeof(KeyType) == 4) {
            Keys[Index] = Value;
        } else {
            Keys[Index] = (uint64_t(Value) << 32) | (Row & 31);
        }
    }
}

template<typename KeyType>
__global__
void
Verify(
    perfecthash::cuda::static_mphf_ref<KeyType> View,
    perfecthash::cuda::static_perfect_map_ref<KeyType, uint32_t> Map,
    const KeyType *Keys,
    uint32_t Count,
    const KeyType *Ordered,
    const uint32_t *Rows,
    uint32_t *Seen,
    uint32_t *Occupied
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < Count) {
        uint32_t Slot = View.lookup(Keys[Index]);
        uint32_t Row = UINT32_MAX;
        uint32_t Raw;

        if (Slot >= Count || (Rows && Rows[Slot] != Index) ||
            (Ordered && Ordered[Slot] != Keys[Index]) ||
            atomicCAS(Seen + Slot, 0u, Index + 1) != 0u) {
            __trap();
        }
        if (Ordered && Rows) {
            if (!Map.try_get(Keys[Index], Row) || Row != Index) {
                __trap();
            }
            if constexpr (sizeof(KeyType) == 8) {
                //
                // Generate() leaves bit five clear. A miss preserves Row.
                //

                if (Map.try_get(Keys[Index] ^ 32u, Row) || Row != Index) {
                    __trap();
                }
            }
        }

        //
        // Widen the lookup limit to bypass the remap and recover raw
        // occupancy from the published pilots.
        //

        View.Count = View.NumParts * View.SlotsPerPart;
        Raw = View.lookup(Keys[Index]);
        if (Raw >= View.Count || atomicCAS(Occupied + Raw, 0u, 1u) != 0u) {
            __trap();
        }
    }
}

//
// With one distinct raw slot per key, occupied overflows and low holes
// have equal counts. Strictly increasing hole indices prove exact order.
// Check unused entries too, since they are part of the packed image.
//

__global__
void
VerifyRemap(
    const uint32_t *Remap,
    const uint32_t *Occupied,
    uint32_t Count,
    uint32_t RemapCount
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t Hole;

    if (Index >= RemapCount) {
        return;
    }
    Hole = Remap[Index];
    if (!Occupied[Count + Index]) {
        if (Hole != 0) {
            __trap();
        }
        return;
    }
    if (Hole >= Count || Occupied[Hole]) {
        __trap();
    }
    while (Index) {
        --Index;
        if (Occupied[Count + Index]) {
            if (Remap[Index] >= Hole) {
                __trap();
            }
            break;
        }
    }
}

struct ALLOCATION {
    void *Address;
    size_t Bytes;
};

enum class FAILURE {
    None,
    Duplicate,
    ResultAllocation,
    WorkspaceAllocation,
    WorkspaceFree,
    ResultFree
};

struct POOL {
    cudaStream_t Stream;
    ALLOCATION Buffers[2];
    unsigned Calls;
    FAILURE Failure;
};

void *
Allocate(
    size_t Bytes,
    size_t Alignment,
    void *Stream,
    void *Context
    )
{
    auto &Pool = *static_cast<POOL *>(Context);
    void *Memory = nullptr;

    REQUIRE(Pool.Stream == Stream && Alignment == 256 && Bytes);
    REQUIRE(Pool.Calls < 2);
    ++Pool.Calls;
    if ((Pool.Calls == 1 && Pool.Failure == FAILURE::ResultAllocation) ||
        (Pool.Calls == 2 && Pool.Failure == FAILURE::WorkspaceAllocation)) {
        return nullptr;
    }
    CHECK_CUDA(cudaMallocAsync(&Memory, Bytes, Pool.Stream));
    if (Pool.Calls == 1) {
        CHECK_CUDA(cudaMemsetAsync(Memory, 0xa5, Bytes, Pool.Stream));
    }
    Pool.Buffers[Pool.Calls - 1] = {Memory, Bytes};
    return Memory;
}

int32_t
Free(
    void *Pointer,
    size_t Bytes,
    size_t Alignment,
    void *Stream,
    void *Context
    )
{
    auto &Pool = *static_cast<POOL *>(Context);
    const bool Result = Pool.Buffers[0].Address == Pointer;
    auto &Buffer = Pool.Buffers[Result ? 0 : 1];
    const auto Failure = Result ? FAILURE::ResultFree : FAILURE::WorkspaceFree;

    REQUIRE(Pool.Stream == Stream && Alignment == 256);
    REQUIRE(Buffer.Address == Pointer && Buffer.Bytes == Bytes);
    CHECK_CUDA(cudaFreeAsync(Pointer, Pool.Stream));
    Buffer = {};
    return Pool.Failure == Failure ? -1 : 0;
}

template<typename KeyType>
void
CheckBuild(
    cudaStream_t BuildStream,
    cudaStream_t ProbeStream,
    uint32_t *Control,
    PCPH_ONLINE_JIT_CUDA_BUILD_FLAGS Flags,
    PCPH_ONLINE_JIT_CUDA_BUILD_FLAGS CallerFlags,
    FAILURE Failure = FAILURE::None,
    uint32_t Count = 262147
    )
{
    const uint32_t Blocks = (Count + 255) / 256;
    const bool Duplicate = Failure == FAILURE::Duplicate;
    const bool FailRelease = Failure == FAILURE::ResultFree;
    const unsigned Calls = Failure == FAILURE::ResultAllocation ? 1 : 2;
    POOL Pool{};
    PH_ONLINE_JIT_CUDA_MEMORY_RESOURCE Resource{
        sizeof(Resource), 0, &Pool, Allocate, Free
    };
    PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Options{};
    PH_ONLINE_JIT_CUDA_TABLE *Owner = nullptr;
    PH_ONLINE_JIT_CUDA_DEVICE_TABLE Table{};
    KeyType *Keys;
    uint32_t *Seen;
    int32_t Status;

    Pool.Stream = BuildStream;
    Pool.Failure = Failure;
    Options.SizeOfStruct = sizeof(Options);
    Options.Stream = BuildStream;
    Options.Flags = *Flags;
    Options.HostControl = Control;
    Options.Resource = Control ? &Resource : nullptr;

    CHECK_CUDA(cudaMallocAsync(&Keys, Count * sizeof(*Keys), BuildStream));
    Generate<<<Blocks, 256, 0, BuildStream>>>(Keys, Count, Duplicate);
    CHECK_CUDA(cudaGetLastError());
    if (CallerFlags->OrderedKeys) {
        CHECK_CUDA(cudaMallocAsync(&Options.OrderedKeys,
                                    Count * sizeof(*Keys), BuildStream));
    }
    if (CallerFlags->SlotToRowId) {
        CHECK_CUDA(cudaMallocAsync(&Options.SlotToRowId,
                                    Count * sizeof(uint32_t), BuildStream));
    }
    if constexpr (sizeof(KeyType) == 4) {
        Status = PhOnlineJitCreateTableFromDeviceKeys32Ex(Keys, Count,
                                                          &Options, &Owner);
    } else {
        Status = PhOnlineJitCreateTableFromDeviceKeys64Ex(Keys, Count,
                                                          &Options, &Owner);
    }
    Resource = {};
    if (Failure != FAILURE::None && !FailRelease) {
        REQUIRE(!Owner);
        if (Duplicate) {
            REQUIRE(Status == PH_ONLINE_JIT_CUDA_E_DUPLICATE_KEYS);
        } else if (Failure == FAILURE::WorkspaceFree) {
            REQUIRE(Status == PH_ONLINE_JIT_CUDA_E_RUNTIME);
        } else {
            REQUIRE(Status == PH_ONLINE_JIT_CUDA_E_OUT_OF_MEMORY);
        }
        CHECK_CUDA(cudaFreeAsync(Keys, BuildStream));
    } else {
        perfecthash::cuda::static_mphf_ref<KeyType> View;
        perfecthash::cuda::static_perfect_map_ref<KeyType, uint32_t> Map{};
        uint32_t RemapCount;
        size_t Bytes;

        REQUIRE(!Status && Owner);
        REQUIRE(PhOnlineJitGetCudaDeviceTable(Owner, &Table) == Invalid);
        Table.SizeOfStruct = sizeof(Table);
        REQUIRE(!PhOnlineJitGetCudaDeviceTable(Owner, &Table));
        REQUIRE(Table.Descriptor.Info.NumberOfKeys == Count);
        REQUIRE(bool(Table.OrderedKeys) == Flags->OrderedKeys);
        REQUIRE(bool(Table.SlotToRowId) == Flags->SlotToRowId);
        REQUIRE(!Options.OrderedKeys ||
                Options.OrderedKeys == Table.OrderedKeys);
        REQUIRE(!Options.SlotToRowId ||
                Options.SlotToRowId == Table.SlotToRowId);
        REQUIRE(View.make(View, Table));
        REQUIRE((View.NumParts > 1) == (Count >= 262144));
        REQUIRE(Map.make(Map, Table, Table.SlotToRowId) ==
                (Flags->OrderedKeys && Flags->SlotToRowId));

        //
        // Creation has finished reading the input and publishing all
        // outputs. Release must use the stream of the final consumer.
        //

        RemapCount = Table.Descriptor.RemapCount;
        Bytes = (2 * size_t(Count) + RemapCount) * sizeof(*Seen);
        CHECK_CUDA(cudaMallocAsync(&Seen, Bytes, ProbeStream));
        CHECK_CUDA(cudaMemsetAsync(Seen, 0, Bytes, ProbeStream));
        Verify<<<Blocks, 256, 0, ProbeStream>>>(
            View, Map, Keys, Count,
            static_cast<const KeyType *>(Table.OrderedKeys),
            Table.SlotToRowId, Seen, Seen + Count
        );
        CHECK_CUDA(cudaGetLastError());
        VerifyRemap<<<(RemapCount + 255) / 256, 256, 0, ProbeStream>>>(
            View.Remap, Seen + Count, Count, RemapCount
        );
        CHECK_CUDA(cudaGetLastError());
        Pool.Stream = ProbeStream;
        Status = PhOnlineJitReleaseCudaTable(Owner, ProbeStream);
        REQUIRE(Status == (FailRelease ? PH_ONLINE_JIT_CUDA_E_RELEASE : 0));
        CHECK_CUDA(cudaFreeAsync(Seen, ProbeStream));
        CHECK_CUDA(cudaFreeAsync(Keys, ProbeStream));
    }
    REQUIRE(!Pool.Buffers[0].Address && !Pool.Buffers[1].Address);
    REQUIRE(Pool.Calls == (Control ? Calls : 0));
    if (Options.OrderedKeys) {
        CHECK_CUDA(cudaFreeAsync(Options.OrderedKeys, ProbeStream));
    }
    if (Options.SlotToRowId) {
        CHECK_CUDA(cudaFreeAsync(Options.SlotToRowId, ProbeStream));
    }
    CHECK_CUDA(cudaStreamSynchronize(ProbeStream));
    CHECK_CUDA(cudaStreamSynchronize(BuildStream));
}

__global__
void
VerifyWide(
    perfecthash::cuda::device_view128 View,
    const PH_KEY128 *Keys,
    const uint32_t *Rows,
    uint32_t Count
    )
{
    uint32_t Row = blockIdx.x * blockDim.x + threadIdx.x;
    PH_KEY128 Key;
    uint32_t Slot;

    if (Row >= Count) {
        return;
    }
    Key = Keys[Row];
    if (!View.Projection.Plan.Seed) {
        const auto Mask = View.Projection.Plan.Mask;
        uint64_t Expected = 0;
        unsigned Target = 0;

        for (unsigned Bit = 0; Bit < 128; ++Bit) {
            const auto Word = Bit < 64 ? Key.Low : Key.High;
            const auto Select = Bit < 64 ? Mask.Low : Mask.High;
            const auto Offset = Bit % 64;
            if ((Select >> Offset) & 1) {
                Expected |= ((Word >> Offset) & 1) << Target;
                ++Target;
            }
        }
        if (View.Projection.project(Key) != Expected) {
            __trap();
        }
    } else if (View.Projection.Plan.Mask.Low == UINT64_MAX) {
        const auto Expected = Key.Low ^ (Key.High * 0x9e3779b97f4a7c15ULL);
        if (View.Projection.project(Key) != Expected) {
            __trap();
        }
    }
    Slot = View.find128(Key);
    if (Slot >= Count || Rows[Slot] != Row) {
        __trap();
    }
    Key.High ^= 1ULL << 63;
    if (View.find128(Key) != UINT32_MAX) {
        __trap();
    }
    Key = Keys[Row];
    Key.Low ^= 1ULL << 63;
    if (View.find128(Key) != UINT32_MAX) {
        __trap();
    }
}

void
CheckWide(
    cudaStream_t Stream
    )
{
    constexpr uint32_t Count = 259;
    PH_KEY128 Host[Count];
    PH_KEY128 *Keys;
    PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Options = {};
    PH_ONLINE_JIT_CUDA_TABLE *Owner = nullptr;
    PH_ONLINE_JIT_CUDA_DEVICE_TABLE Table = {};
    perfecthash::cuda::device_view128 View = {};
    perfecthash::cuda::device_view<uint64_t> Legacy = {};
    PH_DOWNSIZE_PLAN128 Plans[] = {
        {{0xff, 1}, 0, 8, 32},
        {{0xff, 0x5555555555555554ULL}, 0, 8, 64},
        {{UINT64_MAX, 0}, 0, 64, 64},
        {{UINT64_MAX, 0}, PH_ONLINE_JIT_PILOT_FOLD_MULTIPLIER, 64, 64},
        {{0, 0}, 42, 0, 64}
    };
    PH_DOWNSIZE_PLAN128 Collision = {{0xff, 0}, 0, 8, 32};
    PH_DOWNSIZE_PLAN128 Fold = {{0, 0}, 42, 0, 32};
    PH_KEY128 Pair[] = {{6742, 0}, {41951, 0}};

    for (uint32_t Row = 0; Row < Count; ++Row) {
        // Rows 0 and 256 have the same selected low bits. The sparse
        // plan must move high bit 26 to distinguish these two rows.
        const uint64_t Upper = Row >> 8;
        Host[Row] = {Row, 0x20010db800000000ULL | (Upper << 26) | Upper};
    }
    Options.SizeOfStruct = sizeof(Options);
    Options.Stream = Stream;
    Options.Flags.SlotToRowId = 1;
    Table.SizeOfStruct = sizeof(Table);
    CHECK_CUDA(cudaMallocAsync(&Keys, sizeof(Host), Stream));
    CHECK_CUDA(cudaMemcpyAsync(Keys, Host, sizeof(Host),
                               cudaMemcpyHostToDevice, Stream));
    for (const auto &Plan : Plans) {
        REQUIRE(!PhOnlineJitCreateTableFromDeviceKeys128Ex(
            Keys, Count, &Plan, &Options, &Owner));
        REQUIRE(!PhOnlineJitGetCudaDeviceTable(Owner, &Table));
        REQUIRE(!decltype(Legacy)::make(Legacy, Table));
        REQUIRE(decltype(View)::make(View, Table));
        VerifyWide<<<3, 128, 0, Stream>>>(View, Keys, Table.SlotToRowId, Count);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaStreamSynchronize(Stream));
        Table.Descriptor.MoveMask[3]++;
        REQUIRE(!decltype(View)::make(View, Table));
        REQUIRE(View.Projection.Plan.LowBits == Plan.LowBits);
        REQUIRE(!PhOnlineJitReleaseCudaTable(Owner, Stream));
    }
    //
    // Always build the verification column, but only use caller storage
    // when explicitly requested. A stale pointer may name a narrower array.
    //

    CHECK_CUDA(cudaMallocAsync(&Options.OrderedKeys, sizeof(Host), Stream));
    REQUIRE(PhOnlineJitCreateTableFromDeviceKeys128Ex(
        Keys, Count, &Plans[0], &Options, &Owner) == Invalid);
    REQUIRE(!Owner);
    Options.Flags.OrderedKeys = 1;
    REQUIRE(!PhOnlineJitCreateTableFromDeviceKeys128Ex(
        Keys, Count, &Plans[0], &Options, &Owner));
    REQUIRE(!PhOnlineJitGetCudaDeviceTable(Owner, &Table));
    REQUIRE(Table.OrderedKeys == Options.OrderedKeys);
    REQUIRE(decltype(View)::make(View, Table));
    VerifyWide<<<3, 128, 0, Stream>>>(View, Keys, Table.SlotToRowId, Count);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaStreamSynchronize(Stream));
    REQUIRE(!PhOnlineJitReleaseCudaTable(Owner, Stream));
    CHECK_CUDA(cudaFreeAsync(Options.OrderedKeys, Stream));
    Options.OrderedKeys = nullptr;
    Options.Flags.OrderedKeys = 0;

    REQUIRE(PhOnlineJitCreateTableFromDeviceKeys128Ex(
        Keys, Count, &Collision, &Options, &Owner) ==
        PH_ONLINE_JIT_CUDA_E_DUPLICATE_KEYS);
    REQUIRE(!Owner);
    // The folds differ above bit 31 but both end in 0x9e9d221e.
    REQUIRE(PhFoldKey128(Pair[0], Fold.Seed) == 0x6f2088bb9e9d221eULL);
    REQUIRE(PhFoldKey128(Pair[1], Fold.Seed) == 0xe87b89ad9e9d221eULL);
    CHECK_CUDA(cudaMemcpyAsync(Keys, Pair, sizeof(Pair),
                               cudaMemcpyHostToDevice, Stream));
    REQUIRE(PhOnlineJitCreateTableFromDeviceKeys128Ex(
        Keys, 2, &Fold, &Options, &Owner) ==
        PH_ONLINE_JIT_CUDA_E_DUPLICATE_KEYS);
    REQUIRE(!Owner);
    Collision.LowBits++;
    REQUIRE(PhOnlineJitCreateTableFromDeviceKeys128Ex(
        Keys, Count, &Collision, &Options, &Owner) == Invalid);
    REQUIRE(!Owner);
    CHECK_CUDA(cudaFreeAsync(Keys, Stream));
}

//
// The public builder cannot inject a broken solver bitmap. Exercise the
// same private kernels directly. Bit 31 of the first word can hold an
// overflow. An entirely empty low range forces the dense scatter path.
//

void
CheckOccupancy(
    cudaStream_t Stream
    )
{
    constexpr uint32_t Dense = 3 * 1024;
    const struct {
        uint32_t Count;
        uint32_t Capacity;
        uint32_t First;
        uint32_t Second;
        uint32_t Expected;
    } Cases[] = {
        {31, 3, 0xfffffffeu, 0, PhPilotCudaSuccess},
        {31, 3, 0x7ffffffeu, 0, PhPilotCudaInvariantFailed},
        {31, 3, 0x7ffffffeu, 4, PhPilotCudaInvariantFailed},
        {31, 3, 0xffffffffu, 3, PhPilotCudaInvariantFailed},
        {31, 3, 0u, 0, PhPilotCudaInvariantFailed},
        {Dense, Dense, 0, 0, PhPilotCudaSuccess},
        {Dense, Dense - 1, 0, 0, PhPilotCudaInvariantFailed}
    };
    struct BUFFERS {
        TILE_CONTROL Control[2];
        TILE_STATE States[4];
        alignas(16) uint32_t Occupied[2 * Dense / 32];
        uint32_t Status;
        uint32_t Holes[Dense + 1];
        uint32_t Remap[Dense + 1];
    };
    BUFFERS *Device;
    SOLVER Solver = {};

    CHECK_CUDA(cudaMalloc(&Device, sizeof(*Device)));
    Solver.Status = &Device->Status;
    Solver.Occupied = Device->Occupied;
    for (const auto &Case : Cases) {
        BUFFERS Host = {};
        uint32_t Tiles = Case.Count == Dense ? 3 : 1;
        uint32_t Index;

        Solver.Count = Case.Count;
        Solver.TotalSlots = Case.Count + Case.Capacity;
        Host.Occupied[0] = Case.First;
        Host.Occupied[1] = Case.Second;
        if (Case.Count == Dense) {
            for (Index = 0; Index < Case.Capacity; Index++) {
                uint32_t Slot = Dense + Index;

                Host.Occupied[Slot >> 5] |= 1u << (Slot & 31);
            }
        }
        Host.Holes[Case.Capacity] = Host.Remap[Case.Capacity] = UINT32_MAX;
        CHECK_CUDA(cudaMemcpyAsync(Device, &Host, sizeof(Host),
                                   cudaMemcpyHostToDevice, Stream));
        CompactHoles<<<1, Threads, 0, Stream>>>(
            Solver, Device->Control, Device->States, Device->Holes
        );
        CHECK_CUDA(cudaGetLastError());
        ResolveRemap<<<Tiles, Threads, 0, Stream>>>(
            Solver, Device->Control + 1, Device->States + 1,
            &Device->Control[0].Total, Device->Holes, Device->Remap
        );
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(&Host, Device, sizeof(Host),
                                   cudaMemcpyDeviceToHost, Stream));
        CHECK_CUDA(cudaStreamSynchronize(Stream));
        REQUIRE(Host.Status == Case.Expected);
        REQUIRE(Host.Holes[Case.Capacity] == UINT32_MAX);
        REQUIRE(Host.Remap[Case.Capacity] == UINT32_MAX);
        if (Case.Count == Dense && Case.Expected == PhPilotCudaSuccess) {
            for (Index = 0; Index < Dense; Index++) {
                REQUIRE(Host.Holes[Index] == Index);
                REQUIRE(Host.Remap[Index] == Index);
            }
        }
    }
    CHECK_CUDA(cudaFree(Device));
}

void
CheckArguments(
    cudaStream_t Stream
    )
{
    uint32_t *Keys;
    uint32_t Host = 0;
    cudaGraph_t Graph;
    PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Options{};
    PH_ONLINE_JIT_CUDA_MEMORY_RESOURCE Resource{};
    PH_ONLINE_JIT_CUDA_TABLE *Owner = nullptr;
    auto Reject = [&](const uint32_t *Input, uint64_t Count = 1) {
        auto Status = PhOnlineJitCreateTableFromDeviceKeys32Ex(
            Input, Count, &Options, &Owner
        );
        REQUIRE(Status == Invalid && !Owner);
    };

    CHECK_CUDA(cudaMallocAsync(&Keys, sizeof(*Keys), Stream));
    CHECK_CUDA(cudaMemsetAsync(Keys, 0, sizeof(*Keys), Stream));
    Reject(Keys);
    Options.SizeOfStruct = sizeof(Options);
    Options.Stream = Stream;
    Reject(nullptr);
    Reject(Keys, 0);
    Reject(Keys, uint64_t(UINT32_MAX) + 1);
    Reject(&Host);
    Options.Flags.Unused = 1;
    Reject(Keys);
    Options.Flags.Unused = 0;
    Options.Flags.OrderedKeys = 1;
    Options.Flags.SlotToRowId = 1;
    Options.Resource = &Resource;
    Reject(Keys);
    Resource.SizeOfStruct = sizeof(Resource);
    Resource.AllocAsync = Allocate;
    Reject(Keys);
    Options.Resource = nullptr;
    Options.HostControl = &Host;
    Reject(Keys);
    Options.HostControl = nullptr;
    Options.OrderedKeys = Keys;
    Reject(Keys);
    Options.OrderedKeys = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(Stream,
                                       cudaStreamCaptureModeThreadLocal));
    Reject(Keys);
    CHECK_CUDA(cudaStreamEndCapture(Stream, &Graph));
    CHECK_CUDA(cudaGraphDestroy(Graph));
    REQUIRE(!PhOnlineJitCreateTableFromDeviceKeys32Ex(Keys, 1, &Options,
                                                     &Owner));
    CHECK_CUDA(cudaStreamBeginCapture(Stream,
                                       cudaStreamCaptureModeThreadLocal));
    REQUIRE(PhOnlineJitReleaseCudaTable(Owner, Stream) == Invalid);
    CHECK_CUDA(cudaStreamEndCapture(Stream, &Graph));
    CHECK_CUDA(cudaGraphDestroy(Graph));
    REQUIRE(!PhOnlineJitReleaseCudaTable(Owner, Stream));

    //
    // Finish the writes on the nonblocking stream before switching to
    // the default stream selected by NULL options.
    //

    CHECK_CUDA(cudaStreamSynchronize(Stream));
    REQUIRE(!PhOnlineJitCreateTableFromDeviceKeys32Ex(Keys, 1, nullptr,
                                                     &Owner));
    REQUIRE(!PhOnlineJitReleaseCudaTable(Owner, nullptr));
    CHECK_CUDA(cudaStreamSynchronize(nullptr));
    CHECK_CUDA(cudaFreeAsync(Keys, Stream));
}

} // namespace

int
main()
{
    int Devices = 0;
    int MemoryPools;
    cudaStream_t Stream;
    cudaStream_t Probe;
    uint32_t *Control;
    PH_ONLINE_JIT_CUDA_BUILD_FLAGS None{};
    PH_ONLINE_JIT_CUDA_BUILD_FLAGS Both{};
    PH_ONLINE_JIT_CUDA_BUILD_FLAGS Modes[4]{};
    uint32_t Count;
    const uint32_t Boundaries[] = {
        2047, 2048, 2049, 65535, 65536, 65537,
        262143, 262144, 786432, 786433, 2097153
    };
    cudaError_t Result = cudaGetDeviceCount(&Devices);

    if (Result == cudaErrorNoDevice || Result == cudaErrorInsufficientDriver ||
        (Result == cudaSuccess && !Devices)) {
        return 77;
    }
    CHECK_CUDA(Result);
    CHECK_CUDA(cudaDeviceGetAttribute(&MemoryPools,
                                      cudaDevAttrMemoryPoolsSupported, 0));
    if (!MemoryPools) {
        return 77;
    }
    CHECK_CUDA(cudaStreamCreateWithFlags(&Stream, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithFlags(&Probe, cudaStreamNonBlocking));
    CHECK_CUDA(cudaHostAlloc(&Control, sizeof(*Control), cudaHostAllocMapped));

    None.OrderedKeys = 0;
    Both.OrderedKeys = 1;
    Both.SlotToRowId = 1;
    CheckOccupancy(Stream);
    CheckArguments(Stream);
    CheckWide(Stream);
    for (Count = 1; Count <= 64; ++Count) {
        CheckBuild<uint32_t>(Stream, Probe, Control, &Both, &None,
                             FAILURE::None, Count);
    }
    for (uint32_t Boundary : Boundaries) {
        CheckBuild<uint64_t>(Stream, Probe, Control, &Both, &None,
                             FAILURE::None, Boundary);
    }
    Modes[0] = None;
    Modes[1].OrderedKeys = 1;
    Modes[2].SlotToRowId = 1;
    Modes[3] = Both;
    for (const auto &Flags : Modes) {
        CheckBuild<uint32_t>(Stream, Probe, Control, &Flags, &None);
        CheckBuild<uint64_t>(Stream, Probe, nullptr, &Flags, &None);
        CheckBuild<uint32_t>(Stream, Probe, nullptr, &Both, &Flags);
        CheckBuild<uint64_t>(Stream, Probe, Control, &Both, &Flags);
    }
    CheckBuild<uint32_t>(Stream, Probe, Control, &Both, &None, FAILURE::Duplicate);
    CheckBuild<uint64_t>(Stream, Probe, Control, &Both, &None, FAILURE::Duplicate);
    CheckBuild<uint32_t>(Stream, Probe, Control, &Both, &None,
                         FAILURE::ResultAllocation);
    CheckBuild<uint64_t>(Stream, Probe, Control, &Both, &None,
                         FAILURE::WorkspaceAllocation);
    CheckBuild<uint32_t>(Stream, Probe, Control, &Both, &None,
                         FAILURE::WorkspaceFree);

    //
    // A failing free callback consumes the handle. Never retry release.
    //

    CheckBuild<uint64_t>(Stream, Probe, Control, &Both, &None, FAILURE::ResultFree);

    CHECK_CUDA(cudaFreeHost(Control));
    CHECK_CUDA(cudaStreamDestroy(Probe));
    CHECK_CUDA(cudaStreamDestroy(Stream));
    return 0;
}
