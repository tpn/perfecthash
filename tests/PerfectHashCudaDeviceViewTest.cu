/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCudaDeviceViewTest.cu

Abstract:

    Probe host-solved CompactPilot tables with inline and precompiled CUDA
    lookups. Verify checked misses using keys outside the original domain.

--*/

#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

namespace Ph = perfecthash::cuda;

constexpr unsigned Items = 3;
constexpr unsigned Threads = 64;
constexpr size_t Count = 513;
constexpr uint32_t Invalid = 0xBAD0BAD0u;

// Trivially copyable, but its assignment template is host-only.
template<class Key>
struct Word {
    Key Bits;
    Word &operator=(const volatile Word &) = delete;

    template<class T>
    __host__ Word &operator=(const T &Other)
    {
        Bits = Other.Bits;
        return *this;
    }
};

template<class Key>
using Split = Ph::static_perfect_map_ref<Key, Word<Key>>;

struct Payload {
    uint32_t Bits;
    uint8_t Tag;

    __host__ __device__ Payload(uint32_t Value = 0, uint8_t Kind = 0)
        : Bits(Value), Tag(Kind) {}

    Payload *operator&() = delete;
    Payload &operator=(const volatile Payload &) = delete;

    template<class T>
    __host__ __device__ Payload &operator=(const T &Other)
    {
        Bits = Other.Bits;
        Tag = uint8_t(Other.Tag + 1);
        return *this;
    }
};

// A derived member can occupy the base class's tail padding.
struct OutputPayload : Payload {
    uint8_t Guard;
};

template<class Key, class Value = Payload>
using Packed = Ph::static_perfect_map_ref<Key, Value, Ph::staging::none, true>;

using Words = uint32_t[2];

#define REQUIRE(Condition)                                               \
    do {                                                                 \
        if (!(Condition)) {                                              \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #Condition); \
            std::exit(1);                                                \
        }                                                                \
    } while (0)

template<class Key, Ph::staging Mode>
__global__
void
ProbeView(
    Split<Key> Map,
    Packed<Key> Pairs,
    Packed<Key, Key> Scalars,
    Packed<Key, Words> Arrays,
    Ph::static_perfect_map_ref<Key, volatile Words> Columns,
    const Key *Probes,
    uint32_t *Output,
    size_t Capacity,
    bool ExpectStaged
    )
{
    extern __shared__ uint32_t Storage[];
    const unsigned Rank = threadIdx.x + blockDim.x *
                          (threadIdx.y + blockDim.y * threadIdx.z);
    const size_t Base = blockIdx.x * Items * Threads + Rank;
    const auto &View = Map.View;
    const bool Staged = View.template load_to_smem<Mode>(
        Storage, Capacity);
    Key Keys[Items]{};
    uint32_t Slots[Items];

    for (unsigned Item = 0; Item < Items; ++Item) {
        const size_t Position = Base + Item * Threads;
        if (Position < Count) {
            Keys[Item] = Probes[Position];
        }
    }

    if (Staged) {
        View.template make_smem_view<Mode>(Storage).lookup_tile(Keys, Slots);
    } else {
        View.lookup_tile(Keys, Slots);
    }

    for (unsigned Item = 0; Item < Items; ++Item) {
        const size_t Position = Base + Item * Threads;
        const Key Value = Keys[Item];
        const uint32_t Slot = Map.View.find(Value);
        const bool Found = Slot != UINT32_MAX;
        const Key Expected = Found ? ~Key(Slot) : Key{42};
        Word<Key> FromSplit{42};
        OutputPayload FromPair{{42, 3}, 91};
        Payload FromBytes{42, 3};
        Key FromScalar = Key{42};
        Words FromArray{42, 17};
        volatile Words FromColumn{42, 17};

        if (Position < Count) {
            const bool Match =
                Staged == ExpectStaged &&
                Slots[Item] == Map.View.lookup(Value) &&
                (!Found || Slots[Item] == Slot) &&
                Map.template try_get<Ph::payload_copy::bytes>(
                    Value, FromSplit) == Found &&
                Pairs.try_get(Value, FromPair) == Found &&
                Pairs.template try_get<Ph::payload_copy::bytes>(
                    Value, FromBytes) == Found &&
                Scalars.try_get(Value, FromScalar) == Found &&
                Arrays.try_get(Value, FromArray) == Found &&
                Columns.try_get(Value, FromColumn) == Found &&
                FromSplit.Bits == Expected &&
                FromPair.Bits == uint32_t(Expected) &&
                FromPair.Tag == (Found ? 8 : 3) && FromPair.Guard == 91 &&
                FromBytes.Bits == uint32_t(Expected) &&
                FromBytes.Tag == (Found ? 7 : 3) &&
                FromScalar == Expected &&
                FromColumn[0] == FromArray[0] &&
                FromColumn[1] == FromArray[1] &&
                FromArray[0] == (Found ? Slot : 42u) &&
                FromArray[1] == (Found ? ~Slot : 17u);
            Output[Position] = Match ? Slot : Invalid;
        }
    }
}

template<class T>
T *
Upload(
    const T *Host,
    size_t Length
    )
{
    T *Device;
    const size_t Bytes = Length * sizeof(T);

    REQUIRE(cudaMalloc(&Device, Bytes) == cudaSuccess);
    REQUIRE(cudaMemcpy(Device, Host, Bytes, cudaMemcpyHostToDevice) ==
            cudaSuccess);
    return Device;
}

template<class Key>
uint8_t *
Build(
    PH_ONLINE_JIT_CONTEXT *Context,
    std::vector<Key> &Keys,
    std::vector<uint32_t> &Expected,
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR &D,
    size_t &Bytes
    )
{
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    constexpr auto Hash = PhOnlineJitHashMulshrolate4RX;
    PH_ONLINE_JIT_CREATE_FLAGS Flags{};
    Flags.CompactPilot = 1;
    const size_t Length = Keys.size();
    size_t Elements;
    uint32_t ElementSize;
    void *Data;
    uint8_t *DeviceData;

    for (size_t Index = 0; Index < Length; ++Index) {
        Keys[Index] = Key(Index * 0x9E3779B97F4A7C15ULL) & (~Key{0} >> 1);
    }
    Keys.back() = ~Key{0};
    if constexpr (sizeof(Key) == 4) {
        REQUIRE(PhOnlineJitCreateTable32Ex(Context, Hash, Keys.data(), Length,
                                           &Flags, &Table) == 0);
        REQUIRE(PhOnlineJitIndex32Batch(Table, Keys.data(), Length,
                                        Expected.data()) == 0);
    } else {
        REQUIRE(PhOnlineJitCreateTable64Ex(Context, Hash, Keys.data(), Length,
                                           &Flags, &Table) == 0);
        REQUIRE(PhOnlineJitIndex64Batch(Table, Keys.data(), Length,
                                        Expected.data()) == 0);
    }
    D.SizeOfStruct = sizeof(D);
    REQUIRE(PhOnlineJitGetCudaTableDescriptor(Table, &D) == 0);
    REQUIRE(PhOnlineJitGetCudaTableData(Table, &Data, &Bytes,
                                        &ElementSize, &Elements) == 0);
    PhOnlineJitReleaseTable(Table);

    DeviceData = Upload(static_cast<uint8_t *>(Data), Bytes);
    PhOnlineJitFreeCudaTableData(Data);
    return DeviceData;
}

template<class Key>
void
Verify(
    PH_ONLINE_JIT_CONTEXT *Context
    )
{
    PH_ONLINE_JIT_CUDA_DEVICE_TABLE Snapshot{};
    auto &D = Snapshot.Descriptor;
    std::vector<Key> Keys(Count), Ordered(Count);
    std::vector<Word<Key>> Values(Count);
    std::vector<typename Packed<Key>::Entry> Entries(Count);
    std::vector<typename Packed<Key, Key>::Entry> ScalarEntries(Count);
    std::vector<typename Packed<Key, Words>::Entry> WordsBySlot(Count);
    Words WordColumn[Count];
    std::vector<uint32_t> Expected(Count), Actual(Count);
    size_t Bytes;
    uint32_t *Output;
    Split<Key> Map;
    Packed<Key> Pairs;
    Packed<Key, Key> Scalars;
    Packed<Key, Words> Arrays;
    Ph::static_perfect_map_ref<Key, volatile Words> Columns;
    Ph::PLAN Plan{};
    const dim3 Block(8, 4, 2);
    constexpr auto Grid = (Count + Items * Threads - 1) / (Items * Threads);
    auto *DeviceData = Build(Context, Keys, Expected, D, Bytes);

    for (size_t Index = 0; Index < Count; ++Index) {
        const uint32_t Slot = Expected[Index];
        REQUIRE(Slot < Count && !Values[Slot].Bits);
        Ordered[Slot] = Keys[Index];
        Values[Slot].Bits = ~Key(Slot);
        Entries[Slot].First = Keys[Index];
        Entries[Slot].Second.Bits = uint32_t(Values[Slot].Bits);
        Entries[Slot].Second.Tag = 7;
        ScalarEntries[Slot] = {Keys[Index], Values[Slot].Bits};
        WordsBySlot[Slot] = {Keys[Index], {Slot, ~Slot}};
        WordColumn[Slot][0] = Slot;
        WordColumn[Slot][1] = ~Slot;

        if (Index & 1) {
            Keys[Index] |= Key{1} << (sizeof(Key) * 8 - 1);
            REQUIRE(Keys[Index] != ~Key{0});
            Expected[Index] = UINT32_MAX;
        }
    }

    auto *DeviceKeys = Upload(Keys.data(), Count);
    auto *DeviceOrdered = Upload(Ordered.data(), Count);
    auto *DeviceValues = Upload(Values.data(), Count);
    auto *DeviceEntries = Upload(Entries.data(), Count);
    auto *DeviceScalars = Upload(ScalarEntries.data(), Count);
    auto *DeviceArrays = Upload(WordsBySlot.data(), Count);
    auto *DeviceColumn = Upload(WordColumn, Count);
    REQUIRE(cudaMalloc(&Output, Count * sizeof(uint32_t)) == cudaSuccess);
    Snapshot.SizeOfStruct = sizeof(Snapshot);
    Snapshot.TableData = DeviceData;
    Snapshot.OrderedKeys = DeviceOrdered;
    REQUIRE(Split<Key>::make(Map, Snapshot, DeviceValues));
    REQUIRE(decltype(Columns)::make(Columns, Snapshot, DeviceColumn));
    Snapshot.OrderedKeys = nullptr;
    REQUIRE(Packed<Key>::make(Pairs, Snapshot, DeviceEntries));
    REQUIRE((Packed<Key, Key>::make(Scalars, Snapshot, DeviceScalars)));
    REQUIRE((Packed<Key, Words>::make(Arrays, Snapshot, DeviceArrays)));

    auto Compare = [&] {
        REQUIRE(cudaGetLastError() == cudaSuccess);
        REQUIRE(cudaMemcpy(Actual.data(), Output, Count * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        REQUIRE(Actual == Expected);
        REQUIRE(cudaMemset(Output, 0xA5, Count * sizeof(uint32_t)) ==
                cudaSuccess);
    };

    REQUIRE(Ph::Prepare(Plan, D, Count, false) == cudaSuccess);
    REQUIRE(Ph::Launch(Plan, DeviceData, DeviceKeys, Output, DeviceOrdered) ==
            cudaSuccess);
    Compare();

    constexpr auto Full = Ph::staging::table;
    constexpr auto Pilots = Ph::staging::pilots;
    const size_t PilotBytes = Map.View.template shared_bytes<Pilots>();
    REQUIRE(Map.View.shared_bytes() == Bytes);
    REQUIRE((Bytes & 3) && (PilotBytes & 3));
    ProbeView<Key, Full><<<Grid, Block, Bytes>>>(
        Map, Pairs, Scalars, Arrays, Columns, DeviceKeys, Output, Bytes, true);
    Compare();
    ProbeView<Key, Pilots><<<Grid, Block, PilotBytes>>>(
        Map, Pairs, Scalars, Arrays, Columns, DeviceKeys, Output, PilotBytes,
        true);
    Compare();
    ProbeView<Key, Full><<<Grid, Block, Bytes + 8>>>(
        Map, Pairs, Scalars, Arrays, Columns, DeviceKeys, Output, Bytes + 8,
        true);
    Compare();
    ProbeView<Key, Full><<<Grid, Block, Bytes - 1>>>(
        Map, Pairs, Scalars, Arrays, Columns, DeviceKeys, Output, Bytes - 1,
        false);
    Compare();

    REQUIRE(cudaFree(Output) == cudaSuccess);
    REQUIRE(cudaFree(DeviceColumn) == cudaSuccess);
    REQUIRE(cudaFree(DeviceArrays) == cudaSuccess);
    REQUIRE(cudaFree(DeviceScalars) == cudaSuccess);
    REQUIRE(cudaFree(DeviceEntries) == cudaSuccess);
    REQUIRE(cudaFree(DeviceValues) == cudaSuccess);
    REQUIRE(cudaFree(DeviceOrdered) == cudaSuccess);
    REQUIRE(cudaFree(DeviceKeys) == cudaSuccess);
    REQUIRE(cudaFree(DeviceData) == cudaSuccess);
}

template<class Key>
struct Collect {
    const Key *Input;
    const Key *Ordered;
    uint32_t Length;
    uint32_t *Restored;
    uint2 *Bag;
    uint32_t *Calls;

    Collect *operator&() = delete;

    __device__ void
    operator()(
        Key Value,
        uint32_t Slot,
        uint32_t Probe,
        uint32_t Position
        ) const
    {
        const bool Match = Slot < Length && Ordered[Slot] == Value;

        atomicAdd(Calls, 1u);
        Restored[Probe] = Match ? Slot : UINT32_MAX;
        Bag[Position] = make_uint2(Input[Probe] == Value ? Probe : Invalid,
                                   Slot);
    }
};

template<class Key, bool SinglePart>
void
VerifyBulk(
    PH_ONLINE_JIT_CONTEXT *Context
    )
{
    constexpr uint32_t Length = SinglePart ? Count : 262144;
    constexpr uint32_t Capacity = (1u << 20) + 1;
    constexpr Key HighBit = Key{1} << (sizeof(Key) * 8 - 1);
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR D{};
    std::vector<Key> Keys(Length), Ordered(Length), Probes(Capacity);
    std::vector<uint32_t> Slots(Length), Restored(Capacity), Expected(Capacity);
    std::vector<uint2> Bag(Capacity);
    size_t TableBytes;
    auto *Table = Build(Context, Keys, Slots, D, TableBytes);
    Ph::static_mphf_ref<Key, Ph::staging::none, SinglePart> View;
    Key *Input;
    uint32_t *Output;
    uint2 *Pairs;

    REQUIRE(decltype(View)::make(View, D, Table));
    REQUIRE((View.NumParts == 1) == SinglePart);
    for (uint32_t Row = 0; Row < Length; ++Row) {
        REQUIRE(Slots[Row] < Length);
        Ordered[Slots[Row]] = Keys[Row];
    }
    auto *DeviceOrdered = Upload(Ordered.data(), Length);
    REQUIRE(cudaMalloc(&Input, Capacity * sizeof(Key)) == cudaSuccess);
    REQUIRE(cudaMalloc(&Output, (Capacity + 1) * sizeof(uint32_t)) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&Pairs, Capacity * sizeof(uint2)) == cudaSuccess);
    const Collect<Key> Emit{Input, DeviceOrdered, Length, Output, Pairs,
                            Output + Capacity};

    REQUIRE(Ph::launch_bulk_lookup(View, Input, 1, 3, nullptr, 0, Emit,
                                   nullptr) == cudaErrorInvalidValue);
    for (unsigned Parts : {1u, 16u, 32u, 64u}) {
        const size_t Limit = Ph::bulk_workspace_bytes<Key>(Capacity, Parts);
        uint8_t *Workspace = nullptr;

        if (Parts != 1) {
            REQUIRE(Limit && cudaMalloc(&Workspace, Limit) == cudaSuccess);
            REQUIRE(Ph::launch_bulk_lookup(View, Input, Capacity, Parts,
                Workspace, Limit - 1, Emit, nullptr) == cudaErrorInvalidValue);
            REQUIRE(Ph::launch_bulk_lookup(View, Input, Capacity, Parts,
                Workspace + 1, Limit, Emit, nullptr) == cudaErrorInvalidValue);
        }
        REQUIRE(Ph::launch_bulk_lookup(View, Input, 0, Parts, nullptr, 0,
                                       Emit, nullptr) == cudaSuccess);

        auto Run = [&](uint32_t Size, unsigned Rate, bool Skew,
                       Ph::bulk_order Order) {
            const size_t Bytes = Ph::bulk_workspace_bytes<Key>(Size, Parts);
            uint64_t Previous = 0;
            uint32_t Calls;

            for (uint32_t I = 0; I < Size; ++I) {
                const uint64_t Mixed = I * 2654435761u;
                const uint32_t Row = Skew ? 0 : uint32_t(Mixed * Length >> 32);
                const bool Hit = Rate == 100 || (Rate == 50 && (I & 1));

                Probes[I] = Hit ? Keys[Row] : HighBit | Key(Row);
                Expected[I] = Hit ? Slots[Row] : UINT32_MAX;
            }
            REQUIRE(Bytes <= Limit);
            REQUIRE(cudaMemcpy(Input, Probes.data(), Size * sizeof(Key),
                               cudaMemcpyHostToDevice) == cudaSuccess);
            REQUIRE(cudaMemset(Output, 0xab, Size * sizeof(uint32_t)) ==
                    cudaSuccess);
            REQUIRE(cudaMemset(Emit.Calls, 0, sizeof(Calls)) == cudaSuccess);
            REQUIRE(cudaMemset(Pairs, 0xff, Size * sizeof(uint2)) ==
                    cudaSuccess);
            REQUIRE(Ph::launch_bulk_lookup(View, Input, Size, Parts, Workspace,
                                           Bytes, Emit, nullptr, Order) ==
                    cudaSuccess);
            REQUIRE(cudaMemcpy(&Calls, Emit.Calls, sizeof(Calls),
                               cudaMemcpyDeviceToHost) == cudaSuccess);
            REQUIRE(Calls == Size);
            REQUIRE(cudaMemcpy(Bag.data(), Pairs, Size * sizeof(uint2),
                               cudaMemcpyDeviceToHost) == cudaSuccess);
            REQUIRE(cudaMemcpy(Restored.data(), Output, Size * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost) == cudaSuccess);

            //
            // Every probe appears exactly once, in nondecreasing bucket
            // order. Check the restored match independently of that order.
            //

            for (uint32_t I = 0; I < Size; ++I) {
                const auto [Probe, Slot] = Bag[I];
                uint64_t Bin = Slot < Length ?
                               uint64_t(Slot) * Parts / Length : 0;

                REQUIRE(Probe < Size && Restored[Probe] == Expected[Probe]);
                Restored[Probe] = Invalid;
                if (Order == Ph::bulk_order::pilot) {
                    uint64_t X = Probes[Probe] ^ View.Seed;

                    X = (X ^ (X >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    X = (X ^ (X >> 27)) * 0x94D049BB133111EBULL;
                    X ^= X >> 31;
                    Bin = ((X >> 32) * Parts) >> 32;
                }
                REQUIRE(Bin >= Previous);
                Previous = Bin;
            }
        };
        for (auto Size : {1u, 31u, 32u, 33u, 4096u, 65537u}) {
            for (bool Skew : {false, true}) {
                for (unsigned Rate : {0u, 50u, 100u}) {
                    Run(Size, Rate, Skew, Ph::bulk_order::slot);
                }
                Run(Size, 100, Skew, Ph::bulk_order::pilot);
            }
        }
        // More than 257 tiles allow late blocks to skip to a checkpoint.
        if (!SinglePart && Parts > 1) {
            Run(Capacity, 50, false, Ph::bulk_order::slot);
            Run(Capacity, 100, true, Ph::bulk_order::pilot);
        }
        REQUIRE(cudaFree(Workspace) == cudaSuccess);
    }
    REQUIRE(cudaFree(Pairs) == cudaSuccess);
    REQUIRE(cudaFree(Output) == cudaSuccess);
    REQUIRE(cudaFree(Input) == cudaSuccess);
    REQUIRE(cudaFree(DeviceOrdered) == cudaSuccess);
    REQUIRE(cudaFree(Table) == cudaSuccess);
}

} // namespace

int
main()
{
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    int Devices = 0;
    const auto Status = cudaGetDeviceCount(&Devices);

    if (Status == cudaErrorNoDevice || Status == cudaErrorInsufficientDriver ||
        (Status == cudaSuccess && Devices == 0)) {
        return 77;
    }
    REQUIRE(Status == cudaSuccess);
    REQUIRE(PhOnlineJitOpen(&Context) == 0);
    Verify<uint32_t>(Context);
    Verify<uint64_t>(Context);
    VerifyBulk<uint32_t, true>(Context);
    VerifyBulk<uint64_t, true>(Context);
    VerifyBulk<uint32_t, false>(Context);
    VerifyBulk<uint64_t, false>(Context);
    PhOnlineJitClose(Context);
    return 0;
}
