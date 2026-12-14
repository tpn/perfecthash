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

#define REQUIRE(Condition)                                                  \
    do {                                                                    \
        if (!(Condition)) {                                                 \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #Condition);    \
            std::exit(1);                                                   \
        }                                                                   \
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
void
Verify(
    PH_ONLINE_JIT_CONTEXT *Context
    )
{
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    PH_ONLINE_JIT_CUDA_DEVICE_TABLE Snapshot{};
    auto &D = Snapshot.Descriptor;
    constexpr auto Hash = PhOnlineJitHashMulshrolate4RX;
    constexpr auto Flags = PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT;
    std::vector<Key> Keys(Count), Ordered(Count);
    std::vector<Word<Key>> Values(Count);
    std::vector<typename Packed<Key>::Entry> Entries(Count);
    std::vector<typename Packed<Key, Key>::Entry> ScalarEntries(Count);
    std::vector<typename Packed<Key, Words>::Entry> WordsBySlot(Count);
    Words WordColumn[Count];
    std::vector<uint32_t> Expected(Count), Actual(Count);
    size_t Bytes;
    size_t Elements;
    uint32_t ElementSize;
    void *Data;
    uint32_t *Output;
    Split<Key> Map;
    Packed<Key> Pairs;
    Packed<Key, Key> Scalars;
    Packed<Key, Words> Arrays;
    Ph::static_perfect_map_ref<Key, volatile Words> Columns;
    Ph::PLAN Plan{};
    const dim3 Block(8, 4, 2);
    constexpr auto Grid = (Count + Items * Threads - 1) / (Items * Threads);

    for (size_t Index = 0; Index < Count; ++Index) {
        Keys[Index] = Key(Index * 0x9E3779B97F4A7C15ULL) & (~Key{0} >> 1);
    }
    Keys.back() = ~Key{0};
    if constexpr (sizeof(Key) == 4) {
        REQUIRE(PhOnlineJitCreateTable32Ex(Context, Hash, Keys.data(), Count,
                                           Flags, &Table) == 0);
        REQUIRE(PhOnlineJitIndex32Batch(Table, Keys.data(), Count,
                                        Expected.data()) == 0);
    } else {
        REQUIRE(PhOnlineJitCreateTable64Ex(Context, Hash, Keys.data(), Count,
                                           Flags, &Table) == 0);
        REQUIRE(PhOnlineJitIndex64Batch(Table, Keys.data(), Count,
                                        Expected.data()) == 0);
    }
    D.SizeOfStruct = sizeof(D);
    REQUIRE(PhOnlineJitGetCudaTableDescriptor(Table, &D) == 0);
    REQUIRE(PhOnlineJitGetCudaTableData(Table, &Data, &Bytes,
                                        &ElementSize, &Elements) == 0);
    PhOnlineJitReleaseTable(Table);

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

    auto *DeviceData = Upload(static_cast<uint8_t *>(Data), Bytes);
    auto *DeviceKeys = Upload(Keys.data(), Count);
    auto *DeviceOrdered = Upload(Ordered.data(), Count);
    auto *DeviceValues = Upload(Values.data(), Count);
    auto *DeviceEntries = Upload(Entries.data(), Count);
    auto *DeviceScalars = Upload(ScalarEntries.data(), Count);
    auto *DeviceArrays = Upload(WordsBySlot.data(), Count);
    auto *DeviceColumn = Upload(WordColumn, Count);
    PhOnlineJitFreeCudaTableData(Data);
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
    PhOnlineJitClose(Context);
    return 0;
}
