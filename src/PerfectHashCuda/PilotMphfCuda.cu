/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotMphfCuda.cu

Abstract:

    Construct CompactPilot tables from host or resident keys. Each round
    proposes pilots against an immutable snapshot and resolves competing
    proposals before placing any keys. Many blocks can work on the same
    part without requiring a cooperative launch. Post-solve compaction
    uses a separate pair of ordered tile scans.

--*/

#include <assert.h>
#include <algorithm>
#include <new>
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#if CUDART_VERSION >= 12000
#include <cuda/atomic>
#endif
#include <cub/version.cuh>
#include "PilotMphfCuda.cuh"

#ifdef PH_R11_EXPORT
#include "R11Cuda.cuh"
#include <PerfectHash/PerfectHashOnlineJit.h>
#else
#define PERFECT_HASH_CUDA_PILOT_BUILD
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#undef PERFECT_HASH_CUDA_PILOT_BUILD
#endif

#ifdef PH_CUDA_PILOT_LOCALITY
#define PH_CU
#include <PerfectHash/PerfectHashCudaLocality.h>
// Use the pilot solver's linear index helper below.
#undef ThreadIndex
#endif

#ifdef _WIN32
#include <sal.h>
#else
#include <PerfectHash/no_sal2.h>
#endif

//
// The packed table and any library-owned columns share an allocation.
// Caller-supplied columns and the allocator context are borrowed. The
// owner retains no reference to the stream used for construction.
//

struct _PH_ONLINE_JIT_CUDA_TABLE {
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Descriptor;
    PH_ONLINE_JIT_CUDA_MEMORY_RESOURCE Resource;
    int Device;
    uint8_t *Data;
    size_t Bytes;
    void *OrderedKeys;
    uint32_t *SlotToRowId;
};

namespace {

static_assert(sizeof(size_t) >= 8, "CUDA workspace requires 64-bit offsets");

constexpr uint32_t Empty = UINT32_MAX;
constexpr uint32_t AllLanes = UINT32_MAX;
constexpr uint32_t Threads = 256;
constexpr uint32_t MaxDegree = 64;
constexpr uint32_t Groups = 10;
constexpr uint32_t RoundLimit = 192;
constexpr uint32_t BucketMask = (1u << 18) - 1;
constexpr uint64_t Golden = 0x9E3779B97F4A7C15ULL;

static_assert(RoundLimit < 255, "Reserve the empty owner sentinel");

typedef struct _PROPOSAL {
    uint32_t Bucket;
    uint32_t Pilot;
    uint32_t Evict;
} PROPOSAL;

typedef struct _SOLVER {
    uint32_t Count;
    uint32_t Parts;
    uint32_t Buckets;
    uint32_t Slots;
    uint32_t TotalBuckets;
    uint32_t BeginBucket;
    uint32_t EndBucket;
    size_t TotalSlots;
    uint64_t *Hashes;
    uint32_t *Offsets;
    uint32_t *Owners;
    uint32_t *Occupied;
    uint32_t *Claims;
    uint32_t *Victims;
    uint32_t *Work;
    uint32_t *Next;
    uint32_t *Pending;
    uint32_t *Degrees;
    uint32_t *Starts;
    uint32_t *Ordered;
    uint32_t *Status;
    PROPOSAL *Proposals;
    uint8_t *Pilots;
} SOLVER;

//
// Only the word containing Count can contribute to both scans. Below
// Count, compact the zero bits. Above it, pair the set bits with holes
// of the same rank. The two scans share no state until the gather.
//

constexpr uint32_t WordsPerThread = 8;
constexpr uint32_t LowTileWords = Threads * WordsPerThread;
constexpr uint32_t HighTileWords = Threads / 8;
typedef unsigned long long TILE_STATE;
#if CUDART_VERSION >= 12000
typedef cuda::atomic_ref<TILE_STATE, cuda::thread_scope_device> TILE_REF;
#endif

typedef struct _TILE_CONTROL {
    TILE_STATE Prefix;
    uint32_t Next;
    uint32_t Total;
} TILE_CONTROL;

__device__ __forceinline__
uint32_t
NextTile(
    _Inout_ TILE_CONTROL *Control
    )
{
    __shared__ uint32_t Tile;

    //
    // Claim in execution order. A waiting block can only depend on
    // blocks that have already started, regardless of grid scheduling.
    //

    if (!threadIdx.x) {
        Tile = atomicAdd(&Control->Next, 1u);
    }
    __syncthreads();
    return Tile;
}

//
// One warp advances from a recent prefix through contiguous ready
// aggregates. Publish every 32nd prefix to bound redundant work on
// large grids. The high word is the next tile, so atomicMax cannot
// move the checkpoint backwards. Each atomic contains its entire
// payload. No other data is consumed through a ready flag.
//

__device__ __forceinline__
uint32_t
LookAhead(
    _Inout_ TILE_CONTROL *Control,
    _Inout_ TILE_STATE *States,
    _In_ uint32_t Tile,
    _In_ uint32_t Total
    )
{
    uint32_t Lane = threadIdx.x & 31;
    TILE_STATE Prefix = 0;
    uint32_t First;
    uint32_t Sum;

    if (!Lane) {
        if (Tile >= 32) {
            Prefix = atomicMax(&Control->Prefix, 0ULL);
        }
#if CUDART_VERSION >= 12000
        TILE_REF(States[Tile]).store((1ULL << 32) | Total,
                                     cuda::memory_order_relaxed);
#else
        atomicExch(States + Tile, (1ULL << 32) | Total);
#endif
    }
    Prefix = __shfl_sync(AllLanes, Prefix, 0);

    //
    // Discard a checkpoint beyond our tile if publication raced ahead.
    //

    if ((Prefix >> 32) > Tile) {
        Prefix = 0;
    }
    First = (uint32_t)(Prefix >> 32);
    Sum = (uint32_t)Prefix;
    while (First < Tile) {
        uint32_t Index = First + Lane;
#if __CUDA_ARCH__ < 800
        uint32_t Delta;
#endif
#if CUDART_VERSION >= 12000
        TILE_STATE State = Index < Tile ?
            TILE_REF(States[Index]).load(cuda::memory_order_relaxed) : 0;
#else
        TILE_STATE State = Index < Tile ? atomicAdd(States + Index, 0ULL) : 0;
#endif
        uint32_t Ready = __ballot_sync(AllLanes, State != 0);
        uint32_t Run = Ready & (~Ready - 1u);
        uint32_t Value = (Run & (1u << Lane)) ? (uint32_t)State : 0;

#if __CUDA_ARCH__ >= 800
        Sum += __reduce_add_sync(AllLanes, Value);
#else
        for (Delta = 16; Delta; Delta >>= 1) {
            Value += __shfl_xor_sync(AllLanes, Value, Delta);
        }
        Sum += Value;
#endif
        First += __popc(Run);
    }
    if (!Lane && !((Tile + 1) & 31)) {
        atomicMax(&Control->Prefix,
                  ((TILE_STATE)(Tile + 1) << 32) | (Sum + Total));
    }
    return Sum;
}

__global__
void
CompactHoles(
    _In_ SOLVER Solver,
    _Inout_ TILE_CONTROL *Low,
    _Inout_ TILE_STATE *States,
    _Out_ uint32_t *Holes
    )
{
    typedef cub::BlockScan<uint32_t, Threads> SCAN;
    __shared__ SCAN::TempStorage Storage;
    __shared__ uint32_t Staged[LowTileWords];
    __shared__ uint32_t Offset;
    const uint32_t Tile = NextTile(Low);
    const uint32_t First = Tile * LowTileWords + WordsPerThread * threadIdx.x;
    const uint32_t Boundary = Solver.Count >> 5;
    uint32_t *Output = Staged;
    uint32_t Bits[WordsPerThread] = {};
    uint32_t Count = 0;
    uint32_t Rank;
    uint32_t Total;
    uint32_t Index;

    if (First + WordsPerThread <= Boundary) {
#pragma unroll
        for (Index = 0; Index < WordsPerThread; Index += 4) {
            uint4 Used = *reinterpret_cast<const uint4 *>(
                Solver.Occupied + First + Index
            );

            Bits[Index] = ~Used.x;
            Bits[Index + 1] = ~Used.y;
            Bits[Index + 2] = ~Used.z;
            Bits[Index + 3] = ~Used.w;
        }
    } else {
#pragma unroll
        for (Index = 0; Index < WordsPerThread; Index++) {
            uint32_t Word = First + Index;

            if (Word < Boundary || (Word == Boundary && (Solver.Count & 31))) {
                uint32_t Mask = Word == Boundary ?
                    (1u << (Solver.Count & 31)) - 1 : AllLanes;

                Bits[Index] = ~Solver.Occupied[Word] & Mask;
            }
        }
    }
#pragma unroll
    for (Index = 0; Index < WordsPerThread; Index++) {
        Count += __popc(Bits[Index]);
    }
    SCAN(Storage).ExclusiveSum(Count, Rank, Total);
    if (threadIdx.x < 32) {
        uint32_t Base = LookAhead(Low, States, Tile, Total);

        if (!threadIdx.x) {
            Offset = Base;
            if (Tile + 1 == gridDim.x) {
                Low->Total = Base + Total;
            }
        }
    }

    //
    // Stage sparse holes while the first warp resolves the offset.
    // A dense tile (including sparse R11 tables) scatters directly.
    // Never assume a valid occupancy when sizing either destination.
    //

    if (Total > LowTileWords) {
        __syncthreads();
        if (Offset + Total > Solver.TotalSlots - Solver.Count) {
            return;
        }
        Output = Holes + Offset;
    }
#pragma unroll
    for (Index = 0; Index < WordsPerThread; Index++) {
        uint32_t Mask = Bits[Index];

        while (Mask) {
            uint32_t Slot = (First + Index) * 32 + __ffs(Mask) - 1;

            Output[Rank++] = Slot;
            Mask &= Mask - 1;
        }
    }
    if (Total <= LowTileWords) {
        __syncthreads();
        if (Offset + Total <= Solver.TotalSlots - Solver.Count) {
            for (Index = threadIdx.x; Index < Total; Index += Threads) {
                Holes[Offset + Index] = Staged[Index];
            }
        }
    }
}

__global__
void
ResolveRemap(
    _In_ SOLVER Solver,
    _Inout_ TILE_CONTROL *High,
    _Inout_ TILE_STATE *States,
    _In_ const uint32_t *LowTotal,
    _In_ const uint32_t *Holes,
    _Out_ uint32_t *Remap
    )
{
    typedef cub::BlockScan<uint32_t, Threads> SCAN;
    __shared__ SCAN::TempStorage Storage;
    __shared__ uint32_t Offset;
    const uint32_t Tile = NextTile(High);
    const uint32_t Boundary = Solver.Count >> 5;
    const uint32_t Word = Boundary + Tile * HighTileWords + (threadIdx.x >> 3);
    const uint32_t Shift = (threadIdx.x & 7) * 4;
    const size_t First = (size_t)Word * 32 + Shift;
    uint32_t Bits = 0;
    uint32_t Rank;
    uint32_t Total;
    uint32_t Index;
    uint32_t Limit;

    if ((size_t)Word * 32 < Solver.TotalSlots) {
        uint32_t Mask = Word == Boundary ? AllLanes << (Solver.Count & 31) :
                                          AllLanes;

        if ((size_t)(Word + 1) * 32 > Solver.TotalSlots) {
            Mask &= (1u << (Solver.TotalSlots & 31)) - 1;
        }
        Bits = ((Solver.Occupied[Word] & Mask) >> Shift) & 15u;
    }
    SCAN(Storage).ExclusiveSum(__popc(Bits), Rank, Total);
    if (threadIdx.x < 32) {
        uint32_t Base = LookAhead(High, States, Tile, Total);

        if (!threadIdx.x) {
            Offset = Base;
        }
    }
    __syncthreads();
    Limit = *LowTotal;
    if (!threadIdx.x && Tile + 1 == gridDim.x &&
        (Limit > Solver.TotalSlots - Solver.Count || Offset + Total != Limit)) {
        *Solver.Status = PhPilotCudaInvariantFailed;
    }
    if (Limit > Solver.TotalSlots - Solver.Count) {
        return;
    }

    //
    // Earlier tiles may run before the mismatch check. Bound each
    // gather and write every unused entry as zero for the packed ABI.
    //

    Rank += Offset;
#pragma unroll
    for (Index = 0; Index < 4; Index++) {
        size_t Slot = First + Index;
        bool Used = (Bits & (1u << Index)) != 0;

        if (Slot >= Solver.Count && Slot < Solver.TotalSlots) {
            Remap[Slot - Solver.Count] = Used && Rank < Limit ?
                                         Holes[Rank] : 0;
        }
        Rank += Used;
    }
}

} // namespace

//
// Let the device test supply malformed occupancy without an exported
// test hook or a dependency on the rest of the builder.
//

#ifndef PH_PILOT_COMPACTION_TEST

namespace {

__host__ __device__ inline
uint64_t
Mix(
    _In_ uint64_t Value
    )
{
    Value = (Value ^ (Value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    Value = (Value ^ (Value >> 27)) * 0x94D049BB133111EBULL;
    return Value ^ (Value >> 31);
}

__device__ __forceinline__
uint32_t
BucketForHash(
    _In_ const SOLVER &Solver,
    _In_ uint64_t Hash
    )
{
    uint64_t Product = (Hash >> 32) * Solver.Parts;
    uint32_t Remainder = (uint32_t)Product;
    uint32_t Square = __umulhi(Remainder, Remainder);
    uint32_t Skew = Square - (Square >> 2) + (Remainder >> 2);

    return (uint32_t)(Product >> 32) * Solver.Buckets +
           __umulhi(Skew, Solver.Buckets);
}

__device__ __forceinline__
uint32_t
SlotForHash(
    _In_ uint64_t Hash,
    _In_ uint32_t Pilot,
    _In_ uint32_t Slots
    )
{
#ifdef PH_R11_EXPORT
    return R11CudaSlot(Hash, Pilot, Slots);
#else
    uint64_t Coeff = (Pilot + 1ULL) * Golden;
    uint64_t Fold;

    Coeff = ((Coeff ^ (Coeff >> 30)) * 0xBF58476D1CE4E5B9ULL) | 1ULL;
    Fold = ((Hash ^ Coeff) * Coeff) ^ __umul64hi(Hash ^ Coeff, Coeff);
    return __umulhi((uint32_t)Fold ^ (uint32_t)(Fold >> 32), Slots);
#endif
}

__device__ __forceinline__
size_t
ThreadIndex()
{
    return (size_t)blockIdx.x * blockDim.x + threadIdx.x;
}

//
// Ordinary keys need no projection state. Pass the wide plan by value
// only in the wide instantiation, keeping both hash passes identical.
//

template <typename KeyType>
struct PROJECT_KEY {
    __device__
    uint64_t
    operator()(
        _In_ KeyType Key
        ) const
    {
        return Key;
    }
};

#ifndef PH_R11_EXPORT
template <>
struct PROJECT_KEY<PH_KEY128> {
    perfecthash::cuda::projection128 Projection;

    __device__
    uint64_t
    operator()(
        _In_ PH_KEY128 Key
        ) const
    {
        return Projection.project(Key);
    }
};
#endif

template <typename KeyType>
__global__
void
HashKeys(
    _In_ const KeyType *Keys,
    _In_ uint32_t Count,
    _In_ uint64_t Seed,
    _In_ PROJECT_KEY<KeyType> Project,
    _Out_ uint64_t *Hashes
    )
{
    size_t Index = ThreadIndex();

    if (Index < Count) {
        Hashes[Index] = Mix(Project(Keys[Index]) ^ Seed);
    }
}

//
// Both part selection and the skew within a part are monotone in the
// high hash word. Sorted hashes therefore give contiguous bucket ranges.
// A transition also fills offsets for any intervening empty buckets.
// SplitMix is bijective, so equal hashes prove duplicate keys.
//

__global__
void
FindRanges(
    _In_ SOLVER Solver
    )
{
    size_t Index = ThreadIndex();
    size_t Right = Index < Solver.Count ? Index : Solver.Count - 1;
    bool Duplicate = Right && Solver.Hashes[Right] == Solver.Hashes[Right - 1];
    uint32_t First;
    uint32_t Last;
    uint32_t Bucket;

    //
    // Report at most once per block and skip long runs of empty buckets
    // on repeated input. Clamp the sentinel to check the final pair even
    // when the trailing range belongs to a block of its own.
    //

    if (__syncthreads_or(Duplicate)) {
        if (!threadIdx.x) {
            atomicExch(Solver.Status, (uint32_t)PhPilotCudaDuplicateKeys);
        }
        return;
    }
    if (Index > Solver.Count) {
        return;
    }
    First = Index ? BucketForHash(Solver, Solver.Hashes[Index - 1]) + 1 : 0;
    Last = Index == Solver.Count ? Solver.TotalBuckets :
           BucketForHash(Solver, Solver.Hashes[Index]);

    for (Bucket = First; Bucket <= Last; Bucket++) {
        Solver.Offsets[Bucket] = (uint32_t)Index;
    }
}

//
// Reject an overloaded part before any part starts placing keys.
// FindRanges can leave offsets unwritten on duplicates. Read the status
// once per block before accessing them. This must be an atomic read since
// other blocks can report overloads when all keys are distinct.
//

__global__
void
CheckLoads(
    _In_ SOLVER Solver
    )
{
    uint32_t Bucket = (uint32_t)ThreadIndex();
    uint32_t Degree;
    bool Duplicate = !threadIdx.x &&
                     atomicAdd(Solver.Status, 0u) == PhPilotCudaDuplicateKeys;

    if (__syncthreads_or(Duplicate)) {
        return;
    }
    if (Bucket >= Solver.TotalBuckets) {
        return;
    }
    Degree = Solver.Offsets[Bucket + 1] - Solver.Offsets[Bucket];
    if (!(Bucket % Solver.Buckets)) {
        uint32_t Load = Solver.Offsets[Bucket + Solver.Buckets] -
                        Solver.Offsets[Bucket];

        if (Load >= Solver.Slots ||
            (Solver.Parts > 1 && Load * 1000ULL > Solver.Slots * 996ULL)) {
            atomicCAS(Solver.Status, 0u, (uint32_t)PhPilotCudaNoSolution);
        }
    }
    if (Degree > MaxDegree) {
        atomicCAS(Solver.Status, 0u, (uint32_t)PhPilotCudaNoSolution);
    }
}

//
// Counting sort into descending degree groups. The order inside a group
// is immaterial. Bucket IDs, never queue positions, break claim ties.
//

template <bool Scatter>
__global__
void
GroupBuckets(
    _In_ SOLVER Solver
    )
{
    uint32_t Bucket = Solver.BeginBucket + (uint32_t)ThreadIndex();
    uint32_t Degree;
    uint32_t Group;
    uint32_t Rank;

    if (Bucket >= Solver.EndBucket) {
        return;
    }
    Degree = Solver.Offsets[Bucket + 1] - Solver.Offsets[Bucket];
    if (!Degree) {
        return;
    }
    Group = min(Degree, Groups);
#if __CUDA_ARCH__ >= 700
    {
        uint32_t Mask = __match_any_sync(__activemask(), Group);
        uint32_t First = __ffs(Mask) - 1;
        uint32_t Lane = threadIdx.x & 31;

        Rank = Lane == First ?
               atomicAdd(Solver.Degrees + Group, __popc(Mask)) : 0;
        Rank = __shfl_sync(Mask, Rank, First);
        Rank += __popc(Mask & ((1u << Lane) - 1));
    }
#else
    Rank = atomicAdd(Solver.Degrees + Group, 1u);
#endif
    if (Scatter) {
        Solver.Ordered[Rank] = Bucket;
    }
}

__global__
void
StartGroups(
    _In_ SOLVER Solver
    )
{
    uint32_t Total = 0;
    uint32_t Group;

    for (Group = 0; Group <= Groups; Group++) {
        uint32_t Count = Solver.Degrees[Group];

        Solver.Starts[Group] = Total;
        Solver.Degrees[Group] = Total;
        Total += Count;
    }
}

__device__ __forceinline__
uint32_t
MinimumCost(
    _In_ uint32_t Cost
    )
{
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(AllLanes, Cost);
#else
    uint32_t Delta;

    for (Delta = 16; Delta; Delta >>= 1) {
        Cost = min(Cost, __shfl_xor_sync(AllLanes, Cost, Delta));
    }
    return Cost;
#endif
}

//
// Each lane tests one pilot. The warp path checks occupancy before
// consulting owners. Charge per occupied slot, preferring small victims
// and penalizing an immediate reversal of the preceding round.
// The low eight cost bits break ties by probe order.
// A repeated slot within the bucket is invalid even when it is unused.
//

template <bool Evict, bool Block = false>
__device__ __forceinline__
uint32_t
SearchCore(
    _In_ const SOLVER &Solver,
    _In_ uint32_t Start,
    _In_ uint32_t Degree,
    _In_ size_t Base,
    _In_ uint32_t Bias,
    _In_ uint32_t Round
    )
{
    uint32_t Best = Empty;
    uint32_t Probe;
    uint32_t Lane = threadIdx.x & 31;

    for (Probe = Block ? threadIdx.x : Lane;
         Probe < 256;
         Probe += Block ? Threads : 32) {
        uint32_t Pilot = (Probe + Bias) & 255;
        uint32_t Seen = 0;
        uint32_t Cost = 0;
        uint32_t Index;

        for (Index = 0; Index < Degree; Index++) {
            size_t Slot = Base + SlotForHash(Solver.Hashes[Start + Index],
                                             Pilot,
                                             Solver.Slots);
            uint32_t Bit = 1u << (Slot & 31);

            if (!Evict && (Solver.Occupied[Slot >> 5] & Bit)) {
                Cost = Empty;
                break;
            }
            if (Seen & Bit) {
                uint32_t Previous;

                for (Previous = 0; Previous < Index; Previous++) {
                    if (SlotForHash(Solver.Hashes[Start + Previous],
                                    Pilot,
                                    Solver.Slots) == Slot - Base) {
                        Cost = Empty;
                        break;
                    }
                }
                if (Cost == Empty) {
                    break;
                }
            }
            Seen |= Bit;
            if (Evict) {
                uint32_t Owner = Solver.Owners[Slot];

                if (Owner != Empty) {
                    uint32_t Size = (Owner >> 18) & 63;

                    Cost += Size * Size;
                    if ((Owner >> 24) + 1 == Round) {
                        Cost += 128;
                    }
                    // Later batches cannot win ties with earlier probes.
                    if (Cost >= (Best >> 8)) {
                        Cost = Empty;
                        break;
                    }
                }
            }
        }
        if (Evict) {
            if (Cost != Empty) {
                Best = min(Best, (Cost << 8) | Probe);
            }
            Best = MinimumCost(Best);
            if ((Best >> 8) <= 1) {
                break;
            }
        } else {
            uint32_t Votes = __ballot_sync(AllLanes, Cost == 0);

            if (Votes) {
                return __shfl_sync(AllLanes, Pilot, __ffs(Votes) - 1);
            }
        }
    }
    if (Block) {
        //
        // Once few buckets remain, let a whole block evaluate all 256
        // pilots at once. Zero cost means free. Use the same total order
        // as the warp path, including its cyclic tie breaker.
        //

        __shared__ uint32_t Winners[Threads / 32];

        if (!Lane) {
            Winners[threadIdx.x >> 5] = Best;
        }
        __syncthreads();
        Best = MinimumCost(Lane < Threads / 32 ? Winners[Lane] : Empty);
        __syncthreads();
    }
    return Best == Empty ? Empty : (Best + Bias) & 255;
}

//
// Most late probes have only one or two keys. Expose these trip counts
// to the compiler without duplicating the scoring or tie-breaking rules.
//

template <bool Evict, bool Block = false>
__device__ __forceinline__
uint32_t
Search(
    _In_ const SOLVER &Solver,
    _In_ uint32_t Start,
    _In_ uint32_t Degree,
    _In_ size_t Base,
    _In_ uint32_t Bias,
    _In_ uint32_t Round
    )
{
    if (Degree == 1) {
        return SearchCore<Evict, Block>(Solver, Start, 1, Base, Bias, Round);
    }
    if (Degree == 2) {
        return SearchCore<Evict, Block>(Solver, Start, 2, Base, Bias, Round);
    }
    return SearchCore<Evict, Block>(Solver, Start, Degree, Base, Bias, Round);
}

//
// Only the immutable group bounds can be read before the predecessor
// finishes. Let the next grid fetch those while this one processes its
// buckets. The first proposal follows an ordinary stream-ordered clear.
//

#if CUDART_VERSION >= 12000 && defined(__NVCC__) && \
    !defined(__CUDACC_DEBUG__) && !defined(PH_R11_EXPORT)
#define PH_PILOT_PDL 1
#endif

__device__ __forceinline__
void
BeginRoundPhase()
{
#if defined(PH_PILOT_PDL) && __CUDA_ARCH__ == 900
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

//
// One warp per bucket. All proposals observe the same occupancy and
// owner snapshot. A smaller claim supersedes earlier rounds without a
// device-wide clear. Conflicts can only occur within the same part.
//

template <bool Block>
__global__
void
Propose(
    _In_ SOLVER Solver,
    _In_ uint32_t Round,
    _In_ uint32_t Group
    )
{
    uint32_t Lane = threadIdx.x & 31;
    uint32_t Begin = Solver.Starts[Group];
    uint32_t Count = Solver.Degrees[Group] - Begin;
    uint32_t End;
    uint32_t Index;

    BeginRoundPhase();
    End = Count + Solver.Pending[Round];
    for (Index = Block ? blockIdx.x : (uint32_t)(ThreadIndex() >> 5);
         Index < End;
         Index += Block ? gridDim.x : gridDim.x * (blockDim.x >> 5)) {
        uint32_t Bucket = Index < Count ? Solver.Ordered[Begin + Index] :
                                          Solver.Work[Index - Count];
        uint32_t Start = Solver.Offsets[Bucket];
        uint32_t Degree = Solver.Offsets[Bucket + 1] - Start;
        uint32_t Part = Bucket / Solver.Buckets;
        uint32_t First = Part * Solver.Buckets;
        size_t Base = (size_t)Part * Solver.Slots;
        uint32_t Claim = ((RoundLimit - Round) << 18) | (Bucket - First);
        uint32_t Bias = (uint32_t)Mix(Bucket + Golden * Round);
        uint32_t Pilot;
        uint32_t Evict;
        uint32_t Offset;

        if (Block) {
            Pilot = Search<true, true>(Solver, Start, Degree, Base,
                                       Bias, Round);
            if (threadIdx.x >= 32) {
                continue;
            }
            Evict = 1;
        } else {
            Pilot = Search<false>(Solver, Start, Degree, Base, Bias, Round);
            Evict = Pilot == Empty;
            if (Evict) {
                Pilot = Search<true>(Solver, Start, Degree, Base, Bias, Round);
            }
        }
        if (Pilot != Empty) {
            for (Offset = Lane; Offset < Degree; Offset += 32) {
                uint32_t Key = Start + Offset;
                size_t Slot = Base + SlotForHash(Solver.Hashes[Key],
                                                 Pilot,
                                                 Solver.Slots);

                atomicMin(Solver.Claims + Slot, Claim);
                if (Evict) {
                    uint32_t Owner = Solver.Owners[Slot];
                    uint32_t Victim = Empty;

                    if (Owner != Empty) {
                        Victim = First + (Owner & BucketMask);
                        atomicMin(Solver.Claims + Solver.TotalSlots + Victim,
                                  Claim);
                    }
                    Solver.Victims[Key] = Victim;
                }
            }
        }
        if (!Lane) {
            Solver.Proposals[Index] = { Bucket, Pilot, Evict };
        }
    }
}

__device__ __forceinline__
void
Enqueue(
    _In_ const SOLVER &Solver,
    _In_ uint32_t Round,
    _In_ uint32_t Bucket
    )
{
    uint32_t Index = atomicAdd(Solver.Pending + Round + 1, 1u);

    assert(Index < Solver.EndBucket - Solver.BeginBucket);
    Solver.Next[Index] = Bucket;
}

//
// A victim can have multiple slots. Claiming its bucket as well as the
// target slots makes complete victim sets disjoint across winners. No
// other winner can target any slot freed here. Both losers and displaced
// buckets are unique and disjoint, so the next queue holds at most B IDs.
//

__global__
void
Commit(
    _In_ SOLVER Solver,
    _In_ uint32_t Round,
    _In_ uint32_t Group
    )
{
    uint32_t Count = Solver.Degrees[Group] - Solver.Starts[Group];
    uint32_t End;
    uint32_t Index;

    BeginRoundPhase();
    End = Count + Solver.Pending[Round];
    for (Index = (uint32_t)ThreadIndex();
         Index < End;
         Index += gridDim.x * blockDim.x) {
        PROPOSAL Bid = Solver.Proposals[Index];
        uint32_t Bucket = Bid.Bucket;
        uint32_t Start = Solver.Offsets[Bucket];
        uint32_t Limit = Solver.Offsets[Bucket + 1];
        uint32_t Part = Bucket / Solver.Buckets;
        uint32_t Relative = Bucket - Part * Solver.Buckets;
        uint32_t Claim = ((RoundLimit - Round) << 18) | Relative;
        size_t Base = (size_t)Part * Solver.Slots;
        bool Won = Bid.Pilot != Empty;
        uint32_t Key;

        for (Key = Start; Won && Key < Limit; Key++) {
            size_t Slot = Base + SlotForHash(Solver.Hashes[Key],
                                             Bid.Pilot,
                                             Solver.Slots);

            Won = Solver.Claims[Slot] == Claim;
            if (Bid.Evict && Solver.Victims[Key] != Empty) {
                size_t Lock = Solver.TotalSlots + Solver.Victims[Key];

                Won = Won && Solver.Claims[Lock] == Claim;
            }
        }
        if (!Won) {
            Enqueue(Solver, Round, Bucket);
            continue;
        }
        if (Bid.Evict) {
            for (Key = Start; Key < Limit; Key++) {
                uint32_t Victim = Solver.Victims[Key];
                uint32_t Previous;
                uint32_t Item;

                if (Victim == Empty) {
                    continue;
                }
                for (Previous = Start; Previous < Key; Previous++) {
                    if (Solver.Victims[Previous] == Victim) {
                        break;
                    }
                }
                if (Previous < Key) {
                    continue;
                }
                for (Item = Solver.Offsets[Victim];
                     Item < Solver.Offsets[Victim + 1];
                     Item++) {
                    size_t Slot = Base + SlotForHash(Solver.Hashes[Item],
                                                     Solver.Pilots[Victim],
                                                     Solver.Slots);

                    Solver.Owners[Slot] = Empty;
                    atomicAnd(Solver.Occupied + (Slot >> 5),
                              ~(1u << (Slot & 31)));
                }
                Enqueue(Solver, Round, Victim);
            }
        }
        for (Key = Start; Key < Limit; Key++) {
            size_t Slot = Base + SlotForHash(Solver.Hashes[Key],
                                             Bid.Pilot,
                                             Solver.Slots);

            Solver.Owners[Slot] = Relative |
                                  (min(Limit - Start, 63u) << 18) |
                                  (Round << 24);
            atomicOr(Solver.Occupied + (Slot >> 5), 1u << (Slot & 31));
        }
        Solver.Pilots[Bucket] = (uint8_t)Bid.Pilot;
    }
}

template <typename KeyType>
__global__
void
MapOrdinals(
    _In_ SOLVER Solver,
    _In_ const KeyType *Keys,
    _In_ uint64_t Seed,
    _In_ const uint32_t *Remap,
    _Out_opt_ uint32_t *Order,
    _In_ PROJECT_KEY<KeyType> Project,
    _Out_opt_ KeyType *OrderedKeys
    )
{
    size_t Index = ThreadIndex();

    if (Index < Solver.Count && !*Solver.Status) {
        KeyType Key = Keys[Index];
        uint64_t Hash = Mix(Project(Key) ^ Seed);
        uint32_t Bucket = BucketForHash(Solver, Hash);
        uint32_t Part = Bucket / Solver.Buckets;
        size_t Slot = (size_t)Part * Solver.Slots +
                      SlotForHash(Hash, Solver.Pilots[Bucket], Solver.Slots);
        uint32_t Result = Slot < Solver.Count ?
                          (uint32_t)Slot : Remap[Slot - Solver.Count];

        if (Order) {
            Order[Result] = (uint32_t)Index;
        }
        if (OrderedKeys) {
            OrderedKeys[Result] = Key;
        }
    }
}

inline
uint32_t
Blocks(
    _In_ size_t Count
    )
{
    return (uint32_t)((Count + Threads - 1) / Threads);
}

//
// One contiguous allocation per build. The first pass computes its size.
// The second assigns pointers, keeping CUB scratch suitably aligned.
//

typedef struct _WORKSPACE {
    void *LocalKeys = nullptr;
    bool InPlace = false;
    uint8_t *Base = nullptr;
    size_t Bytes = 0;

    template <typename Type>
    Type *
    Take(
        _In_ size_t Count
        )
    {
        size_t Start = Bytes;

        Bytes += (sizeof(Type) * Count + 255) & ~(size_t)255;
        return Base ? reinterpret_cast<Type *>(Base + Start) : nullptr;
    }
} WORKSPACE;

#define CHECK_CUDA(Call)                                \
    do {                                                \
        cudaError_t Error = (Call);                     \
        if (Error != cudaSuccess) {                     \
            (void)cudaGetLastError();                   \
            return Error == cudaErrorMemoryAllocation ? \
                   PhPilotCudaOutOfMemory :             \
                   PhPilotCudaRuntimeError;             \
        }                                               \
    } while (0)

#ifdef PH_CUDA_PILOT_LOCALITY

//
// Bind a private copy so the caller's pages and CPU affinity stay intact.
// Existing pinned buffers can already feed the ordinary asynchronous
// upload directly. The owned copy also aligns unaligned input for direct
// reads on a coherent host.
//

int32_t
PrepareHostKeys(
    _In_ const PH_PILOT_CUDA_BUILD &Build,
    _Inout_ WORKSPACE &Workspace,
    _In_ cudaStream_t Stream
    )
{
    PH_CU_HOST_ALLOC_FLAGS HostFlags{};
    PH_CU_LOCALITY_INFO Info{};
    size_t Bytes = Build.NumberOfKeys * Build.KeySizeInBytes;
    void *Address = nullptr;
    int Device;
#if CUDART_VERSION >= 11000
    cudaPointerAttributes Attributes{};
#endif

    CHECK_CUDA(cudaGetDevice(&Device));
    if (PhCuLocalityQuery(Device, &Info) != S_OK ||
        Info.HostNumaNode < 0 ||
        (!Info.IsCoherentHost &&
         Info.NumberOfBindableCpus == Info.NumberOfAllowedCpus)) {
        return PhPilotCudaSuccess;
    }
#if CUDART_VERSION >= 11000
    CHECK_CUDA(cudaPointerGetAttributes(&Attributes, Build.Keys));
    if (Attributes.type != cudaMemoryTypeUnregistered) {
        return PhPilotCudaSuccess;
    }
#endif

    // Complete any caller-queued writes before reading the source on CPU.
    CHECK_CUDA(cudaStreamSynchronize(Stream));
    HostFlags.Bind = TRUE;
    if (PhCuLocalityAllocateHost(&Info, Bytes, &HostFlags, &Address) != S_OK) {
        PhCuLocalityFreeHost(Address, Bytes);
        return PhPilotCudaSuccess;
    }
    Workspace.InPlace = PhCuLocalityUseHost(&Info, Build.NumberOfKeys);
    if (!Workspace.InPlace && cudaHostRegister(Address, Bytes, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        PhCuLocalityFreeHost(Address, Bytes);
        return PhPilotCudaSuccess;
    }
    memcpy(Address, Build.Keys, Bytes);
    Workspace.LocalKeys = Address;
    return PhPilotCudaSuccess;
}

#endif // PH_CUDA_PILOT_LOCALITY

constexpr size_t AllocationAlignment = 256;

typedef struct _DEVICE_BUILD {
    PH_ONLINE_JIT_CUDA_TABLE *Owner;
    cudaStream_t Stream;
    uint32_t *Control;
    uint32_t *Mapped;
} DEVICE_BUILD;

bool
IsDeviceBuffer(
    _In_ const void *Pointer,
    _In_ size_t Alignment,
    _In_ int Device
    )
{
    cudaPointerAttributes Attributes;

    if ((uintptr_t)Pointer & (Alignment - 1)) {
        return false;
    }
    if (cudaPointerGetAttributes(&Attributes, Pointer) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return Attributes.type == cudaMemoryTypeDevice &&
           Attributes.devicePointer == Pointer && Attributes.device == Device;
}

int32_t
AllocateDeviceBuffer(
    _In_ const DEVICE_BUILD &Direct,
    _In_ size_t Bytes,
    _Out_ uint8_t **Buffer
    )
{
    const auto &Resource = Direct.Owner->Resource;

    if (Resource.AllocAsync) {
        *Buffer = static_cast<uint8_t *>(Resource.AllocAsync(
            Bytes, AllocationAlignment, Direct.Stream, Resource.Context
        ));
        if (!*Buffer) {
            return PhPilotCudaOutOfMemory;
        }
        if (!IsDeviceBuffer(*Buffer, AllocationAlignment,
                            Direct.Owner->Device)) {
            return PhPilotCudaInvalidArgument;
        }
    } else {
#if CUDART_VERSION >= 11020
        CHECK_CUDA(cudaMallocAsync(Buffer, Bytes, Direct.Stream));
#else
        return PhPilotCudaRuntimeError;
#endif
    }
    return PhPilotCudaSuccess;
}

#ifndef PH_R11_EXPORT
int32_t
FreeDeviceBuffer(
    _In_ const PH_ONLINE_JIT_CUDA_TABLE &Owner,
    _In_opt_ cudaStream_t Stream,
    _In_ uint8_t *Buffer,
    _In_ size_t Bytes
    )
{
    const auto &Resource = Owner.Resource;

    if (Resource.FreeAsync) {
        if (Resource.FreeAsync(Buffer, Bytes, AllocationAlignment,
                               Stream, Resource.Context)) {
            return PhPilotCudaRuntimeError;
        }
    } else {
#if CUDART_VERSION >= 11020
        CHECK_CUDA(cudaFreeAsync(Buffer, Stream));
#else
        return PhPilotCudaRuntimeError;
#endif
    }
    return PhPilotCudaSuccess;
}
#endif

//
// Keep hot status and pending counters on device. One GPU thread publishes
// a single control word to mapped host memory at the existing solver
// checkpoints. The host does not read it until the stream completes.
//

__global__
void
ReportControl(
    _In_ const uint32_t *Source,
    _Out_ uint32_t *Control
    )
{
    *Control = *Source;
}

int32_t
ReadControl(
    _In_ const uint32_t *Source,
    _Out_ uint32_t *Value,
    _In_opt_ DEVICE_BUILD *Device,
    _In_ cudaStream_t Stream
    )
{
    if (Device) {
        ReportControl<<<1, 1, 0, Stream>>>(Source, Device->Mapped);
        CHECK_CUDA(cudaGetLastError());
    } else {
        CHECK_CUDA(cudaMemcpyAsync(Value, Source, sizeof(*Source),
                                   cudaMemcpyDeviceToHost, Stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(Stream));
    if (Device) {
        *Value = *Device->Control;
    }
    return PhPilotCudaSuccess;
}

template <auto Kernel>
cudaError_t
LaunchRoundPhase(
    _In_ uint32_t Grid,
    _In_ uint32_t Block,
    _In_ cudaStream_t Stream,
    _In_ bool Dependent,
    _In_ SOLVER Solver,
    _In_ uint32_t Round,
    _In_ uint32_t Group
    )
{
#ifdef PH_PILOT_PDL
    if (Dependent) {
        cudaLaunchAttribute Attribute = {};
        cudaLaunchConfig_t Config = {};

        Attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        Attribute.val.programmaticStreamSerializationAllowed = 1;
        Config.attrs = &Attribute;
        Config.numAttrs = 1;
        Config.stream = Stream;
        Config.gridDim = dim3(Grid);
        Config.blockDim = dim3(Block);
        return cudaLaunchKernelEx(&Config, Kernel, Solver, Round, Group);
    }
#else
    (void)Dependent;
#endif
    Kernel<<<Grid, Block, 0, Stream>>>(Solver, Round, Group);
    return cudaGetLastError();
}

int32_t
Solve(
    _In_opt_ DEVICE_BUILD *Device,
    _In_ SOLVER Solver,
    _In_ bool Dependent,
    _In_ cudaStream_t Stream
    )
{
    uint32_t Pending = Solver.EndBucket - Solver.BeginBucket;
    uint32_t Round;

    CHECK_CUDA(cudaMemsetAsync(Solver.Degrees, 0,
                               (Groups + 1) * sizeof(uint32_t), Stream));
    GroupBuckets<false><<<Blocks(Pending), Threads, 0, Stream>>>(Solver);
    CHECK_CUDA(cudaGetLastError());
    StartGroups<<<1, 1, 0, Stream>>>(Solver);
    CHECK_CUDA(cudaGetLastError());
    GroupBuckets<true><<<Blocks(Pending), Threads, 0, Stream>>>(Solver);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemsetAsync(Solver.Pending, 0,
                               (RoundLimit + 1) * sizeof(uint32_t),
                               Stream));

    //
    // Introduce large buckets first. Leave extra rounds between the
    // final groups so displaced buckets can settle before the next
    // increase in occupancy. Check a bounded tail in batches.
    //

    for (Round = 0; Round < RoundLimit; Round++) {
        uint32_t Group = 0;
        uint32_t Grid = (std::min)(4096u, 1u + Pending / 4);
        uint32_t *Swap;

        if (Round < 14 && !(Round & 1)) {
            Group = Groups - Round / 2;
        } else if (Round == 14 || Round == 19 || Round == 24) {
            Group = 3 - (Round - 14) / 5;
        }
        if (Round > 24 && Pending <= 4096) {
            CHECK_CUDA(LaunchRoundPhase<Propose<true>>(
                Pending, Threads, Stream, Dependent, Solver, Round, Group
            ));
        } else {
            CHECK_CUDA(LaunchRoundPhase<Propose<false>>(
                Grid, 128, Stream, Dependent && Round, Solver, Round, Group
            ));
        }
        CHECK_CUDA(LaunchRoundPhase<Commit>(
            (Grid + 15) / 16, 128, Stream, Dependent, Solver, Round, Group
        ));
        Swap = Solver.Work;
        Solver.Work = Solver.Next;
        Solver.Next = Swap;

        if ((Round >= 24 && !(Round & 7)) || Round + 1 == RoundLimit) {
            int32_t Result = ReadControl(Solver.Pending + Round + 1, &Pending,
                                         Device, Stream);
            if (Result != PhPilotCudaSuccess) {
                return Result;
            }
            if (!Pending) {
                break;
            }
        }
    }
    return Pending ? PhPilotCudaNoSolution : PhPilotCudaSuccess;
}

template <typename KeyType>
int32_t
Construct(
    _Inout_ PH_PILOT_CUDA_BUILD &Build,
    _Inout_ WORKSPACE &Workspace,
    _In_opt_ DEVICE_BUILD *Direct,
    _In_ cudaStream_t Stream,
    _In_ PROJECT_KEY<KeyType> Project = {}
    )
{
    SOLVER Solver = {};
    const bool Device = Build.DevicePointers != 0;
    const size_t Count = Build.NumberOfKeys;
    const size_t Buckets = (size_t)Build.NumParts * Build.BucketsPerPart;
    const size_t Slots = (size_t)Build.NumParts * Build.SlotsPerPart;
    const size_t RemapCount = Slots - Count;
    const size_t RemapBytes = RemapCount * sizeof(uint32_t);
    const uint32_t Words = (uint32_t)((Slots + 31) / 32);
    const uint32_t LowWords = (uint32_t)((Count + 31) >> 5);
    const uint32_t HighWords = Words - ((uint32_t)Count >> 5);
    const uint32_t LowTiles = (LowWords + LowTileWords - 1) / LowTileWords;
    const uint32_t HighTiles = (HighWords + HighTileWords - 1) / HighTileWords;
    const size_t StateBytes = 2 * sizeof(TILE_CONTROL) +
                              (LowTiles + HighTiles) * sizeof(TILE_STATE);
    const uint64_t BaseSeed = Build.BaseSeed ?
                              Build.BaseSeed : 0x70494C4F544D5048ULL;
    //
    // Parts share no claims. Keep a small batch of large-table working
    // sets in cache. The grouping cannot change any part's solution.
    //

    const uint32_t Batch = Count > (1u << 24) ? 6 : Build.NumParts;
    const size_t QueueSize = (size_t)Batch * Build.BucketsPerPart;
    KeyType *Input = nullptr;
    const KeyType *Keys;
    uint64_t *Unsorted = nullptr;
    TILE_CONTROL *Control = nullptr;
    TILE_STATE *States;
    uint32_t *Holes = nullptr;
    uint8_t *Packed = Build.Packed;
    uint32_t *Order = Build.SlotToInput;
    KeyType *Ordered = Direct ?
                       static_cast<KeyType *>(Direct->Owner->OrderedKeys) :
                       nullptr;
    int32_t Result;
    uint32_t *Remap;
    uint32_t Pass;
    uint32_t Attempt;
    uint32_t Status = 0;
    size_t SortBytes = 0;
    void *Scratch = nullptr;
    bool Dependent = false;
#ifdef PH_PILOT_PDL
    cudaFuncAttributes Attributes;

    //
    // Enable dependent solver launches only for native Hopper code.
    // A newer GPU may have loaded PTX built for an older architecture
    // without the device-side dependency instructions.
    //

    CHECK_CUDA(cudaFuncGetAttributes(&Attributes, Commit));
    Dependent = Attributes.binaryVersion == 90 && Attributes.ptxVersion == 90;
#endif

    Solver.Count = (uint32_t)Count;
    Solver.Parts = Build.NumParts;
    Solver.Buckets = Build.BucketsPerPart;
    Solver.Slots = Build.SlotsPerPart;
    Solver.TotalBuckets = (uint32_t)Buckets;
    Solver.TotalSlots = Slots;

    CHECK_CUDA(cub::DeviceRadixSort::SortKeys(nullptr, SortBytes,
                                               Unsorted, Solver.Hashes,
                                               Solver.Count, 0, 64, Stream));
    for (Pass = 0; Pass < 2; Pass++) {
        Workspace.Bytes = 0;
        Scratch = Workspace.Take<uint8_t>(SortBytes);
        Unsorted = Workspace.Take<uint64_t>(Count);
        Solver.Hashes = Workspace.Take<uint64_t>(Count);
        Solver.Offsets = Workspace.Take<uint32_t>(Buckets + 1);
        Solver.Owners = Workspace.Take<uint32_t>(Slots);
        Solver.Occupied = Workspace.Take<uint32_t>(Words);
        Solver.Claims = Workspace.Take<uint32_t>(Slots + Buckets);
        Solver.Victims = Workspace.Take<uint32_t>(Count);
        Solver.Work = Workspace.Take<uint32_t>(QueueSize);
        Solver.Next = Workspace.Take<uint32_t>(QueueSize);
        Solver.Pending = Workspace.Take<uint32_t>(RoundLimit + 1);
        Solver.Degrees = Workspace.Take<uint32_t>(Groups + 1);
        Solver.Starts = Workspace.Take<uint32_t>(Groups + 1);
        Solver.Ordered = Workspace.Take<uint32_t>(QueueSize);
        Solver.Status = Workspace.Take<uint32_t>(1);
        Solver.Proposals = Workspace.Take<PROPOSAL>(QueueSize);
        Control = reinterpret_cast<TILE_CONTROL *>(
            Workspace.Take<uint8_t>(StateBytes)
        );
        Holes = Workspace.Take<uint32_t>(RemapCount);
        if (!Device) {
            if (!Workspace.InPlace) {
                Input = Workspace.Take<KeyType>(Count);
            }
            Packed = Workspace.Take<uint8_t>(Build.PackedSize);
            if (Build.SlotToInput) {
                Order = Workspace.Take<uint32_t>(Count);
            }
        }
        if (!Pass && Direct) {
            Result = AllocateDeviceBuffer(*Direct, Workspace.Bytes,
                                          &Workspace.Base);
            if (Result != PhPilotCudaSuccess) {
                return Result;
            }
        } else if (!Pass) {
            CHECK_CUDA(cudaMalloc(&Workspace.Base, Workspace.Bytes));
        }
    }

    if (Device) {
        Keys = static_cast<const KeyType *>(Build.Keys);
    } else if (Workspace.InPlace) {
        Keys = static_cast<const KeyType *>(Workspace.LocalKeys);
    } else {
        const void *Source = Workspace.LocalKeys ? Workspace.LocalKeys :
                                                  Build.Keys;

        CHECK_CUDA(cudaMemcpyAsync(Input, Source, Count * sizeof(KeyType),
                                   cudaMemcpyHostToDevice, Stream));
        Keys = Input;
    }
    Remap = reinterpret_cast<uint32_t *>(Packed);
    Solver.Pilots = Packed + RemapBytes;

    for (Attempt = 1; Attempt <= 16; Attempt++) {
        uint64_t Seed = Mix(BaseSeed + Attempt * Golden);
        uint32_t First;

        CHECK_CUDA(cudaMemsetAsync(Solver.Status, 0, sizeof(uint32_t), Stream));
        HashKeys<<<Blocks(Count), Threads, 0, Stream>>>(Keys, Solver.Count,
                                                      Seed, Project, Unsorted);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cub::DeviceRadixSort::SortKeys(
            Scratch, SortBytes, Unsorted, Solver.Hashes,
            Solver.Count, 0, 64, Stream
        ));
        FindRanges<<<Blocks(Count + 1), Threads, 0, Stream>>>(Solver);
        CHECK_CUDA(cudaGetLastError());
        CheckLoads<<<Blocks(Buckets), Threads, 0, Stream>>>(Solver);
        CHECK_CUDA(cudaGetLastError());
        Result = ReadControl(Solver.Status, &Status, Direct, Stream);
        if (Result != PhPilotCudaSuccess) {
            return Result;
        }
        if (Status == PhPilotCudaDuplicateKeys) {
            return Status;
        }
        if (Status == PhPilotCudaNoSolution) {
            continue;
        }

        CHECK_CUDA(cudaMemsetAsync(Solver.Pilots, 0, Buckets, Stream));
        CHECK_CUDA(cudaMemsetAsync(Solver.Owners, 255,
                                   Slots * sizeof(uint32_t), Stream));
        CHECK_CUDA(cudaMemsetAsync(Solver.Occupied, 0,
                                   Words * sizeof(uint32_t), Stream));
        CHECK_CUDA(cudaMemsetAsync(Solver.Claims, 255,
                                   (Slots + Buckets) * sizeof(uint32_t),
                                   Stream));
        for (First = 0; First < Solver.Parts; First += Batch) {
            Solver.BeginBucket = First * Solver.Buckets;
            Solver.EndBucket = (std::min)(First + Batch, Solver.Parts) *
                               Solver.Buckets;
            Status = Solve(Direct, Solver, Dependent, Stream);
            if (Status != PhPilotCudaSuccess) {
                break;
            }
        }
        if (Status == PhPilotCudaNoSolution) {
            continue;
        }
        if (Status != PhPilotCudaSuccess) {
            return Status;
        }

        States = reinterpret_cast<TILE_STATE *>(Control + 2);
        CHECK_CUDA(cudaMemsetAsync(Control, 0, StateBytes, Stream));
        CompactHoles<<<LowTiles, Threads, 0, Stream>>>(
            Solver, Control, States, Holes
        );
        CHECK_CUDA(cudaGetLastError());
        ResolveRemap<<<HighTiles, Threads, 0, Stream>>>(
            Solver, Control + 1, States + LowTiles, &Control->Total,
            Holes, Remap
        );
        CHECK_CUDA(cudaGetLastError());
        if (Order || Ordered) {
            MapOrdinals<<<Blocks(Count), Threads, 0, Stream>>>(
                Solver, Keys, Seed, Remap, Order, Project, Ordered
            );
            CHECK_CUDA(cudaGetLastError());
        }
        if (!Device) {
            CHECK_CUDA(cudaMemcpyAsync(Build.Packed, Packed, Build.PackedSize,
                                       cudaMemcpyDeviceToHost, Stream));
            if (Order) {
                CHECK_CUDA(cudaMemcpyAsync(Build.SlotToInput, Order,
                                           Count * sizeof(uint32_t),
                                           cudaMemcpyDeviceToHost, Stream));
            }
        }
        Result = ReadControl(Solver.Status, &Status, Direct, Stream);
        if (Result != PhPilotCudaSuccess) {
            return Result;
        }
        if (!Status) {
            Build.GlobalSeed = Seed;
            Build.Attempts = Attempt;
        }
        return Status;
    }
    return PhPilotCudaNoSolution;
}

} // namespace

extern "C"
int32_t
#ifdef PH_R11_EXPORT
PhCudaBuildR11PilotMphf(
#else
PhCudaBuildPilotMphf(
#endif
    _Inout_ PPH_PILOT_CUDA_BUILD Build
    )
{
    WORKSPACE Workspace;
    cudaStream_t Stream;
    size_t Count;
    size_t Parts;
    size_t Capacity;
    int32_t Status;

    if (!Build || !Build->NumberOfKeys || Build->NumberOfKeys > UINT32_MAX ||
        (Build->KeySizeInBytes != 4 && Build->KeySizeInBytes != 8) ||
        Build->DevicePointers > 1) {
        return PhPilotCudaInvalidArgument;
    }
#if CUB_VERSION < 101700
    // Older radix sorts take a signed int or overflow near UINT32_MAX.
    if (Build->NumberOfKeys > INT32_MAX) {
        return PhPilotCudaInvalidArgument;
    }
#endif
    Count = (size_t)Build->NumberOfKeys;

#ifdef PH_R11_EXPORT
    if ((Build->KeySizeInBytes == 4 && Count > R11_MAX_KEYS) ||
        (Build->KeySizeInBytes == 8 &&
         (Count != R11_CUDA_RAW_KEYS || !Build->DevicePointers))) {
        return PhPilotCudaInvalidArgument;
    }
#endif

    //
    // Target 3.41 keys per pilot and 99% load (about 2.67 bits/key).
    // The part size also bounds each relative bucket ID to 18 bits.
    // Tiny tables need additional slack for distinct candidate slots.
    //

    Parts = (Count + 786431) / 786432;
    // Retain the online builder's multi-part threshold.
    if (Count >= 262144 && Parts < 2) {
        Parts = 2;
    }
    Build->NumParts = (uint32_t)Parts;
    Build->BucketsPerPart = (uint32_t)((Count * 100 + 341 * Parts - 1) /
                                       (341 * Parts));
    Build->SlotsPerPart = (uint32_t)((Count * 1000 + 990 * Parts - 1) /
                                     (990 * Parts));
    if (Count < 64) {
        Build->BucketsPerPart = (uint32_t)Count;
        Build->SlotsPerPart = (uint32_t)Count + 8;
    }
#ifdef PH_R11_EXPORT
    //
    // The immutable 32-bit FPGA image has a fixed 15-bit slot address.
    // The 64-bit raw path retains the ordinary single-part geometry.
    //

    if (Build->KeySizeInBytes == 4) {
        Build->SlotsPerPart = R11_SLOTS;
        Build->BucketsPerPart = (uint32_t)(Count < 64 ? Count :
                                            (Count * 10 + 35) / 36);
    }
#endif
    if (Build->BucketsPerPart > BucketMask) {
        return PhPilotCudaInvariantFailed;
    }
    Build->Attempts = 0;
    Build->GlobalSeed = 0;
    Capacity = Build->PackedSize;
    Build->PackedSize = Parts * Build->BucketsPerPart +
                        (Parts * Build->SlotsPerPart - Count) * 4;
    if (!Build->Packed) {
        return PhPilotCudaSuccess;
    }
    if (!Build->Keys || Capacity < Build->PackedSize ||
        ((uintptr_t)Build->Packed & 3) ||
        (Build->DevicePointers &&
         ((uintptr_t)Build->Keys & (Build->KeySizeInBytes - 1))) ||
        ((uintptr_t)Build->SlotToInput & 3)) {
        return PhPilotCudaInvalidArgument;
    }

    // Do not attribute a stale thread-local launch error to this build.
    (void)cudaGetLastError();
    if (Build->DevicePointers) {
        int Device;
        const void *Pointers[] = {
            Build->Keys, Build->Packed, Build->SlotToInput
        };

        CHECK_CUDA(cudaGetDevice(&Device));
        for (const void *Pointer : Pointers) {
            cudaPointerAttributes Attributes;

            if (!Pointer) {
                continue;
            }
            if (cudaPointerGetAttributes(&Attributes, Pointer) != cudaSuccess ||
                Attributes.devicePointer != Pointer ||
                (Attributes.type == cudaMemoryTypeDevice &&
                 Attributes.device != Device)) {
                (void)cudaGetLastError();
                return PhPilotCudaInvalidArgument;
            }
        }
    }

    Stream = static_cast<cudaStream_t>(Build->Stream);
#ifdef PH_CUDA_PILOT_LOCALITY
    if (!Build->DevicePointers) {
        Status = PrepareHostKeys(*Build, Workspace, Stream);
        if (Status != PhPilotCudaSuccess) {
            return Status;
        }
    }
#endif
    if (Build->KeySizeInBytes == 4) {
        Status = Construct<uint32_t>(*Build, Workspace, nullptr, Stream);
    } else {
        Status = Construct<uint64_t>(*Build, Workspace, nullptr, Stream);
    }
    if (Workspace.Base) {
        if (Status != PhPilotCudaSuccess) {
            // An API failure can leave outstanding work on this stream.
            (void)cudaStreamSynchronize(Stream);
        }
        if (cudaFree(Workspace.Base) != cudaSuccess &&
            Status == PhPilotCudaSuccess) {
            Status = PhPilotCudaRuntimeError;
        }
        if (Status != PhPilotCudaSuccess) {
            (void)cudaGetLastError();
        }
    }
#ifdef PH_CUDA_PILOT_LOCALITY
    if (Workspace.LocalKeys) {
        if (!Workspace.InPlace &&
            cudaHostUnregister(Workspace.LocalKeys) != cudaSuccess) {
            (void)cudaGetLastError();
            if (cudaHostUnregister(Workspace.LocalKeys) != cudaSuccess) {
                (void)cudaGetLastError();
                return PhPilotCudaRuntimeError;
            }
            Status = PhPilotCudaRuntimeError;
        }
        PhCuLocalityFreeHost(Workspace.LocalKeys, Count * Build->KeySizeInBytes);
    }
#endif
    return Status;
}

#ifndef PH_R11_EXPORT

namespace {

int32_t
OnlineStatus(
    _In_ int32_t Status
    )
{
    switch (Status) {
        case PhPilotCudaSuccess:
            return 0;
        case PhPilotCudaInvalidArgument:
            return PH_ONLINE_JIT_CUDA_E_INVALID_ARGUMENT;
        case PhPilotCudaOutOfMemory:
            return PH_ONLINE_JIT_CUDA_E_OUT_OF_MEMORY;
        case PhPilotCudaDuplicateKeys:
            return PH_ONLINE_JIT_CUDA_E_DUPLICATE_KEYS;
        case PhPilotCudaNoSolution:
            return PH_ONLINE_JIT_CUDA_E_NO_SOLUTION;
        case PhPilotCudaRuntimeError:
            return PH_ONLINE_JIT_CUDA_E_RUNTIME;
        default:
            return PH_ONLINE_JIT_CUDA_E_INVARIANT;
    }
}

int32_t
CheckStream(
    _In_opt_ cudaStream_t Stream,
    _In_ int Device
    )
{
    cudaStreamCaptureStatus Capture;
#if CUDART_VERSION >= 12080
    int StreamDevice;
#endif

    // Querying the stream device can invalidate an active capture.
    CHECK_CUDA(cudaStreamIsCapturing(Stream, &Capture));
    if (Capture != cudaStreamCaptureStatusNone) {
        return PhPilotCudaInvalidArgument;
    }
#if CUDART_VERSION >= 12080
    CHECK_CUDA(cudaStreamGetDevice(Stream, &StreamDevice));
    if (StreamDevice != Device) {
        return PhPilotCudaInvalidArgument;
    }
#else
    (void)Device;
#endif
    return PhPilotCudaSuccess;
}

bool
Overlap(
    _In_ const void *First,
    _In_ size_t FirstBytes,
    _In_ const void *Second,
    _In_ size_t SecondBytes
    )
{
    uintptr_t Left = (uintptr_t)First;
    uintptr_t Right = (uintptr_t)Second;

    return Left <= Right ? Right - Left < FirstBytes :
                           Left - Right < SecondBytes;
}

template<typename KeyType>
int32_t
BuildFromDevice(
    _In_ const KeyType *Keys,
    _In_ uint64_t Count,
    _In_ const PH_ONLINE_JIT_CUDA_BUILD_OPTIONS &Options,
    _Inout_ DEVICE_BUILD &Direct,
    _Inout_ WORKSPACE &Workspace,
    _In_ PROJECT_KEY<KeyType> Project
    )
{
    PH_ONLINE_JIT_CUDA_TABLE &Owner = *Direct.Owner;
    auto &Descriptor = Owner.Descriptor;
    auto &Info = Descriptor.Info;
    PH_PILOT_CUDA_BUILD Build = {};
    const bool ExportKeys =
        (Options.Flags & PH_ONLINE_JIT_CUDA_BUILD_ORDERED_KEYS) != 0;
    const bool ExportRows =
        (Options.Flags & PH_ONLINE_JIT_CUDA_BUILD_SLOT_TO_ROW_ID) != 0;
    size_t KeyBytes;
    size_t RowBytes;
    size_t Offset;
    int32_t Status;

    //
    // Use the same dimensions, bounds and addressing as the legacy API.
    // The size query makes no CUDA calls.
    //

    Build.Keys = Keys;
    Build.NumberOfKeys = Count;
    Build.KeySizeInBytes = sizeof(KeyType) == 4 ? 4 : 8;
    Build.BaseSeed = Options.BaseSeed;
    Build.DevicePointers = 1;
    Build.Stream = Options.Stream;
    Status = PhCudaBuildPilotMphf(&Build);
    if (Status != PhPilotCudaSuccess) {
        return Status;
    }

    KeyBytes = Count * sizeof(KeyType);
    RowBytes = Count * sizeof(uint32_t);
    Direct.Stream = static_cast<cudaStream_t>(Options.Stream);
    if (Options.Resource) {
        Owner.Resource = *Options.Resource;
    }
    //
    // Match the original builder's handling of stale launch errors.
    //

    (void)cudaGetLastError();
    CHECK_CUDA(cudaGetDevice(&Owner.Device));
    Status = CheckStream(Direct.Stream, Owner.Device);
    if (Status != PhPilotCudaSuccess) {
        return Status;
    }
    if (!IsDeviceBuffer(Keys, alignof(KeyType), Owner.Device) ||
        (Options.OrderedKeys &&
         (!ExportKeys ||
          !IsDeviceBuffer(Options.OrderedKeys, alignof(KeyType),
                          Owner.Device) ||
          Overlap(Keys, KeyBytes, Options.OrderedKeys, KeyBytes))) ||
        (Options.SlotToRowId &&
         (!ExportRows ||
          !IsDeviceBuffer(Options.SlotToRowId, sizeof(uint32_t), Owner.Device) ||
          Overlap(Keys, KeyBytes, Options.SlotToRowId, RowBytes) ||
          (Options.OrderedKeys &&
           Overlap(Options.OrderedKeys, KeyBytes,
                   Options.SlotToRowId, RowBytes))))) {
        return PhPilotCudaInvalidArgument;
    }
    if (Options.HostControl) {
        cudaPointerAttributes Attributes;

        if (((uintptr_t)Options.HostControl & 3) ||
            cudaPointerGetAttributes(&Attributes, Options.HostControl) !=
                cudaSuccess ||
            Attributes.type != cudaMemoryTypeHost ||
            Attributes.hostPointer != Options.HostControl) {
            (void)cudaGetLastError();
            return PhPilotCudaInvalidArgument;
        }
        Direct.Control = Options.HostControl;
    } else {
        CHECK_CUDA(cudaHostAlloc(&Direct.Control, sizeof(*Direct.Control),
                                 cudaHostAllocMapped));
    }
    CHECK_CUDA(cudaHostGetDevicePointer(&Direct.Mapped, Direct.Control, 0));

    //
    // All counts are bounded by UINT32_MAX. Align the first optional
    // array to eight bytes while keeping the exported packed size exact.
    //

    Offset = (Build.PackedSize + 7) & ~(size_t)7;
    Owner.OrderedKeys = Options.OrderedKeys;
    Owner.SlotToRowId = Options.SlotToRowId;
    Owner.Bytes = Offset +
                  (ExportKeys && !Owner.OrderedKeys ? KeyBytes : 0) +
                  (ExportRows && !Owner.SlotToRowId ? RowBytes : 0);
    Status = AllocateDeviceBuffer(Direct, Owner.Bytes, &Owner.Data);
    if (Status != PhPilotCudaSuccess) {
        return Status;
    }
    if (ExportKeys && !Owner.OrderedKeys) {
        Owner.OrderedKeys = Owner.Data + Offset;
        Offset += KeyBytes;
    }
    if (ExportRows && !Owner.SlotToRowId) {
        Owner.SlotToRowId = reinterpret_cast<uint32_t *>(Owner.Data + Offset);
    }
    Build.Packed = Owner.Data;
    Build.SlotToInput = Owner.SlotToRowId;
    Status = Construct<KeyType>(Build, Workspace, &Direct, Direct.Stream,
                                Project);
    if (Status != PhPilotCudaSuccess) {
        return Status;
    }

    Descriptor.SizeOfStruct = sizeof(Descriptor);
    Descriptor.HashAbiVersion = PH_ONLINE_JIT_HASH_ABI_VERSION;
    Descriptor.Flags = PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT;
    Descriptor.NumParts = Build.NumParts;
    Descriptor.SlotsPerPart = Build.SlotsPerPart;
    Descriptor.RemapCount = (uint32_t)(
        (size_t)Build.NumParts * Build.SlotsPerPart - Count
    );
    Descriptor.TableDataSizeInBytes = Build.PackedSize;
    if constexpr (sizeof(KeyType) == sizeof(PH_KEY128)) {
        const auto &Plan = Project.Projection.Plan;
        Descriptor.DownsizeMode = PH_ONLINE_JIT_CUDA_DOWNSIZE_WIDE;
        Descriptor.MoveMask[0] = Plan.Mask.Low;
        Descriptor.MoveMask[1] = Plan.Mask.High;
        Descriptor.MoveMask[2] = Plan.Seed;
        Descriptor.MoveMask[3] = Plan.LowBits;
        Descriptor.MoveMask[4] = Plan.OutputBits;
    }
    Info.KeySizeInBytes = Build.KeySizeInBytes;
    Info.OriginalKeySizeInBytes = sizeof(KeyType);
    Info.AssignedElementSizeInBytes = 1;
    Info.HashMask = Build.BucketsPerPart;
    Info.IndexMask = (uint32_t)(Count - 1);
    Info.NumberOfKeys = Count;
    Info.NumberOfTableElements = Build.PackedSize;
    Info.Seed1 = (uint32_t)Build.GlobalSeed;
    Info.Seed2 = (uint32_t)(Build.GlobalSeed >> 32);
    return PhPilotCudaSuccess;
}

template<typename KeyType>
int32_t
CreateDeviceTable(
    _In_ const KeyType *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_opt_ const PH_ONLINE_JIT_CUDA_BUILD_OPTIONS *Options,
    _Outptr_ PH_ONLINE_JIT_CUDA_TABLE **TablePointer,
    _In_ PROJECT_KEY<KeyType> Project = {}
    )
{
    PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Defaults = {};
    PH_ONLINE_JIT_CUDA_TABLE *Owner;
    DEVICE_BUILD Direct = {};
    WORKSPACE Workspace;
    int32_t Status;

    if (!TablePointer) {
        return PH_ONLINE_JIT_CUDA_E_INVALID_ARGUMENT;
    }
    *TablePointer = nullptr;
    if (!Options) {
        Defaults.SizeOfStruct = sizeof(Defaults);
        Options = &Defaults;
    }
    if (!Keys || Options->SizeOfStruct < sizeof(*Options) ||
        (Options->Flags & ~(PH_ONLINE_JIT_CUDA_BUILD_ORDERED_KEYS |
                            PH_ONLINE_JIT_CUDA_BUILD_SLOT_TO_ROW_ID)) ||
        (Options->Resource &&
         (Options->Resource->SizeOfStruct < sizeof(*Options->Resource) ||
          Options->Resource->Reserved || !Options->Resource->AllocAsync ||
          !Options->Resource->FreeAsync))) {
        return PH_ONLINE_JIT_CUDA_E_INVALID_ARGUMENT;
    }
    Owner = new (std::nothrow) PH_ONLINE_JIT_CUDA_TABLE{};
    if (!Owner) {
        return PH_ONLINE_JIT_CUDA_E_OUT_OF_MEMORY;
    }
    Direct.Owner = Owner;
    Status = BuildFromDevice(Keys, NumberOfKeys, *Options, Direct, Workspace,
                             Project);
    if (Workspace.Base) {
        if (Status != PhPilotCudaSuccess) {
            //
            // An early failure can leave the control word and inputs in use.
            //
            (void)cudaStreamSynchronize(Direct.Stream);
        }
        if (FreeDeviceBuffer(*Owner, Direct.Stream, Workspace.Base,
                             Workspace.Bytes) &&
            Status == PhPilotCudaSuccess) {
            Status = PhPilotCudaRuntimeError;
        }
    }
    if (Direct.Control && !Options->HostControl &&
        cudaFreeHost(Direct.Control) != cudaSuccess &&
        Status == PhPilotCudaSuccess) {
        Status = PhPilotCudaRuntimeError;
    }
    if (Status != PhPilotCudaSuccess) {
        if (Owner->Data) {
            (void)FreeDeviceBuffer(*Owner, Direct.Stream, Owner->Data,
                                   Owner->Bytes);
        }
        delete Owner;
        return OnlineStatus(Status);
    }
    *TablePointer = Owner;
    return 0;
}

} // namespace

extern "C"
PH_ONLINE_JIT_CUDA_API
int32_t
PhOnlineJitCreateTableFromDeviceKeys32Ex(
    _In_ const uint32_t *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_opt_ const PH_ONLINE_JIT_CUDA_BUILD_OPTIONS *Options,
    _Outptr_ PH_ONLINE_JIT_CUDA_TABLE **TablePointer
    )
{
    return CreateDeviceTable(Keys, NumberOfKeys, Options, TablePointer);
}

extern "C"
PH_ONLINE_JIT_CUDA_API
int32_t
PhOnlineJitCreateTableFromDeviceKeys64Ex(
    _In_ const uint64_t *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_opt_ const PH_ONLINE_JIT_CUDA_BUILD_OPTIONS *Options,
    _Outptr_ PH_ONLINE_JIT_CUDA_TABLE **TablePointer
    )
{
    return CreateDeviceTable(Keys, NumberOfKeys, Options, TablePointer);
}

extern "C"
PH_ONLINE_JIT_CUDA_API
int32_t
PhOnlineJitCreateTableFromDeviceKeys128Ex(
    _In_ const PH_KEY128 *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_ const PH_DOWNSIZE_PLAN128 *Plan,
    _In_opt_ const PH_ONLINE_JIT_CUDA_BUILD_OPTIONS *Options,
    _Outptr_ PH_ONLINE_JIT_CUDA_TABLE **TablePointer
    )
{
    PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Wide = {};
    PROJECT_KEY<PH_KEY128> Project = {};

    if (!TablePointer) {
        return PH_ONLINE_JIT_CUDA_E_INVALID_ARGUMENT;
    }
    *TablePointer = nullptr;
    if (!Plan || !Project.Projection.prepare(*Plan) ||
        (Options && Options->SizeOfStruct < sizeof(Wide))) {
        return PH_ONLINE_JIT_CUDA_E_INVALID_ARGUMENT;
    }
    if (Options) {
        Wide = *Options;
    } else {
        Wide.SizeOfStruct = sizeof(Wide);
    }

    //
    // Request table-owned verification keys by default. Preserve the
    // caller's flags for external buffers so BuildFromDevice rejects
    // an OrderedKeys pointer supplied without its matching flag.
    //

    if (!Wide.OrderedKeys) {
        Wide.Flags |= PH_ONLINE_JIT_CUDA_BUILD_ORDERED_KEYS;
    }
    return CreateDeviceTable(Keys, NumberOfKeys, &Wide, TablePointer, Project);
}

extern "C"
PH_ONLINE_JIT_CUDA_API
int32_t
PhOnlineJitGetCudaDeviceTable(
    _In_ const PH_ONLINE_JIT_CUDA_TABLE *Table,
    _Inout_ PH_ONLINE_JIT_CUDA_DEVICE_TABLE *DeviceTable
    )
{
    if (!Table || !DeviceTable ||
        DeviceTable->SizeOfStruct < sizeof(*DeviceTable)) {
        return PH_ONLINE_JIT_CUDA_E_INVALID_ARGUMENT;
    }
    *DeviceTable = {};
    DeviceTable->SizeOfStruct = sizeof(*DeviceTable);
    DeviceTable->Descriptor = Table->Descriptor;
    DeviceTable->TableData = Table->Data;
    DeviceTable->OrderedKeys = Table->OrderedKeys;
    DeviceTable->SlotToRowId = Table->SlotToRowId;
    return 0;
}

extern "C"
PH_ONLINE_JIT_CUDA_API
int32_t
PhOnlineJitReleaseCudaTable(
    _In_opt_ PH_ONLINE_JIT_CUDA_TABLE *Table,
    _In_opt_ void *Stream
    )
{
    cudaStream_t ReleaseStream = static_cast<cudaStream_t>(Stream);
    int Device;
    int32_t Status;

    if (!Table) {
        return 0;
    }
    if (cudaGetDevice(&Device) != cudaSuccess) {
        return PH_ONLINE_JIT_CUDA_E_RUNTIME;
    }
    if (Device != Table->Device) {
        return PH_ONLINE_JIT_CUDA_E_INVALID_ARGUMENT;
    }
    Status = CheckStream(ReleaseStream, Device);
    if (Status != PhPilotCudaSuccess) {
        return OnlineStatus(Status);
    }
    //
    // Validation failures leave the handle available for retry. Once the
    // free is attempted the handle is consumed, even on a callback error.
    //

    Status = FreeDeviceBuffer(*Table, ReleaseStream, Table->Data, Table->Bytes);
    delete Table;
    return Status == PhPilotCudaSuccess ? 0 : PH_ONLINE_JIT_CUDA_E_RELEASE;
}

#endif // !PH_R11_EXPORT

#endif // !PH_PILOT_COMPACTION_TEST
