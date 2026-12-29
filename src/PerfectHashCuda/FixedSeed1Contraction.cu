/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    FixedSeed1Contraction.cu

Abstract:

    Multi-GPU Fixed-Seed1 collision contraction solver for classic
    power-of-two MultiplyShiftRX tables.

    Stage 1 scores single-leg odd Seed1 candidates across all configured
    GPUs by sub-Poisson pair-collision count c2, then ranks finalists on
    the host by exact equal-sum 4-cycle energy Q2(Seed1).

    Stage 2 contracts each colliding Seed1 bucket (m >= 2 keys) into
    (m - 1) spanning-star key pairs sorted by descending difference
    multiplicity, screens Weyl-strided Seed2 multipliers with early-exit
    lock-free generation-stamped Union-Find, and verifies every survivor
    against the full N-key graph on GPU before returning the winning
    (Seed1, Seed2, HashShift) tuple for standard Chm02 Assign + Verify.

--*/

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <vector>

#define PH_CU

#include <PerfectHash/PerfectHash.h>

EXTERN_C_BEGIN
#include "../PerfectHash/stdafx.h"
#include "../PerfectHash/PerfectHashCu.h"
EXTERN_C_END

namespace {

typedef struct _FIXED_SEED1_PAIR_KEY {
    uint32_t FirstKey;
    uint32_t SecondKey;
} FIXED_SEED1_PAIR_KEY;

typedef struct _FIXED_SEED1_WINNER {
    uint32_t Seed1;
    uint32_t Seed2;
    uint32_t HashShift;
} FIXED_SEED1_WINNER;

typedef struct _FIXED_SEED1_FINALIST {
    uint64_t CycleEnergyQ2;
    uint64_t PairCollisionsC2;
    uint32_t Seed1;
} FIXED_SEED1_FINALIST;

static
uint64_t
SplitMix64Next(
    _Inout_ uint64_t *State
    )
{
    uint64_t Value;

    *State += 0x9e3779b97f4a7c15ULL;
    Value = *State;
    Value = (Value ^ (Value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    Value = (Value ^ (Value >> 27)) * 0x94d049bb133111ebULL;
    return Value ^ (Value >> 31);
}

static
uint64_t
CurrentSteadyMillis(
    VOID
    )
{
    using namespace std::chrono;
    return static_cast<uint64_t>(
        duration_cast<milliseconds>(
            steady_clock::now().time_since_epoch()
        ).count()
    );
}

static
bool
IsSearchCancelled(
    _In_ const PH_CU_FIXED_SEED1_SEARCH *Search,
    _In_ uint64_t DeadlineSteadyMs
    )
{
    if (Search->StopFlag && *Search->StopFlag != 0) {
        return true;
    }
    if (DeadlineSteadyMs != 0 && CurrentSteadyMillis() >= DeadlineSteadyMs) {
        return true;
    }
    return false;
}

__device__
__forceinline__
uint32_t
FixedSeed1UfFind(
    _In_ const unsigned long long * __restrict__ State,
    _In_ uint32_t Generation,
    _In_ uint32_t Vertex,
    _Out_ unsigned long long *RootWord
    )
{
    for (;;) {
        const unsigned long long Word = __ldcg(&State[Vertex]);
        const uint32_t Parent = static_cast<uint32_t>(Word);

        if (static_cast<uint32_t>(Word >> 32) != Generation ||
            Parent == Vertex) {
            *RootWord = Word;
            return Vertex;
        }
        Vertex = Parent;
    }
}

__device__
__forceinline__
bool
FixedSeed1UfUnion(
    _Inout_ unsigned long long * __restrict__ State,
    _In_ uint32_t Generation,
    _In_ uint32_t LeftVertex,
    _In_ uint32_t RightVertex
    )
{
    const unsigned long long GenerationHigh =
        static_cast<unsigned long long>(Generation) << 32;

    if (LeftVertex == RightVertex) {
        return false;
    }

    for (;;) {
        unsigned long long LeftWord;
        unsigned long long RightWord;
        const uint32_t LeftRoot = FixedSeed1UfFind(State,
                                                   Generation,
                                                   LeftVertex,
                                                   &LeftWord);
        const uint32_t RightRoot = FixedSeed1UfFind(State,
                                                    Generation,
                                                    RightVertex,
                                                    &RightWord);

        if (LeftRoot == RightRoot) {
            return false;
        }

        const uint32_t LowRoot = (LeftRoot < RightRoot) ? LeftRoot : RightRoot;
        const uint32_t HighRoot = (LeftRoot < RightRoot) ? RightRoot : LeftRoot;
        const unsigned long long Expected =
            (LeftRoot < RightRoot) ? LeftWord : RightWord;
        const unsigned long long Desired =
            GenerationHigh | static_cast<unsigned long long>(HighRoot);

        if (atomicCAS(&State[LowRoot], Expected, Desired) == Expected) {
            return true;
        }

        LeftVertex = LeftRoot;
        RightVertex = RightRoot;
    }
}

__global__
void
FixedSeed1ScoreC2Kernel(
    _In_ const uint32_t * __restrict__ Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t NumberOfVertices,
    _In_ uint32_t HashShift,
    _In_ const uint32_t * __restrict__ CandidateSeeds,
    _In_ uint32_t NumberOfCandidates,
    _Inout_ uint32_t * __restrict__ AllHistograms,
    _Out_ uint64_t * __restrict__ OutPairCollisions
    )
{
    uint32_t *Histogram =
        AllHistograms + static_cast<size_t>(blockIdx.x) * NumberOfVertices;
    __shared__ unsigned long long SharedPairs;
    uint32_t Generation = 1u;
    uint32_t CandidateIndex;

    for (CandidateIndex = blockIdx.x;
         CandidateIndex < NumberOfCandidates;
         CandidateIndex += gridDim.x) {
        const uint32_t Seed = CandidateSeeds[CandidateIndex];
        uint32_t GenerationHigh;
        unsigned long long LocalPairs = 0ULL;
        uint32_t KeyIndex;

        if (Generation == 0xFFFFu) {
            uint32_t BucketIndex;
            for (BucketIndex = threadIdx.x;
                 BucketIndex < NumberOfVertices;
                 BucketIndex += blockDim.x) {
                Histogram[BucketIndex] = 0u;
            }
            __syncthreads();
            Generation = 1u;
        }
        GenerationHigh = Generation << 16;

        if (threadIdx.x == 0) {
            SharedPairs = 0ULL;
        }
        __syncthreads();

        for (KeyIndex = threadIdx.x;
             KeyIndex < NumberOfKeys;
             KeyIndex += blockDim.x) {
            const uint32_t Bucket = (Keys[KeyIndex] * Seed) >> HashShift;
            uint32_t OldWord = Histogram[Bucket];

            for (;;) {
                const uint32_t CurrentCount =
                    ((OldWord >> 16) == Generation) ? (OldWord & 0xFFFFu) : 0u;
                const uint32_t NextCount =
                    (CurrentCount < 0xFFFFu) ? (CurrentCount + 1u) : 0xFFFFu;
                const uint32_t NewWord = GenerationHigh | NextCount;
                const uint32_t Previous =
                    atomicCAS(&Histogram[Bucket], OldWord, NewWord);

                if (Previous == OldWord) {
                    LocalPairs += CurrentCount;
                    break;
                }
                OldWord = Previous;
            }
        }

        if (LocalPairs > 0ULL) {
            atomicAdd(&SharedPairs, LocalPairs);
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            OutPairCollisions[CandidateIndex] =
                static_cast<uint64_t>(SharedPairs);
        }
        __syncthreads();
        Generation++;
    }
}

__global__
void
FixedSeed1ContractionKernel(
    _In_ const FIXED_SEED1_PAIR_KEY * __restrict__ ContractedPairs,
    _In_ uint32_t NumberOfPairs,
    _In_ const uint32_t * __restrict__ AllKeys,
    _In_ const uint32_t * __restrict__ AllVertex1,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t NumberOfVertices,
    _In_ uint32_t HashShift,
    _In_ uint32_t Seed1,
    _In_ uint32_t HasHighBitKey,
    _In_ uint64_t StartIndex,
    _In_ uint64_t TotalLimit,
    _In_ uint32_t CountPerCta,
    _In_ uint32_t StartGeneration,
    _Inout_ unsigned long long * __restrict__ AllStates,
    _Out_ FIXED_SEED1_WINNER * __restrict__ WinnerOut,
    _Inout_ uint32_t * __restrict__ GlobalStop
    )
{
    unsigned long long *State =
        AllStates + static_cast<size_t>(blockIdx.x) * NumberOfVertices;
    __shared__ int SharedStop;
    const uint32_t WeylMultiplier = 0x9E3779B9u;
    uint32_t Generation = StartGeneration;
    uint32_t Iteration;

    for (Iteration = 0; Iteration < CountPerCta; Iteration++) {
        uint64_t CandidateOffset;
        uint32_t CandidateIndex;
        uint32_t Seed2;
        bool Aborted = false;
        uint32_t BaseIndex;

        if ((Iteration & 7u) == 0u) {
            if (threadIdx.x == 0) {
                SharedStop = (*GlobalStop != 0u) ? 1 : 0;
            }
            __syncthreads();
            if (SharedStop != 0) {
                break;
            }
        }

        CandidateOffset = StartIndex +
                          static_cast<uint64_t>(blockIdx.x) * CountPerCta +
                          Iteration;
        if (CandidateOffset >= TotalLimit) {
            break;
        }
        CandidateIndex = static_cast<uint32_t>(CandidateOffset);

        if (HasHighBitKey != 0u) {
            Seed2 = ((CandidateIndex * WeylMultiplier) << 2) | 2u;
        } else {
            Seed2 = ((CandidateIndex * WeylMultiplier) << 1) | 1u;
        }
        if (Seed2 == Seed1) {
            Generation += 2u;
            continue;
        }

        //
        // Phase A: Early-exit Union-Find on contracted Seed1 collision pairs.
        //

        for (BaseIndex = 0;
             BaseIndex < NumberOfPairs;
             BaseIndex += blockDim.x * 2u) {
            const uint32_t EndIndex =
                min(NumberOfPairs, BaseIndex + blockDim.x * 2u);
            bool Failed = false;
            uint32_t PairIndex;

            for (PairIndex = BaseIndex + threadIdx.x;
                 PairIndex < EndIndex;
                 PairIndex += blockDim.x) {
                const FIXED_SEED1_PAIR_KEY Pair = ContractedPairs[PairIndex];
                const uint32_t LeftVertex = (Pair.FirstKey * Seed2) >> HashShift;
                const uint32_t RightVertex =
                    (Pair.SecondKey * Seed2) >> HashShift;

                if (!FixedSeed1UfUnion(State,
                                       Generation,
                                       LeftVertex,
                                       RightVertex)) {
                    Failed = true;
                    break;
                }
            }
            if (__syncthreads_or(Failed)) {
                Aborted = true;
                break;
            }
        }
        Generation++;

        if (Aborted) {
            continue;
        }

        //
        // Phase B: Exact full N-key Union-Find verification on GPU.
        //

        for (BaseIndex = 0;
             BaseIndex < NumberOfKeys;
             BaseIndex += blockDim.x * 4u) {
            const uint32_t EndIndex =
                min(NumberOfKeys, BaseIndex + blockDim.x * 4u);
            bool Failed = false;
            uint32_t KeyIndex;

            for (KeyIndex = BaseIndex + threadIdx.x;
                 KeyIndex < EndIndex;
                 KeyIndex += blockDim.x) {
                const uint32_t Vertex1 = AllVertex1[KeyIndex];
                const uint32_t Vertex2 =
                    (AllKeys[KeyIndex] * Seed2) >> HashShift;

                if (!FixedSeed1UfUnion(State, Generation, Vertex1, Vertex2)) {
                    Failed = true;
                    break;
                }
            }
            if (__syncthreads_or(Failed)) {
                Aborted = true;
                break;
            }
        }
        Generation++;

        if (!Aborted && threadIdx.x == 0) {
            if (atomicCAS(GlobalStop, 0u, 1u) == 0u) {
                WinnerOut->Seed1 = Seed1;
                WinnerOut->Seed2 = Seed2;
                WinnerOut->HashShift = HashShift;
            }
        }
        __syncthreads();
    }
}

static
void
BuildFixedSeed1ContractedPairs(
    _In_ const uint32_t *HostKeys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t NumberOfVertices,
    _In_ uint32_t HashShift,
    _In_ uint32_t Seed1,
    _In_ bool NeedPairs,
    _Out_opt_ std::vector<uint32_t> *OutVertex1,
    _Out_opt_ std::vector<FIXED_SEED1_PAIR_KEY> *OutPairs,
    _Out_ uint64_t *OutCycleEnergyQ2
    )
{
    typedef struct _RAW_PAIR {
        uint32_t FirstKey;
        uint32_t SecondKey;
        uint32_t Delta;
        uint32_t DeltaCount;
    } RAW_PAIR;

    std::vector<uint32_t> BucketCounts(NumberOfVertices, 0u);
    std::vector<uint32_t> BucketOffsets(NumberOfVertices + 1u, 0u);
    std::vector<uint32_t> BucketCursor;
    std::vector<uint32_t> BucketKeys(NumberOfKeys);
    std::vector<uint32_t> LocalVertex1(NumberOfKeys);
    std::vector<RAW_PAIR> RawPairs;
    std::unordered_map<uint32_t, uint32_t> DeltaCounts;
    uint64_t CycleEnergyQ2 = 0ULL;
    uint32_t KeyIndex;
    uint32_t BucketIndex;
    size_t PairIndex;

    for (KeyIndex = 0; KeyIndex < NumberOfKeys; KeyIndex++) {
        const uint32_t Key = HostKeys[KeyIndex];
        const uint32_t Bucket = (Key * Seed1) >> HashShift;

        LocalVertex1[KeyIndex] = Bucket;
        BucketCounts[Bucket]++;
    }

    for (BucketIndex = 0; BucketIndex < NumberOfVertices; BucketIndex++) {
        BucketOffsets[BucketIndex + 1u] =
            BucketOffsets[BucketIndex] + BucketCounts[BucketIndex];
    }
    BucketCursor = BucketOffsets;
    for (KeyIndex = 0; KeyIndex < NumberOfKeys; KeyIndex++) {
        const uint32_t Bucket = LocalVertex1[KeyIndex];

        BucketKeys[BucketCursor[Bucket]++] = HostKeys[KeyIndex];
    }

    for (BucketIndex = 0; BucketIndex < NumberOfVertices; BucketIndex++) {
        const uint32_t Begin = BucketOffsets[BucketIndex];
        const uint32_t End = BucketOffsets[BucketIndex + 1u];
        uint32_t MemberIndex;

        if (End - Begin < 2u) {
            continue;
        }
        std::sort(BucketKeys.begin() + Begin, BucketKeys.begin() + End);
        for (MemberIndex = Begin + 1u; MemberIndex < End; MemberIndex++) {
            const uint32_t Delta = BucketKeys[MemberIndex] - BucketKeys[Begin];

            if (NeedPairs) {
                RawPairs.push_back({ BucketKeys[Begin],
                                     BucketKeys[MemberIndex],
                                     Delta,
                                     0u });
            }
            DeltaCounts[Delta]++;
        }
    }

    for (const auto &Entry : DeltaCounts) {
        const uint64_t Count = Entry.second;

        CycleEnergyQ2 += (Count * (Count - 1ULL)) / 2ULL;
    }

    *OutCycleEnergyQ2 = CycleEnergyQ2;
    if (!NeedPairs) {
        return;
    }

    for (PairIndex = 0; PairIndex < RawPairs.size(); PairIndex++) {
        RawPairs[PairIndex].DeltaCount = DeltaCounts[RawPairs[PairIndex].Delta];
    }

    std::sort(
        RawPairs.begin(),
        RawPairs.end(),
        [](const RAW_PAIR &Left, const RAW_PAIR &Right) {
            if (Left.DeltaCount != Right.DeltaCount) {
                return Left.DeltaCount > Right.DeltaCount;
            }
            return Left.Delta < Right.Delta;
        }
    );

    if (OutVertex1) {
        *OutVertex1 = std::move(LocalVertex1);
    }
    if (OutPairs) {
        OutPairs->resize(RawPairs.size());
        for (PairIndex = 0; PairIndex < RawPairs.size(); PairIndex++) {
            (*OutPairs)[PairIndex].FirstKey = RawPairs[PairIndex].FirstKey;
            (*OutPairs)[PairIndex].SecondKey = RawPairs[PairIndex].SecondKey;
        }
    }
}

static
uint32_t
ComputeCtasForDevice(
    _In_ int DeviceOrdinal,
    _In_ size_t BytesPerCta
    )
{
    cudaDeviceProp Prop;
    size_t FreeBytes = 0;
    size_t TotalBytes = 0;
    size_t BudgetBytes;
    const size_t FourGiB = static_cast<size_t>(4ULL << 30);
    uint32_t TargetCtas;
    uint32_t MaxByMemory;

    if (cudaGetDeviceProperties(&Prop, DeviceOrdinal) != cudaSuccess ||
        cudaMemGetInfo(&FreeBytes, &TotalBytes) != cudaSuccess ||
        BytesPerCta == 0) {
        return 0;
    }

    //
    // Cap scratch allocation at half of currently free device VRAM (and at
    // most 4 GiB) so multi-tenant and Chm02 primary contexts stay healthy
    // while allowing full 2x-SM occupancy on high-VRAM Blackwell GPUs.
    //

    BudgetBytes = FreeBytes / 2;

    if (BudgetBytes > FourGiB) {
        BudgetBytes = FourGiB;
    }
    if (BudgetBytes < BytesPerCta) {
        return 0;
    }

    MaxByMemory = static_cast<uint32_t>(BudgetBytes / BytesPerCta);
    TargetCtas = static_cast<uint32_t>(Prop.multiProcessorCount) * 2u;
    if (TargetCtas > MaxByMemory) {
        TargetCtas = MaxByMemory;
    }
    if (TargetCtas == 0) {
        TargetCtas = 1u;
    }
    return TargetCtas;
}

} // namespace

EXTERN_C
#ifdef PH_WINDOWS
__declspec(dllexport)
#endif
HOST
HRESULT
STDAPICALLTYPE
GraphCuSearchFixedSeed1Contraction(
    _In_ PPH_CU_FIXED_SEED1_SEARCH Search,
    _Out_ PPH_CU_FIXED_SEED1_RESULT OutResult
    )
{
    uint32_t NumberOfKeys;
    uint32_t NumberOfVertices;
    uint32_t HashShift;
    uint32_t NumberOfDevices;
    uint32_t CandidateCount;
    uint32_t KeepCount;
    uint32_t HasHighBitKey = 0u;
    uint32_t KeyIndex;
    uint32_t CandidateIndex;
    uint64_t RngState;
    uint64_t DeadlineSteadyMs = 0ULL;
    uint64_t TotalAttempts = 0ULL;
    uint64_t MaxAttempts;
    size_t KeyBytes;
    std::vector<int> Devices;
    std::vector<uint32_t> CandidateSeeds;
    std::vector<uint64_t> CandidateC2;
    std::vector<uint32_t> Order;
    std::vector<FIXED_SEED1_FINALIST> Finalists;
    std::atomic<HRESULT> WorkerError{ S_OK };
    uint32_t FinalistIndex;
    const uint32_t *HostKeys32;

    if (!Search || !OutResult ||
        Search->SizeOfStruct != sizeof(*Search) ||
        OutResult->SizeOfStruct != sizeof(*OutResult) ||
        !Search->HostKeys || !Search->DeviceOrdinals ||
        Search->NumberOfKeys == 0 || Search->NumberOfVertices == 0 ||
        Search->HashShift == 0 || Search->HashShift >= 32 ||
        Search->NumberOfDevices == 0) {
        return E_INVALIDARG;
    }

    std::memset(OutResult, 0, sizeof(*OutResult));
    OutResult->SizeOfStruct = sizeof(*OutResult);

    HostKeys32 = reinterpret_cast<const uint32_t *>(Search->HostKeys);
    NumberOfKeys = Search->NumberOfKeys;
    NumberOfVertices = Search->NumberOfVertices;
    HashShift = Search->HashShift;
    if (NumberOfVertices != (1u << (32u - HashShift))) {
        return E_INVALIDARG;
    }

    if (Search->TimeoutMilliseconds != 0ULL) {
        DeadlineSteadyMs = CurrentSteadyMillis() + Search->TimeoutMilliseconds;
    }

    MaxAttempts = Search->MaxAttempts;
    KeyBytes = static_cast<size_t>(NumberOfKeys) * sizeof(uint32_t);

    for (KeyIndex = 0; KeyIndex < NumberOfKeys; KeyIndex++) {
        if (HostKeys32[KeyIndex] == 0x80000000u) {
            HasHighBitKey = 1u;
            break;
        }
    }

    for (CandidateIndex = 0;
         CandidateIndex < Search->NumberOfDevices;
         CandidateIndex++) {
        const int Ordinal =
            static_cast<int>(Search->DeviceOrdinals[CandidateIndex]);

        if (std::find(Devices.begin(), Devices.end(), Ordinal) ==
            Devices.end()) {
            Devices.push_back(Ordinal);
        }
    }
    NumberOfDevices = static_cast<uint32_t>(Devices.size());
    if (NumberOfDevices == 0) {
        return E_INVALIDARG;
    }

    //
    // Stage 1: Score single-leg odd Seed1 candidates across all configured
    // GPUs by pair-collision count c2 in interruptible chunks. Scale the
    // candidate pool smoothly with key count and GPU count, and reserve at
    // least 75% of any active solve timeout for Stage 2.
    //

    CandidateCount = NumberOfKeys;
    if (CandidateCount < 4096u) {
        CandidateCount = 4096u;
    }
    {
        const uint32_t MaxCandidates =
            std::min<uint32_t>(131072u, 32768u * NumberOfDevices);

        if (CandidateCount > MaxCandidates) {
            CandidateCount = MaxCandidates;
        }
    }

    CandidateSeeds.resize(CandidateCount);
    CandidateC2.assign(CandidateCount, UINT64_MAX);
    RngState = Search->BaseSeed ^ 0x243f6a8885a308d3ULL;
    for (CandidateIndex = 0; CandidateIndex < CandidateCount; CandidateIndex++) {
        CandidateSeeds[CandidateIndex] =
            static_cast<uint32_t>(SplitMix64Next(&RngState)) | 1u;
    }

    {
        const uint64_t Stage1DeadlineMs =
            (Search->TimeoutMilliseconds != 0ULL) ?
                (CurrentSteadyMillis() +
                 std::max<uint64_t>(250ULL, Search->TimeoutMilliseconds / 4ULL)) :
                0ULL;
        std::atomic<uint32_t> NextCandidate{ 0u };
        std::atomic<uint32_t> ScoredCount{ 0u };
        std::vector<std::thread> Stage1Workers;
        uint32_t DeviceSlot;

        Stage1Workers.reserve(NumberOfDevices);
        for (DeviceSlot = 0; DeviceSlot < NumberOfDevices; DeviceSlot++) {
            Stage1Workers.emplace_back([&, DeviceSlot]() {
                const int Ordinal = Devices[DeviceSlot];
                uint32_t *DeviceKeys = nullptr;
                uint32_t *DeviceCandidates = nullptr;
                uint32_t *DeviceHistograms = nullptr;
                uint64_t *DeviceC2 = nullptr;
                uint32_t Ctas;
                uint32_t ChunkSize;
                size_t HistBytes;
                cudaError_t Err;

                if (cudaSetDevice(Ordinal) != cudaSuccess) {
                    WorkerError.store(PH_E_CUDA_DRIVER_API_CALL_FAILED);
                    return;
                }

                Ctas = ComputeCtasForDevice(
                    Ordinal,
                    static_cast<size_t>(NumberOfVertices) * sizeof(uint32_t)
                );
                if (Ctas == 0u) {
                    WorkerError.store(E_OUTOFMEMORY);
                    return;
                }
                ChunkSize = std::max<uint32_t>(Ctas * 2u, 256u);
                if (ChunkSize > CandidateCount) {
                    ChunkSize = CandidateCount;
                }
                HistBytes = static_cast<size_t>(Ctas) * NumberOfVertices *
                            sizeof(uint32_t);

                Err = cudaMalloc(&DeviceKeys, KeyBytes);
                if (Err == cudaSuccess) {
                    Err = cudaMalloc(&DeviceCandidates,
                                     ChunkSize * sizeof(uint32_t));
                }
                if (Err == cudaSuccess) {
                    Err = cudaMalloc(&DeviceHistograms, HistBytes);
                }
                if (Err == cudaSuccess) {
                    Err = cudaMalloc(&DeviceC2, ChunkSize * sizeof(uint64_t));
                }
                if (Err == cudaSuccess) {
                    Err = cudaMemcpy(DeviceKeys,
                                     HostKeys32,
                                     KeyBytes,
                                     cudaMemcpyHostToDevice);
                }

                while (Err == cudaSuccess &&
                       SUCCEEDED(WorkerError.load()) &&
                       !IsSearchCancelled(Search, DeadlineSteadyMs)) {
                    uint32_t Start;
                    uint32_t Count;

                    if (Stage1DeadlineMs != 0ULL &&
                        ScoredCount.load(std::memory_order_relaxed) > 0u &&
                        CurrentSteadyMillis() >= Stage1DeadlineMs) {
                        break;
                    }

                    Start = NextCandidate.fetch_add(ChunkSize);
                    if (Start >= CandidateCount) {
                        break;
                    }
                    Count = std::min(ChunkSize, CandidateCount - Start);

                    Err = cudaMemcpy(DeviceCandidates,
                                     CandidateSeeds.data() + Start,
                                     Count * sizeof(uint32_t),
                                     cudaMemcpyHostToDevice);
                    if (Err == cudaSuccess) {
                        Err = cudaMemset(DeviceHistograms, 0, HistBytes);
                    }
                    if (Err == cudaSuccess) {
                        FixedSeed1ScoreC2Kernel<<<Ctas, 256>>>(
                            DeviceKeys,
                            NumberOfKeys,
                            NumberOfVertices,
                            HashShift,
                            DeviceCandidates,
                            Count,
                            DeviceHistograms,
                            DeviceC2
                        );
                        Err = cudaGetLastError();
                    }
                    if (Err == cudaSuccess) {
                        Err = cudaDeviceSynchronize();
                    }
                    if (Err == cudaSuccess) {
                        Err = cudaMemcpy(CandidateC2.data() + Start,
                                         DeviceC2,
                                         Count * sizeof(uint64_t),
                                         cudaMemcpyDeviceToHost);
                    }
                    if (Err == cudaSuccess) {
                        ScoredCount.fetch_add(Count, std::memory_order_relaxed);
                    }
                }
                if (Err != cudaSuccess) {
                    WorkerError.store(
                        Err == cudaErrorMemoryAllocation ?
                            E_OUTOFMEMORY : PH_E_CUDA_DRIVER_API_CALL_FAILED
                    );
                }

                if (DeviceC2) {
                    cudaFree(DeviceC2);
                }
                if (DeviceHistograms) {
                    cudaFree(DeviceHistograms);
                }
                if (DeviceCandidates) {
                    cudaFree(DeviceCandidates);
                }
                if (DeviceKeys) {
                    cudaFree(DeviceKeys);
                }
            });
        }
        for (auto &Thread : Stage1Workers) {
            Thread.join();
        }
        OutResult->Seed1CandidatesScored = ScoredCount.load();
    }

    if (FAILED(WorkerError.load())) {
        return WorkerError.load();
    }

    if (IsSearchCancelled(Search, DeadlineSteadyMs)) {
        return (DeadlineSteadyMs != 0 &&
                CurrentSteadyMillis() >= DeadlineSteadyMs) ?
                   PH_I_SOLVE_TIMEOUT_EXPIRED : PH_S_GRAPH_SOLVING_STOPPED;
    }

    Order.reserve(CandidateCount);
    for (CandidateIndex = 0; CandidateIndex < CandidateCount; CandidateIndex++) {
        if (CandidateC2[CandidateIndex] != UINT64_MAX) {
            Order.push_back(CandidateIndex);
        }
    }
    if (Order.empty()) {
        return PH_I_SOLVE_TIMEOUT_EXPIRED;
    }
    KeepCount = std::min<uint32_t>(64u, static_cast<uint32_t>(Order.size()));
    std::nth_element(
        Order.begin(),
        Order.begin() + KeepCount,
        Order.end(),
        [&](uint32_t Left, uint32_t Right) {
            return CandidateC2[Left] < CandidateC2[Right];
        }
    );

    Finalists.reserve(KeepCount);
    {
        for (FinalistIndex = 0; FinalistIndex < KeepCount; FinalistIndex++) {
            const uint32_t Idx = Order[FinalistIndex];
            const uint32_t Seed1 = CandidateSeeds[Idx];
            uint64_t CycleEnergyQ2 = 0ULL;

            if (IsSearchCancelled(Search, DeadlineSteadyMs)) {
                break;
            }

            BuildFixedSeed1ContractedPairs(HostKeys32,
                                           NumberOfKeys,
                                           NumberOfVertices,
                                           HashShift,
                                           Seed1,
                                           false,
                                           nullptr,
                                           nullptr,
                                           &CycleEnergyQ2);
            Finalists.push_back({ CycleEnergyQ2, CandidateC2[Idx], Seed1 });
        }
    }

    std::sort(
        Finalists.begin(),
        Finalists.end(),
        [](const FIXED_SEED1_FINALIST &Left,
           const FIXED_SEED1_FINALIST &Right) {
            if (Left.CycleEnergyQ2 != Right.CycleEnergyQ2) {
                return Left.CycleEnergyQ2 < Right.CycleEnergyQ2;
            }
            return Left.PairCollisionsC2 < Right.PairCollisionsC2;
        }
    );

    //
    // Stage 2: Sweep Weyl-strided Seed2 multipliers against each finalist
    // Seed1 using Fixed-Seed1 collision contraction across all GPUs.
    //

    {
        const uint64_t MaxOddPerSeed1 =
            (HasHighBitKey != 0u) ? (1ULL << 30) : (1ULL << 31);
        std::vector<uint32_t> HostVertex1;
        std::vector<FIXED_SEED1_PAIR_KEY> HostPairs;

        for (FinalistIndex = 0;
             FinalistIndex < Finalists.size();
             FinalistIndex++) {
            const uint32_t Seed1 = Finalists[FinalistIndex].Seed1;
            uint64_t UnusedQ2 = 0ULL;
            std::atomic<uint32_t> FoundWinner{ 0u };
            std::atomic<uint64_t> NextIndex{ 0ULL };
            std::atomic<uint64_t> SweptAttempts{ 0ULL };
            FIXED_SEED1_WINNER WinningSeeds = {};
            int WinningOrdinal = -1;
            std::mutex WinnerMutex;
            std::vector<std::thread> Stage2Workers;
            uint32_t DeviceSlot;

            if (IsSearchCancelled(Search, DeadlineSteadyMs)) {
                break;
            }
            if (MaxAttempts != 0ULL && TotalAttempts >= MaxAttempts) {
                break;
            }

            BuildFixedSeed1ContractedPairs(HostKeys32,
                                           NumberOfKeys,
                                           NumberOfVertices,
                                           HashShift,
                                           Seed1,
                                           true,
                                           &HostVertex1,
                                           &HostPairs,
                                           &UnusedQ2);

            Stage2Workers.reserve(NumberOfDevices);
            for (DeviceSlot = 0; DeviceSlot < NumberOfDevices; DeviceSlot++) {
                Stage2Workers.emplace_back([&, DeviceSlot]() {
                    const int Ordinal = Devices[DeviceSlot];
                    const uint32_t CountPerCta = 256u;
                    uint32_t Ctas;
                    size_t StateBytes;
                    size_t PairBytes;
                    FIXED_SEED1_PAIR_KEY *DevicePairs = nullptr;
                    uint32_t *DeviceKeys = nullptr;
                    uint32_t *DeviceVertex1 = nullptr;
                    unsigned long long *DeviceStates = nullptr;
                    FIXED_SEED1_WINNER *DeviceWinner = nullptr;
                    uint32_t *DeviceStop = nullptr;
                    uint32_t CurrentGen = 1u;
                    cudaError_t Err;

                    if (cudaSetDevice(Ordinal) != cudaSuccess) {
                        WorkerError.store(PH_E_CUDA_DRIVER_API_CALL_FAILED);
                        return;
                    }

                    Ctas = ComputeCtasForDevice(
                        Ordinal,
                        static_cast<size_t>(NumberOfVertices) *
                            sizeof(unsigned long long)
                    );
                    if (Ctas == 0u) {
                        WorkerError.store(E_OUTOFMEMORY);
                        return;
                    }

                    StateBytes = static_cast<size_t>(Ctas) * NumberOfVertices *
                                 sizeof(unsigned long long);
                    PairBytes = std::max<size_t>(1, HostPairs.size()) *
                                sizeof(FIXED_SEED1_PAIR_KEY);

                    Err = cudaMalloc(&DevicePairs, PairBytes);
                    if (Err == cudaSuccess) {
                        Err = cudaMalloc(&DeviceKeys, KeyBytes);
                    }
                    if (Err == cudaSuccess) {
                        Err = cudaMalloc(&DeviceVertex1, KeyBytes);
                    }
                    if (Err == cudaSuccess) {
                        Err = cudaMalloc(&DeviceStates, StateBytes);
                    }
                    if (Err == cudaSuccess) {
                        Err = cudaMalloc(&DeviceWinner,
                                         sizeof(FIXED_SEED1_WINNER));
                    }
                    if (Err == cudaSuccess) {
                        Err = cudaMalloc(&DeviceStop, sizeof(uint32_t));
                    }
                    if (Err == cudaSuccess && !HostPairs.empty()) {
                        Err = cudaMemcpy(DevicePairs,
                                         HostPairs.data(),
                                         HostPairs.size() *
                                             sizeof(FIXED_SEED1_PAIR_KEY),
                                         cudaMemcpyHostToDevice);
                    }
                    if (Err == cudaSuccess) {
                        Err = cudaMemcpy(DeviceKeys,
                                         HostKeys32,
                                         KeyBytes,
                                         cudaMemcpyHostToDevice);
                    }
                    if (Err == cudaSuccess) {
                        Err = cudaMemcpy(DeviceVertex1,
                                         HostVertex1.data(),
                                         KeyBytes,
                                         cudaMemcpyHostToDevice);
                    }
                    if (Err == cudaSuccess) {
                        Err = cudaMemset(DeviceStates, 0, StateBytes);
                    }

                    const uint64_t WaveSpan =
                        static_cast<uint64_t>(Ctas) * CountPerCta;

                    while (Err == cudaSuccess &&
                           FoundWinner.load(std::memory_order_relaxed) == 0u &&
                           SUCCEEDED(WorkerError.load()) &&
                           !IsSearchCancelled(Search, DeadlineSteadyMs)) {
                        uint64_t StartIdx;
                        uint64_t EndIdx;
                        uint64_t AllowedLimit = MaxOddPerSeed1;
                        uint32_t HostStop = 0u;

                        if (MaxAttempts != 0ULL) {
                            const uint64_t Seed1Budget =
                                (MaxAttempts > TotalAttempts) ?
                                    (MaxAttempts - TotalAttempts) : 0ULL;
                            if (Seed1Budget < AllowedLimit) {
                                AllowedLimit = Seed1Budget;
                            }
                        }

                        StartIdx = NextIndex.fetch_add(WaveSpan);
                        if (StartIdx >= AllowedLimit) {
                            break;
                        }
                        EndIdx = std::min(StartIdx + WaveSpan, AllowedLimit);

                        if (CurrentGen > 0xE0000000u) {
                            Err = cudaMemset(DeviceStates, 0, StateBytes);
                            if (Err != cudaSuccess) {
                                break;
                            }
                            CurrentGen = 1u;
                        }

                        Err = cudaMemset(DeviceStop, 0, sizeof(uint32_t));
                        if (Err != cudaSuccess) {
                            break;
                        }

                        FixedSeed1ContractionKernel<<<Ctas, 128>>>(
                            DevicePairs,
                            static_cast<uint32_t>(HostPairs.size()),
                            DeviceKeys,
                            DeviceVertex1,
                            NumberOfKeys,
                            NumberOfVertices,
                            HashShift,
                            Seed1,
                            HasHighBitKey,
                            StartIdx,
                            EndIdx,
                            CountPerCta,
                            CurrentGen,
                            DeviceStates,
                            DeviceWinner,
                            DeviceStop
                        );
                        Err = cudaGetLastError();
                        if (Err == cudaSuccess) {
                            Err = cudaDeviceSynchronize();
                        }
                        if (Err != cudaSuccess) {
                            break;
                        }

                        CurrentGen += (CountPerCta * 2u) + 4u;
                        SweptAttempts.fetch_add(EndIdx - StartIdx);

                        Err = cudaMemcpy(&HostStop,
                                         DeviceStop,
                                         sizeof(uint32_t),
                                         cudaMemcpyDeviceToHost);
                        if (Err != cudaSuccess) {
                            break;
                        }
                        if (HostStop != 0u) {
                            FIXED_SEED1_WINNER LocalWinner = {};
                            Err = cudaMemcpy(&LocalWinner,
                                             DeviceWinner,
                                             sizeof(LocalWinner),
                                             cudaMemcpyDeviceToHost);
                            if (Err == cudaSuccess) {
                                std::lock_guard<std::mutex> Lock(WinnerMutex);
                                if (FoundWinner.exchange(1u) == 0u) {
                                    WinningSeeds = LocalWinner;
                                    WinningOrdinal = Ordinal;
                                }
                            }
                            break;
                        }
                    }

                    if (Err != cudaSuccess) {
                        WorkerError.store(
                            Err == cudaErrorMemoryAllocation ?
                                E_OUTOFMEMORY :
                                PH_E_CUDA_DRIVER_API_CALL_FAILED
                        );
                    }

                    if (DeviceStop) {
                        cudaFree(DeviceStop);
                    }
                    if (DeviceWinner) {
                        cudaFree(DeviceWinner);
                    }
                    if (DeviceStates) {
                        cudaFree(DeviceStates);
                    }
                    if (DeviceVertex1) {
                        cudaFree(DeviceVertex1);
                    }
                    if (DeviceKeys) {
                        cudaFree(DeviceKeys);
                    }
                    if (DevicePairs) {
                        cudaFree(DevicePairs);
                    }
                });
            }

            for (auto &Thread : Stage2Workers) {
                Thread.join();
            }

            TotalAttempts += SweptAttempts.load();
            if (FAILED(WorkerError.load())) {
                break;
            }
            if (FoundWinner.load() != 0u) {
                OutResult->Found = 1u;
                OutResult->Seed1 = WinningSeeds.Seed1;
                OutResult->Seed2 = WinningSeeds.Seed2;
                OutResult->Seed3 = WinningSeeds.HashShift;
                OutResult->WinningDeviceOrdinal =
                    static_cast<uint32_t>(WinningOrdinal);
                OutResult->TotalAttempts = TotalAttempts;
                OutResult->ContractedPairs = HostPairs.size();
                break;
            }
        }
    }

    if (FAILED(WorkerError.load())) {
        return WorkerError.load();
    }

    OutResult->TotalAttempts = TotalAttempts;
    if (OutResult->Found != 0u) {
        return S_OK;
    }
    if (DeadlineSteadyMs != 0ULL &&
        CurrentSteadyMillis() >= DeadlineSteadyMs) {
        return PH_I_SOLVE_TIMEOUT_EXPIRED;
    }
    if (Search->StopFlag && *Search->StopFlag != 0) {
        return PH_S_GRAPH_SOLVING_STOPPED;
    }
    if (MaxAttempts != 0ULL && TotalAttempts >= MaxAttempts) {
        return PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED;
    }
    return PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
