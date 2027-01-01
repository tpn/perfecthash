/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaLink64Bench.c

Abstract:

    Benchmark the Link64 solver and the CUDA locality helpers.

    Every variant solves the same keys with the same seeds, so each timed
    solve is checked against a host solution that has itself been checked
    key by key: a solved table always maps every key to its own index.

    Variants take turns in alternating order, forward then reverse, so
    that drift in clocks, caches and neighbors falls on all of them
    alike.  Naming a variant twice gives a like-for-like control whose
    ratio shows the noise floor.  Each timed device run follows untimed
    runs of the same variant, so that no sample inherits an idle device
    from whatever ran before it.  Before those, the persisting share of
    L2 is reset, so that no variant inherits lines another one pinned.

    The first run of each variant in a size is reported apart from the
    samples.  It follows the seed search, which has already loaded the
    core kernels, so it shows the first use of that variant's own kernels
    and buffers and is no measure of a cold process.  The --Create runs
    are fresh processes and are the ones to read for cold costs.

    In-process variants:

        host            Serial union-find on the calling thread.
        link64          Build and resolve on the device.
        build           The build alone, which decides acyclicity.
        verify          link64 plus the device verification pass.
        prestrip        link64 with the degree-one pre-strip.
        reject          link64 on seeds whose graph is cyclic.
        vmm             Forest and assigned in a large mapping.
        window          link64 with a persisting cache window.
        staged          Upload keys, solve, download assigned (pageable).
        numa            staged, from registered staging memory on a node.
        zerocopy        Keys and assigned addressed in place.
        pair            Two seed sets, one after the other.
        pair-streams    Two seed sets at once on two ordinary streams.
        partition       Concurrent seeds on a device divided by count.
        partition-vmm   Concurrent seeds with each lane's working set
                        mapped in that lane's locality domain.
        screen          Many seed sets at once in shared memory.
        screen-global   The same seed sets, one build at a time.

    Partition runs require a matching stream and memory domain whenever
    the device reports a domain split. A count split exercises the launch
    path on a device without locality domains.

    Staging memory prefers the host node nearest the device or the node
    named by --HostNuma. The notes report whether the kernel accepted
    the preference and where it placed the sampled pages.

    With --Create, the same keys also go through the table-create
    program, alternating between the peeling solver and PH_CUDA_LINK64.
    Each run is a fresh process on the same random stream, so both make
    the same attempts and choose the same seeds, and the phases the two
    solvers replace are compared as the program itself timed them.

--*/

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <PerfectHash/PerfectHash.h>
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __linux__
#include <unistd.h>
#include <sys/syscall.h>
#endif

#include <PerfectHash/PerfectHashCudaLink64.h>
#include <PerfectHash/PerfectHashCudaLocality.h>

#define MAXIMUM_VARIANTS 24
#define MAXIMUM_SAMPLES 4096
#define MAXIMUM_SIZES 16
#define SCREEN_CANDIDATES 256u

typedef enum _BENCH_VARIANT_ID {
    VariantHost = 0,
    VariantLink64,
    VariantBuild,
    VariantVerify,
    VariantPrestrip,
    VariantReject,
    VariantVmm,
    VariantWindow,
    VariantStaged,
    VariantNuma,
    VariantZeroCopy,
    VariantPair,
    VariantPairStreams,
    VariantPartition,
    VariantPartitionVmm,
    VariantScreen,
    VariantScreenGlobal,
    VariantCount
} BENCH_VARIANT_ID;

static const char *VariantNames[VariantCount] = {
    "host",
    "link64",
    "build",
    "verify",
    "prestrip",
    "reject",
    "vmm",
    "window",
    "staged",
    "numa",
    "zerocopy",
    "pair",
    "pair-streams",
    "partition",
    "partition-vmm",
    "screen",
    "screen-global",
};

typedef struct _BENCH_HASH {
    const char *Name;
    PERFECT_HASH_HASH_FUNCTION_ID Id;
    ULONG NumberOfSeeds;
} BENCH_HASH;

static const BENCH_HASH Hashes[] = {
    { "MultiplyShiftR", PerfectHashHashMultiplyShiftRFunctionId, 3 },
    { "MultiplyShiftRX", PerfectHashHashMultiplyShiftRXFunctionId, 3 },
    { "Mulshrolate2RX", PerfectHashHashMulshrolate2RXFunctionId, 3 },
    { "Mulshrolate4RX", PerfectHashHashMulshrolate4RXFunctionId, 5 },
    { "XorShiftMultiplyRX", PerfectHashHashXorShiftMultiplyRXFunctionId, 3 },
    { "MultiplyXorShiftMultiplyRX",
      PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId, 5 },
};

typedef struct _BENCH_OPTIONS {
    ULONG Sizes[MAXIMUM_SIZES];
    ULONG NumberOfSizes;
    BENCH_VARIANT_ID Variants[MAXIMUM_VARIANTS];
    ULONG NumberOfVariants;
    const BENCH_HASH *Hash;
    ULONG Layout;
    ULONG Ratio;
    ULONG Rounds;
    ULONG Prime;
    ULONG Threads;
    ULONG KeysPerThread;
    ULONG Partitions;
    ULONG MaximumAttempts;
    LONG HostNuma;
    BOOLEAN HostNumaGiven;
    ULONGLONG Seed;
    const char *Create;
    const char *WorkDirectory;
    const char *Csv;
    BOOLEAN InfoOnly;
} BENCH_OPTIONS;

typedef struct _BENCH_SERIES {
    BENCH_VARIANT_ID Id;
    BOOLEAN Available;
    ULONG Count;
    ULONG Verified;
    const char *Note;
    double First;
    double Samples[MAXIMUM_SAMPLES];
} BENCH_SERIES;

//
// Everything one size needs.  Lane 1 exists so that two seed sets can be
// solved at once.
//

typedef struct _BENCH_STATE {
    PH_CU_LOCALITY_INFO Info;
    INT Device;

    ULONG NumberOfKeys;
    SIZE_T KeyBytes;
    SIZE_T LinkBytes;
    SIZE_T AssignedBytes;
    SIZE_T ScratchBytes;

    PULONG Keys;
    PULONGLONG HostLink;
    PULONG Oracle[2];
    PULONG Readback;
    ULONG Seeds[2][PH_CU_LINK64_MAX_SEEDS];
    ULONG CyclicSeeds[PH_CU_LINK64_MAX_SEEDS];
    BOOLEAN HaveCyclic;
    ULONG AttemptsToSolve[2];

    PH_CU_LINK64_REQUEST Shape;

    PULONG DeviceKeys;
    PULONGLONG DeviceLink[2];
    PVOID DeviceAssigned[2];
    PULONG DeviceScratch;
    PPH_CU_LINK64_STATUS DeviceStatus[2];
    cudaStream_t Streams[2];

    PH_CU_LARGE_ALLOCATION LargeLink;
    PH_CU_LARGE_ALLOCATION LargeAssigned;

    //
    // Host memory.  HostNode is the node staging memory is asked for,
    // or -1.  Each registration and each preference is tracked on its own,
    // so that whatever was obtained is what gets released and reported.
    //

    LONG HostNode;

    PULONG NumaKeys;
    PULONG NumaAssigned;
    BOOLEAN NumaKeysRegistered;
    BOOLEAN NumaAssignedRegistered;
    BOOLEAN NumaPreferred;

    PULONG UnifiedKeys;
    PULONG UnifiedAssigned;
    BOOLEAN UnifiedIsHost;
    BOOLEAN UnifiedPreferred;

    //
    // Partitions, and for partition-vmm each lane's own mappings.
    //

    PH_CU_PARTITION_SET Partitions;
    PH_CU_LARGE_ALLOCATION LaneLink[2];
    PH_CU_LARGE_ALLOCATION LaneAssigned[2];
    PH_CU_LARGE_ALLOCATION LaneKeys[2];
    PH_CU_LARGE_ALLOCATION LaneStatus[2];

    PULONG SeedTable;
    PULONG DeviceSeedTable;
    PULONG DeviceVerdicts;
    PULONG Verdicts;
    PULONG VerdictReadback;
    ULONG ScreenWinner;

    char NumaNote[160];
    char ZeroCopyNote[160];
    char PartitionNote[160];
    char PartitionVmmNote[224];
} BENCH_STATE;

static BENCH_OPTIONS Options;
static BENCH_STATE State;
static ULONGLONG RandomState;

//
// Set while an untimed run primes the device.  Only timed runs are
// verified, and every timed run is.
//

static BOOLEAN Priming;

#define CHECK(Expression)                                                   \
    do {                                                                    \
        if (!(Expression)) {                                                \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, #Expression); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

#define CUDA_CHECK(Call)                                                 \
    do {                                                                 \
        cudaError_t Error_ = (Call);                                     \
        if (Error_ != cudaSuccess) {                                     \
            fprintf(stderr, "%s:%d %s failed: %s\n", __FILE__, __LINE__, \
                    #Call, cudaGetErrorString(Error_));                  \
            return 1;                                                    \
        }                                                                \
    } while (0)

static
double
NowMicroseconds(
    VOID
    )
{
#ifdef PH_WINDOWS
    LARGE_INTEGER Counter;
    LARGE_INTEGER Frequency;

    QueryPerformanceCounter(&Counter);
    QueryPerformanceFrequency(&Frequency);
    return (double)Counter.QuadPart * 1e6 / (double)Frequency.QuadPart;
#else
    struct timespec Time;

    clock_gettime(CLOCK_MONOTONIC, &Time);
    return (double)Time.tv_sec * 1e6 + (double)Time.tv_nsec / 1e3;
#endif
}

static
ULONGLONG
NextRandom(
    VOID
    )
{
    ULONGLONG Value;

    RandomState += 0x9e3779b97f4a7c15ull;
    Value = RandomState;
    Value = (Value ^ (Value >> 30)) * 0xbf58476d1ce4e5b9ull;
    Value = (Value ^ (Value >> 27)) * 0x94d049bb133111ebull;
    return Value ^ (Value >> 31);
}

static
ULONG
MixKey(
    _In_ ULONG Value
    )
{
    Value ^= Value >> 16;
    Value *= 0x85ebca6bu;
    Value ^= Value >> 13;
    Value *= 0xc2b2ae35u;
    Value ^= Value >> 16;
    return Value;
}

//
// Round up to a power of two in 64 bits.  The caller checks the result
// against the range of a vertex count before narrowing it.
//

static
ULONGLONG
RoundUpPowerOfTwo(
    _In_ ULONGLONG Value
    )
{
    ULONGLONG Result = 1;

    while (Result < Value && Result < (1ull << 62)) {
        Result <<= 1;
    }
    return Result;
}

static
ULONG
Log2(
    _In_ ULONG Value
    )
{
    ULONG Result = 0;

    while (Value > 1) {
        Value >>= 1;
        Result++;
    }
    return Result;
}

static
int
CompareKeys(
    const void *Left,
    const void *Right
    )
{
    const ULONG First = *(const ULONG *)Left;
    const ULONG Second = *(const ULONG *)Right;

    return (First > Second) - (First < Second);
}

static
int
CompareSamples(
    const void *Left,
    const void *Right
    )
{
    const double First = *(const double *)Left;
    const double Second = *(const double *)Right;

    return (First > Second) - (First < Second);
}

//
// Describe the graph for a key count.  Ratio is the size of each bank
// as a percentage of the key count.  The sizes are worked out in 64 bits
// and checked against what a request can carry, so a key count or ratio
// that is too large is refused here and never wraps into a small graph.
//

#define MAXIMUM_KEYS 0x7fffffffu
#define MAXIMUM_BANK_VERTICES 0x7fffffffull
#define MAXIMUM_POWER_OF_TWO_VERTICES (1ull << 30)

static
BOOLEAN
InitializeShape(
    _Out_ PPH_CU_LINK64_REQUEST Request,
    _In_ ULONG NumberOfKeys
    )
{
    const ULONGLONG Edges = RoundUpPowerOfTwo(NumberOfKeys);
    const ULONGLONG Bank = ((ULONGLONG)NumberOfKeys * Options.Ratio) / 100 +
                           2;
    ULONGLONG Vertices;

    memset(Request, 0, sizeof(*Request));
    Request->SizeOfStruct = sizeof(*Request);
    Request->HashFunctionId = Options.Hash->Id;
    Request->Layout = Options.Layout;
    Request->AssignedBytes = sizeof(ULONG);
    Request->NumberOfKeys = NumberOfKeys;
    Request->ThreadsPerBlock = Options.Threads;
    Request->MinimumKeysPerThread = Options.KeysPerThread;

    if (!NumberOfKeys || NumberOfKeys > MAXIMUM_KEYS) {
        return FALSE;
    }

    switch (Options.Layout) {
        case PH_CU_LINK64_LAYOUT_FAST_RANGE:
            Vertices = Bank | 1;
            if (Vertices > MAXIMUM_BANK_VERTICES) {
                return FALSE;
            }
            Request->Bank1Vertices = (ULONG)Vertices;
            Request->Bank2Vertices = (ULONG)Vertices;
            Request->NumberOfVertices = (ULONG)(2 * Vertices);
            Request->AssignedMask = 0xffffffffu;
            break;

        case PH_CU_LINK64_LAYOUT_BIPARTITE_POW2:
            Vertices = RoundUpPowerOfTwo(Bank);
            if (Vertices > MAXIMUM_POWER_OF_TWO_VERTICES) {
                return FALSE;
            }
            Request->Bank1Vertices = (ULONG)Vertices;
            Request->VertexMask = Request->Bank1Vertices - 1;
            Request->NumberOfVertices = Request->Bank1Vertices * 2;
            Request->AssignedMask = (ULONG)(Edges - 1);
            break;

        default:
            Vertices = RoundUpPowerOfTwo(2 * Bank);
            if (Vertices > MAXIMUM_POWER_OF_TWO_VERTICES) {
                return FALSE;
            }
            Request->Bank1Vertices = (ULONG)Vertices;
            Request->VertexMask = Request->Bank1Vertices - 1;
            Request->NumberOfVertices = Request->Bank1Vertices;
            Request->AssignedMask = (ULONG)(Edges - 1);
            break;
    }
    return TRUE;
}

static
BOOLEAN
IsVariantSelected(
    _In_ BENCH_VARIANT_ID Id
    )
{
    ULONG Index;

    for (Index = 0; Index < Options.NumberOfVariants; Index++) {
        if (Options.Variants[Index] == Id) {
            return TRUE;
        }
    }
    return FALSE;
}

//
// Copy pageable host memory to the device and wait for it.  The copy can
// return before the transfer has finished, and the non-blocking streams
// that go on to read the data do not wait for the default stream.  This
// runs during setup, outside every timed interval.
//

static
INT
Upload(
    _Out_writes_bytes_(Bytes) PVOID Destination,
    _In_reads_bytes_(Bytes) const VOID *Source,
    _In_ SIZE_T Bytes
    )
{
    CUDA_CHECK(cudaMemcpy(Destination, Source, Bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}

//
// Return the device's L2 to a common state before a variant runs, so
// that lines a persisting window pinned for one variant are not still
// withheld from the next.  This runs outside every timed interval.
//

static
INT
ResetCacheState(
    VOID
    )
{
    if (State.Info.MaximumPersistingL2CacheSizeInBytes) {
        CUDA_CHECK(cudaCtxResetPersistingL2Cache());
    }
    return 0;
}

//
// Report the host node that backs a range, from its first, middle and
// last pages, which must be present.  Returns -1 when the platform
// cannot say and -2 when the three disagree.
//

#define PAGE_NODE_UNKNOWN (-1)
#define PAGE_NODE_MIXED (-2)

static
LONG
QueryPageNode(
    _In_ const VOID *Address
    )
{
#ifdef __linux__
    int Node = -1;

    //
    // MPOL_F_NODE | MPOL_F_ADDR returns the node of the page at Address.
    //

    if (syscall(SYS_get_mempolicy, &Node, NULL, 0ul, Address, 3ul) != 0) {
        return PAGE_NODE_UNKNOWN;
    }
    return (LONG)Node;
#else
    (void)Address;
    return PAGE_NODE_UNKNOWN;
#endif
}

static
LONG
QueryRangeNode(
    _In_reads_bytes_(Bytes) const VOID *Base,
    _In_ SIZE_T Bytes
    )
{
    const BYTE *Bytes0 = (const BYTE *)Base;
    const LONG First = QueryPageNode(Bytes0);
    const LONG Middle = QueryPageNode(Bytes0 + Bytes / 2);
    const LONG Last = QueryPageNode(Bytes0 + Bytes - 1);

    return (First == Middle && Middle == Last) ? First : PAGE_NODE_MIXED;
}

//
// Say what is known about a pair of host buffers: what was requested of
// them, whether the kernel accepted the preference, and where the pages
// are.  Nothing here claims huge pages, which were only requested.
//

static
VOID
DescribeHostMemory(
    _Out_writes_(Size) char *Note,
    _In_ SIZE_T Size,
    _In_ const char *Treatment,
    _In_ BOOLEAN Preferred,
    _In_ LONG PageNode
    )
{
    char Pages[40];

    if (PageNode >= 0) {
        snprintf(Pages, sizeof(Pages), "pages on node %d", (int)PageNode);
    } else if (PageNode == PAGE_NODE_MIXED) {
        snprintf(Pages, sizeof(Pages), "pages on several nodes");
    } else {
        snprintf(Pages, sizeof(Pages), "page node unknown");
    }

    if (State.HostNode < 0) {
        snprintf(Note, Size, "%s, no preferred node, %s", Treatment, Pages);
    } else {
        snprintf(Note, Size, "%s, %s node %d, %s", Treatment,
                 Preferred ? "prefers" : "could not request",
                 (int)State.HostNode, Pages);
    }
}

static
VOID
RandomizeSeeds(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _Out_writes_(PH_CU_LINK64_MAX_SEEDS) PULONG Seeds
    )
{
    ULONG Index;
    ULONG Byte1;
    ULONG Byte2;
    ULONG Byte3;
    ULONG Shift;

    for (Index = 0; Index < PH_CU_LINK64_MAX_SEEDS; Index++) {
        Seeds[Index] = Index < Options.Hash->NumberOfSeeds ?
            ((ULONG)NextRandom() | 1u) : 0;
    }

    Byte1 = (ULONG)NextRandom() & 31u;
    Byte2 = 1u + (ULONG)(NextRandom() % 31u);
    Byte3 = 1u + (ULONG)(NextRandom() % 31u);
    if (Request->Layout != PH_CU_LINK64_LAYOUT_FAST_RANGE) {
        Shift = 32u - Log2(Request->VertexMask + 1u);
        Byte1 = Shift & 31u;
        if (Request->HashFunctionId ==
            PerfectHashHashMultiplyShiftRFunctionId) {
            Byte2 = Shift & 31u;
        }
    }
    Seeds[2] = Byte1 | (Byte2 << 8) | (Byte3 << 16);
}

//
// A request for one lane, on that lane's device buffers.
//

static
VOID
MakeRequest(
    _Out_ PPH_CU_LINK64_REQUEST Request,
    _In_ ULONG Lane
    )
{
    *Request = State.Shape;
    memcpy(Request->Seeds, State.Seeds[Lane], sizeof(Request->Seeds));
    Request->Keys = State.DeviceKeys;
    Request->Link = State.DeviceLink[Lane];
    Request->Assigned = State.DeviceAssigned[Lane];
    Request->Scratch = State.DeviceScratch;
    Request->Status = State.DeviceStatus[Lane];
    Request->Stream = State.Streams[Lane];
}

//
// Check every key of a solution directly.
//

static
INT
CheckBijection(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_ const ULONG *Assigned
    )
{
    ULONG Index;
    ULONG Vertex1;
    ULONG Vertex2;

    for (Index = 0; Index < Request->NumberOfKeys; Index++) {
        CHECK(PhCuLink64HashKey(Request, State.Keys[Index], &Vertex1,
                                &Vertex2));
        CHECK(Vertex1 != Vertex2);
        CHECK(((Assigned[Vertex1] + Assigned[Vertex2]) &
               Request->AssignedMask) == Index);
    }
    return 0;
}

//
// Confirm that the device's assigned array for a lane matches the
// host solution for that lane's seeds.  The pre-strip assigns leaves
// its own way, so that result is checked key by key instead.
//

static
INT
VerifyLane(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_ ULONG Lane,
    _In_ const VOID *Assigned,
    _In_ BOOLEAN OnDevice
    )
{
    const ULONG *Values = (const ULONG *)Assigned;

    if (Priming) {
        return 0;
    }
    if (OnDevice) {
        CUDA_CHECK(cudaMemcpy(State.Readback, Assigned, State.AssignedBytes,
                              cudaMemcpyDeviceToHost));
        Values = State.Readback;
    }
    if (Request->Flags.Prestrip) {
        return CheckBijection(Request, Values);
    }
    CHECK(memcmp(Values, State.Oracle[Lane], State.AssignedBytes) == 0);
    return 0;
}

//
// Search for seeds whose graph is acyclic, using the device.  Remember
// the first cyclic set seen on the way.
//

static
INT
FindSeeds(
    _In_ ULONG Lane
    )
{
    PH_CU_LINK64_REQUEST Request;
    PH_CU_LINK64_STATUS Status;
    HRESULT Result;
    ULONG Attempt;

    for (Attempt = 1; Attempt <= Options.MaximumAttempts; Attempt++) {
        RandomizeSeeds(&State.Shape, State.Seeds[Lane]);
        MakeRequest(&Request, Lane);
        Result = PhCuLink64Solve(&Request, &Status);
        if (Result == S_OK) {
            State.AttemptsToSolve[Lane] = Attempt;
            return 0;
        }
        CHECK(Result == PH_E_GRAPH_CYCLIC_FAILURE ||
              Result == PH_E_GRAPH_VERTEX_COLLISION_FAILURE);
        if (!State.HaveCyclic && Result == PH_E_GRAPH_CYCLIC_FAILURE) {
            memcpy(State.CyclicSeeds, State.Seeds[Lane],
                   sizeof(State.CyclicSeeds));
            State.HaveCyclic = TRUE;
        }
    }
    fprintf(stderr, "No acyclic graph in %u attempts.\n",
            (unsigned)Options.MaximumAttempts);
    return 1;
}

//
// Keep looking for a cyclic graph when the search for acyclic ones did
// not meet one, and confirm the verdict on the host.
//

static
INT
FindCyclicSeeds(
    VOID
    )
{
    PH_CU_LINK64_REQUEST Request;
    PH_CU_LINK64_STATUS Status;
    HRESULT Result;
    ULONG Attempt;

    for (Attempt = 0; !State.HaveCyclic && Attempt < 256; Attempt++) {
        MakeRequest(&Request, 0);
        RandomizeSeeds(&State.Shape, Request.Seeds);
        if (PhCuLink64Solve(&Request, &Status) ==
            PH_E_GRAPH_CYCLIC_FAILURE) {
            memcpy(State.CyclicSeeds, Request.Seeds,
                   sizeof(State.CyclicSeeds));
            State.HaveCyclic = TRUE;
        }
    }
    if (State.HaveCyclic) {
        Request = State.Shape;
        memcpy(Request.Seeds, State.CyclicSeeds, sizeof(Request.Seeds));
        Request.Keys = State.Keys;
        Request.Link = State.HostLink;
        Request.Assigned = State.Readback;
        //
        // A classic graph can contain both a cycle and a self-loop.
        // The first detected cause can differ between solvers and runs.
        //
        Result = PhCuLink64SolveHost(&Request);
        CHECK(Result == PH_E_GRAPH_CYCLIC_FAILURE ||
              Result == PH_E_GRAPH_VERTEX_COLLISION_FAILURE);
    }
    return 0;
}

//
// Solve one lane on the host and check the solution key by key.
//

static
INT
BuildOracle(
    _In_ ULONG Lane
    )
{
    PH_CU_LINK64_REQUEST Request = State.Shape;

    memcpy(Request.Seeds, State.Seeds[Lane], sizeof(Request.Seeds));
    Request.Keys = State.Keys;
    Request.Link = State.HostLink;
    Request.Assigned = State.Oracle[Lane];
    CHECK(PhCuLink64SolveHost(&Request) == S_OK);
    CHECK(!CheckBijection(&Request, State.Oracle[Lane]));
    return 0;
}

//
// Allocate what a size needs.  Optional facilities that the device
// lacks leave their variants unavailable.
//

static
INT
PrepareSize(
    _In_ ULONG NumberOfKeys
    )
{
    const INT Device = State.Device;
    const PH_CU_LOCALITY_INFO Info = State.Info;
    PH_CU_HOST_ALLOC_FLAGS HostFlags = { 0 };
    PH_CU_PARTITION_CREATE_FLAGS PartitionFlags = { 0 };
    PH_CU_LOCALITY_INFO HostInfo;
    PPH_CU_PARTITION Partition;
    SIZE_T Words;
    ULONG Index;
    ULONG Lane;
    ULONG Candidate;
    HRESULT Result;

    memset(&State, 0, sizeof(State));
    State.Device = Device;
    State.Info = Info;
    State.NumberOfKeys = NumberOfKeys;
    if (!InitializeShape(&State.Shape, NumberOfKeys)) {
        fprintf(stderr, "keys=%u ratio=%u: this layout cannot hold a graph "
                "that large.\n", (unsigned)NumberOfKeys,
                (unsigned)Options.Ratio);
        return 1;
    }

    Words = ((SIZE_T)State.Shape.NumberOfVertices + 31) >> 5;
    State.KeyBytes = (SIZE_T)NumberOfKeys * sizeof(ULONG);
    State.LinkBytes = (SIZE_T)State.Shape.NumberOfVertices *
                      sizeof(ULONGLONG);
    State.AssignedBytes = (SIZE_T)State.Shape.NumberOfVertices *
                          sizeof(ULONG);
    State.ScratchBytes = 2 * Words * sizeof(ULONG);

    State.Keys = (PULONG)malloc(State.KeyBytes);
    State.HostLink = (PULONGLONG)malloc(State.LinkBytes);
    State.Oracle[0] = (PULONG)malloc(State.AssignedBytes);
    State.Oracle[1] = (PULONG)malloc(State.AssignedBytes);
    State.Readback = (PULONG)malloc(State.AssignedBytes);
    CHECK(State.Keys && State.HostLink && State.Oracle[0] &&
          State.Oracle[1] && State.Readback);

    //
    // Distinct keys in ascending order, as a key file holds them.
    //

    for (Index = 0; Index < NumberOfKeys; Index++) {
        State.Keys[Index] = MixKey(Index + 1u);
    }
    qsort(State.Keys, NumberOfKeys, sizeof(ULONG), CompareKeys);

    CUDA_CHECK(cudaMalloc((PVOID *)&State.DeviceKeys, State.KeyBytes));
    CUDA_CHECK(cudaMalloc((PVOID *)&State.DeviceScratch,
                          State.ScratchBytes));
    for (Lane = 0; Lane < 2; Lane++) {
        CUDA_CHECK(cudaMalloc((PVOID *)&State.DeviceLink[Lane],
                              State.LinkBytes));
        CUDA_CHECK(cudaMalloc(&State.DeviceAssigned[Lane],
                              State.AssignedBytes));
        CUDA_CHECK(cudaMalloc((PVOID *)&State.DeviceStatus[Lane],
                              sizeof(PH_CU_LINK64_STATUS)));
        CUDA_CHECK(cudaStreamCreateWithFlags(&State.Streams[Lane],
                                             cudaStreamNonBlocking));
    }
    CHECK(!Upload(State.DeviceKeys, State.Keys, State.KeyBytes));

    for (Lane = 0; Lane < 2; Lane++) {
        CHECK(!FindSeeds(Lane));
        CHECK(!BuildOracle(Lane));
    }
    CHECK(!FindCyclicSeeds());

    //
    // Large mappings.
    //

    (void)PhCuLargeAllocate(State.Device, State.LinkBytes,
                            PH_CU_NO_LOCALITY_DOMAIN, &State.LargeLink);
    (void)PhCuLargeAllocate(State.Device, State.AssignedBytes,
                            PH_CU_NO_LOCALITY_DOMAIN, &State.LargeAssigned);

    //
    // Staging memory on a host node: the one nearest the device, or the
    // one the command line names.  A preference the kernel refuses
    // leaves usable memory, so keep it and report what happened.
    //

    HostInfo = State.Info;
    if (Options.HostNumaGiven) {
        HostInfo.HostNumaNode = Options.HostNuma;
    }
    State.HostNode = HostInfo.HostNumaNode;

    HostFlags.HugePages = TRUE;
    HostFlags.Prefault = TRUE;
    HostFlags.Bind = TRUE;
    Result = PhCuLocalityAllocateHost(&HostInfo, State.KeyBytes, &HostFlags,
                                      (PVOID *)&State.NumaKeys);
    State.NumaPreferred = (BOOLEAN)(Result == S_OK);
    if (SUCCEEDED(Result)) {
        Result = PhCuLocalityAllocateHost(&HostInfo, State.AssignedBytes,
                                          &HostFlags,
                                          (PVOID *)&State.NumaAssigned);
        State.NumaPreferred = (BOOLEAN)(State.NumaPreferred && Result == S_OK);
    }
    if (State.NumaKeys && State.NumaAssigned) {
        memcpy(State.NumaKeys, State.Keys, State.KeyBytes);
        if (cudaHostRegister(State.NumaKeys, State.KeyBytes,
                             cudaHostRegisterDefault) == cudaSuccess) {
            State.NumaKeysRegistered = TRUE;
            if (cudaHostRegister(State.NumaAssigned, State.AssignedBytes,
                                 cudaHostRegisterDefault) == cudaSuccess) {
                State.NumaAssignedRegistered = TRUE;
            }
        }
        if (!State.NumaAssignedRegistered) {
            (void)cudaGetLastError();
        }
        DescribeHostMemory(
            State.NumaNote, sizeof(State.NumaNote),
            "registered, prefaulted, THP requested", State.NumaPreferred,
            QueryRangeNode(State.NumaKeys, State.KeyBytes));
    }

    //
    // Memory both sides address: host memory where the device shares
    // the host page tables, and unified memory elsewhere.
    //

    if (State.Info.IsCoherentHost) {
        State.UnifiedIsHost = TRUE;
        Result = PhCuLocalityAllocateHost(&HostInfo, State.KeyBytes,
                                          &HostFlags,
                                          (PVOID *)&State.UnifiedKeys);
        State.UnifiedPreferred = (BOOLEAN)(Result == S_OK);
        if (SUCCEEDED(Result)) {
            Result = PhCuLocalityAllocateHost(
                &HostInfo, State.AssignedBytes, &HostFlags,
                (PVOID *)&State.UnifiedAssigned);
            State.UnifiedPreferred = (BOOLEAN)(State.UnifiedPreferred &&
                                           Result == S_OK);
        }
    } else if (cudaMallocManaged((PVOID *)&State.UnifiedKeys, State.KeyBytes,
                                 cudaMemAttachGlobal) != cudaSuccess) {
        (void)cudaGetLastError();
        State.UnifiedKeys = NULL;
    } else if (cudaMallocManaged((PVOID *)&State.UnifiedAssigned,
                                 State.AssignedBytes,
                                 cudaMemAttachGlobal) != cudaSuccess) {

        //
        // The keys stay allocated and are released with everything else.
        //

        (void)cudaGetLastError();
        State.UnifiedAssigned = NULL;
    }
    if (State.UnifiedKeys && State.UnifiedAssigned) {
        memcpy(State.UnifiedKeys, State.Keys, State.KeyBytes);
        if (State.UnifiedIsHost) {
            DescribeHostMemory(
                State.ZeroCopyNote, sizeof(State.ZeroCopyNote),
                "host memory in place, prefaulted, THP requested",
                State.UnifiedPreferred,
                QueryRangeNode(State.UnifiedKeys, State.KeyBytes));
        } else {
            snprintf(State.ZeroCopyNote, sizeof(State.ZeroCopyNote),
                     "unified memory stands in for shared page tables");
        }
    }

    //
    // Partitions.  A device with one locality domain is divided by count
    // so that the same path can be measured anywhere, and the note says
    // which of the two happened.
    //

    PartitionFlags.Force = TRUE;
    if (FAILED(PhCuPartitionCreate(State.Device, Options.Partitions,
                                   &PartitionFlags,
                                   &State.Partitions))) {
        State.Partitions.NumberOfPartitions = 0;
    }
    if (State.Partitions.NumberOfPartitions >= 2) {
        Partition = State.Partitions.Partitions;
        if (State.Partitions.SplitByLocalityDomain) {
            snprintf(State.PartitionNote, sizeof(State.PartitionNote),
                     "split by locality domain: lane 0 domain %d %u SMs, "
                     "lane 1 domain %d %u SMs",
                     (int)Partition[0].LocalityDomainId,
                     (unsigned)Partition[0].MultiprocessorCount,
                     (int)Partition[1].LocalityDomainId,
                     (unsigned)Partition[1].MultiprocessorCount);
        } else {
            snprintf(State.PartitionNote, sizeof(State.PartitionNote),
                     "divided by count, not by locality domain: %u + %u SMs",
                     (unsigned)Partition[0].MultiprocessorCount,
                     (unsigned)Partition[1].MultiprocessorCount);
        }
    }

    //
    // A domain stream is useful only with matching physical pages.
    //

    if (State.Partitions.SplitByLocalityDomain &&
        IsVariantSelected(VariantPartitionVmm)) {
        for (Lane = 0; Lane < 2; Lane++) {
            if (PhCuPartitionAllocate(&State.Partitions, Lane, State.LinkBytes,
                                      &State.LaneLink[Lane]) != S_OK ||
                PhCuPartitionAllocate(&State.Partitions, Lane,
                                      State.AssignedBytes,
                                      &State.LaneAssigned[Lane]) != S_OK ||
                PhCuPartitionAllocate(&State.Partitions, Lane, State.KeyBytes,
                                      &State.LaneKeys[Lane]) != S_OK ||
                PhCuPartitionAllocate(&State.Partitions, Lane,
                                      sizeof(PH_CU_LINK64_STATUS),
                                      &State.LaneStatus[Lane]) != S_OK) {
                break;
            }
            CHECK(!Upload((PVOID)(ULONG_PTR)State.LaneKeys[Lane].Address,
                          State.Keys, State.KeyBytes));
        }
        snprintf(State.PartitionVmmNote, sizeof(State.PartitionVmmNote),
                 "%s; memory domain forest/assigned: lane 0 %d/%d, lane 1 "
                 "%d/%d (-1 is the whole device), mapped %u",
                 State.Partitions.SplitByLocalityDomain ?
                     "SMs by locality domain" : "SMs by count",
                 (int)State.LaneLink[0].LocalityDomainId,
                 (int)State.LaneAssigned[0].LocalityDomainId,
                 (int)State.LaneLink[1].LocalityDomainId,
                 (int)State.LaneAssigned[1].LocalityDomainId,
                 (unsigned)(State.LaneLink[0].UsesVirtualMemoryManagement &&
                            State.LaneLink[1].UsesVirtualMemoryManagement));
    }

    //
    // Screen candidates: the acyclic seeds of lane 0 go last, so the
    // screen has to work through the others to find them.
    //

    if (State.Shape.NumberOfVertices <= PhCuLink64ScreenMaximumVertices()) {
        State.SeedTable = (PULONG)malloc(SCREEN_CANDIDATES *
                                         PH_CU_LINK64_MAX_SEEDS *
                                         sizeof(ULONG));
        State.Verdicts = (PULONG)malloc(SCREEN_CANDIDATES * sizeof(ULONG));

        //
        // The verdicts come back one word per candidate, whatever the
        // size of the graph, so they have a buffer of their own.
        //

        State.VerdictReadback = (PULONG)malloc(SCREEN_CANDIDATES *
                                               sizeof(ULONG));
        CHECK(State.SeedTable && State.Verdicts && State.VerdictReadback);
        for (Candidate = 0; Candidate < SCREEN_CANDIDATES; Candidate++) {
            PH_CU_LINK64_REQUEST Request = State.Shape;
            PULONG Row = &State.SeedTable[Candidate *
                                          PH_CU_LINK64_MAX_SEEDS];

            if (Candidate + 1 == SCREEN_CANDIDATES) {
                memcpy(Row, State.Seeds[0], sizeof(State.Seeds[0]));
            } else {
                RandomizeSeeds(&State.Shape, Row);
            }
            memcpy(Request.Seeds, Row, sizeof(Request.Seeds));
            Request.Keys = State.Keys;
            Request.Link = State.HostLink;
            Request.Assigned = State.Readback;
            State.Verdicts[Candidate] =
                SUCCEEDED(PhCuLink64SolveHost(&Request));
        }
        State.ScreenWinner = PH_CU_LINK64_SCREEN_NO_WINNER;
        for (Candidate = 0; Candidate < SCREEN_CANDIDATES; Candidate++) {
            if (State.Verdicts[Candidate]) {
                State.ScreenWinner = Candidate;
                break;
            }
        }
        CUDA_CHECK(cudaMalloc((PVOID *)&State.DeviceSeedTable,
                              SCREEN_CANDIDATES * PH_CU_LINK64_MAX_SEEDS *
                              sizeof(ULONG)));
        CUDA_CHECK(cudaMalloc((PVOID *)&State.DeviceVerdicts,
                              SCREEN_CANDIDATES * sizeof(ULONG)));
        CHECK(!Upload(State.DeviceSeedTable, State.SeedTable,
                      SCREEN_CANDIDATES * PH_CU_LINK64_MAX_SEEDS *
                      sizeof(ULONG)));
    }
    return 0;
}

static
INT
ReleaseSize(
    VOID
    )
{
    ULONG Lane;

    CUDA_CHECK(cudaDeviceSynchronize());
    PhCuPartitionDestroy(&State.Partitions);
    PhCuLargeFree(&State.LargeLink);
    PhCuLargeFree(&State.LargeAssigned);
    for (Lane = 0; Lane < 2; Lane++) {
        PhCuLargeFree(&State.LaneLink[Lane]);
        PhCuLargeFree(&State.LaneAssigned[Lane]);
        PhCuLargeFree(&State.LaneKeys[Lane]);
        PhCuLargeFree(&State.LaneStatus[Lane]);
    }
    if (State.NumaKeysRegistered) {
        CUDA_CHECK(cudaHostUnregister(State.NumaKeys));
    }
    if (State.NumaAssignedRegistered) {
        CUDA_CHECK(cudaHostUnregister(State.NumaAssigned));
    }
    PhCuLocalityFreeHost(State.NumaKeys, State.KeyBytes);
    PhCuLocalityFreeHost(State.NumaAssigned, State.AssignedBytes);
    if (State.UnifiedIsHost) {
        PhCuLocalityFreeHost(State.UnifiedKeys, State.KeyBytes);
        PhCuLocalityFreeHost(State.UnifiedAssigned, State.AssignedBytes);
    } else {
        CUDA_CHECK(cudaFree(State.UnifiedKeys));
        CUDA_CHECK(cudaFree(State.UnifiedAssigned));
    }
    for (Lane = 0; Lane < 2; Lane++) {
        CUDA_CHECK(cudaFree(State.DeviceLink[Lane]));
        CUDA_CHECK(cudaFree(State.DeviceAssigned[Lane]));
        CUDA_CHECK(cudaFree(State.DeviceStatus[Lane]));
        CUDA_CHECK(cudaStreamDestroy(State.Streams[Lane]));
        free(State.Oracle[Lane]);
    }
    CUDA_CHECK(cudaFree(State.DeviceKeys));
    CUDA_CHECK(cudaFree(State.DeviceScratch));
    CUDA_CHECK(cudaFree(State.DeviceSeedTable));
    CUDA_CHECK(cudaFree(State.DeviceVerdicts));
    free(State.Keys);
    free(State.HostLink);
    free(State.Readback);
    free(State.SeedTable);
    free(State.Verdicts);
    free(State.VerdictReadback);
    return 0;
}

//
// Run one variant once.  Elapsed receives the timed interval, and the
// result is verified after the clock stops.
//

static
INT
RunVariant(
    _Inout_ BENCH_SERIES *Series,
    _Out_ double *Elapsed
    )
{
    PH_CU_LINK64_REQUEST Requests[2];
    PH_CU_LINK64_STATUS Status;
    PH_CU_LINK64_SCREEN Screen;
    HRESULT Result;
    double Start;
    ULONGLONG SavedLimit = 0;
    ULONG Lane;
    ULONG Candidate;
    ULONG Index;
    ULONG Sum = 0;

    *Elapsed = 0;
    MakeRequest(&Requests[0], 0);
    MakeRequest(&Requests[1], 1);

    switch (Series->Id) {
        case VariantHost:
            Requests[0].Keys = State.Keys;
            Requests[0].Link = State.HostLink;
            Requests[0].Assigned = State.Readback;
            Start = NowMicroseconds();
            Result = PhCuLink64SolveHost(&Requests[0]);
            *Elapsed = NowMicroseconds() - Start;
            CHECK(Result == S_OK);
            CHECK(!VerifyLane(&Requests[0], 0, State.Readback, FALSE));
            break;

        case VariantVerify:
        case VariantPrestrip:
        case VariantLink64:
            if (Series->Id == VariantVerify) {
                Requests[0].Flags.Verify = TRUE;
            } else if (Series->Id == VariantPrestrip) {
                Requests[0].Flags.Prestrip = TRUE;
            }
            Start = NowMicroseconds();
            Result = PhCuLink64Solve(&Requests[0], &Status);
            *Elapsed = NowMicroseconds() - Start;
            CHECK(Result == S_OK);
            CHECK(!VerifyLane(&Requests[0], 0, Requests[0].Assigned, TRUE));
            break;

        case VariantBuild:
            Start = NowMicroseconds();
            CHECK(PhCuLink64SubmitBuild(&Requests[0]) == S_OK);
            Result = PhCuLink64Collect(&Requests[0], &Status);
            *Elapsed = NowMicroseconds() - Start;
            CHECK(Result == S_OK);
            CHECK(Status.Abort == PH_CU_LINK64_ABORT_NONE);
            Series->Count++;
            Series->Verified++;
            return 0;

        case VariantReject:
            if (!State.HaveCyclic) {
                Series->Note = "no cyclic seeds were seen";
                Series->Available = FALSE;
                return 0;
            }
            memcpy(Requests[0].Seeds, State.CyclicSeeds,
                   sizeof(Requests[0].Seeds));
            Start = NowMicroseconds();
            Result = PhCuLink64Solve(&Requests[0], &Status);
            *Elapsed = NowMicroseconds() - Start;
            CHECK(Result == PH_E_GRAPH_CYCLIC_FAILURE ||
                  Result == PH_E_GRAPH_VERTEX_COLLISION_FAILURE);
            Series->Count++;
            Series->Verified++;
            return 0;

        case VariantVmm:
            if (!State.LargeLink.UsesVirtualMemoryManagement ||
                !State.LargeAssigned.Address) {
                Series->Note = "below the large mapping threshold";
                Series->Available = FALSE;
                return 0;
            }
            Requests[0].Link = (PULONGLONG)(ULONG_PTR)State.LargeLink.Address;
            Requests[0].Assigned = (PVOID)(ULONG_PTR)
                State.LargeAssigned.Address;
            Start = NowMicroseconds();
            Result = PhCuLink64Solve(&Requests[0], &Status);
            *Elapsed = NowMicroseconds() - Start;
            CHECK(Result == S_OK);
            CHECK(!VerifyLane(&Requests[0], 0, Requests[0].Assigned, TRUE));
            break;

        case VariantWindow:
            Result = PhCuStreamSetPersistingWindow(
                &State.Info, State.Streams[0], State.DeviceLink[0],
                (ULONGLONG)State.Shape.Bank1Vertices * sizeof(ULONGLONG),
                &SavedLimit);
            if (Result != S_OK) {
                Series->Note = Result == PH_E_NOT_IMPLEMENTED ?
                    "no persisting cache on this device" :
                    "the persisting window could not be set";
                Series->Available = FALSE;
                return 0;
            }
            Start = NowMicroseconds();
            Result = PhCuLink64Solve(&Requests[0], &Status);
            *Elapsed = NowMicroseconds() - Start;

            //
            // Clear the window, put the limit back and drop the lines it
            // pinned before looking at the result, so that every path out
            // of here leaves the context as it was.
            //

            CHECK(PhCuStreamSetPersistingWindow(&State.Info,
                                                State.Streams[0], NULL, 0,
                                                &SavedLimit) == S_OK);
            CHECK(Result == S_OK);
            CHECK(!VerifyLane(&Requests[0], 0, Requests[0].Assigned, TRUE));
            break;

        case VariantStaged:
            Start = NowMicroseconds();
            CUDA_CHECK(cudaMemcpyAsync(State.DeviceKeys, State.Keys,
                                       State.KeyBytes,
                                       cudaMemcpyHostToDevice,
                                       State.Streams[0]));
            Result = PhCuLink64Solve(&Requests[0], &Status);
            CUDA_CHECK(cudaMemcpyAsync(State.Readback,
                                       State.DeviceAssigned[0],
                                       State.AssignedBytes,
                                       cudaMemcpyDeviceToHost,
                                       State.Streams[0]));
            CUDA_CHECK(cudaStreamSynchronize(State.Streams[0]));
            *Elapsed = NowMicroseconds() - Start;
            CHECK(Result == S_OK);
            CHECK(!VerifyLane(&Requests[0], 0, State.Readback, FALSE));
            break;

        case VariantNuma:
            if (!State.NumaKeysRegistered || !State.NumaAssignedRegistered) {
                Series->Note = "staging memory could not be registered";
                Series->Available = FALSE;
                return 0;
            }
            Series->Note = State.NumaNote;
            Start = NowMicroseconds();
            CUDA_CHECK(cudaMemcpyAsync(State.DeviceKeys, State.NumaKeys,
                                       State.KeyBytes,
                                       cudaMemcpyHostToDevice,
                                       State.Streams[0]));
            Result = PhCuLink64Solve(&Requests[0], &Status);
            CUDA_CHECK(cudaMemcpyAsync(State.NumaAssigned,
                                       State.DeviceAssigned[0],
                                       State.AssignedBytes,
                                       cudaMemcpyDeviceToHost,
                                       State.Streams[0]));
            CUDA_CHECK(cudaStreamSynchronize(State.Streams[0]));
            *Elapsed = NowMicroseconds() - Start;
            CHECK(Result == S_OK);
            CHECK(!VerifyLane(&Requests[0], 0, State.NumaAssigned, FALSE));
            break;

        case VariantZeroCopy:
            if (!State.UnifiedKeys || !State.UnifiedAssigned) {
                Series->Note = "no memory both sides can address";
                Series->Available = FALSE;
                return 0;
            }
            Series->Note = State.ZeroCopyNote;
            Requests[0].Keys = State.UnifiedKeys;
            Requests[0].Assigned = State.UnifiedAssigned;

            //
            // The host route would bypass the device for a tiny table.
            // Measure the device here.  The host variant covers the rest.
            //

            Start = NowMicroseconds();
            Result = PhCuLink64Solve(&Requests[0], &Status);

            //
            // Read every assigned value, as a consumer of the table would.
            //

            for (Index = 0; Index < State.Shape.NumberOfVertices; Index++) {
                Sum += State.UnifiedAssigned[Index];
            }
            *Elapsed = NowMicroseconds() - Start;
            CHECK(Result == S_OK);
            CHECK(Sum != 0 || State.NumberOfKeys < 2);
            CHECK(!VerifyLane(&Requests[0], 0, State.UnifiedAssigned,
                              FALSE));
            break;

        case VariantPair:
            Requests[1].Stream = State.Streams[0];
            Start = NowMicroseconds();
            Result = PhCuLink64Solve(&Requests[0], &Status);
            CHECK(Result == S_OK);
            Result = PhCuLink64Solve(&Requests[1], &Status);
            *Elapsed = NowMicroseconds() - Start;
            CHECK(Result == S_OK);
            for (Lane = 0; Lane < 2; Lane++) {
                CHECK(!VerifyLane(&Requests[Lane], Lane,
                                  Requests[Lane].Assigned, TRUE));
            }
            Series->Verified++;
            break;

        case VariantPartition:
        case VariantPartitionVmm:
        case VariantPairStreams:
            if (Series->Id != VariantPairStreams) {
                if (State.Partitions.NumberOfPartitions < 2) {
                    Series->Note = "the device could not be divided";
                    Series->Available = FALSE;
                    return 0;
                }
                if (State.Partitions.SplitByLocalityDomain &&
                    Series->Id == VariantPartition) {
                    Series->Note = "domain split requires partition-vmm";
                    Series->Available = FALSE;
                    return 0;
                }
                Series->Note = State.PartitionNote;
                for (Lane = 0; Lane < 2; Lane++) {
                    Requests[Lane].Stream =
                        State.Partitions.Partitions[Lane].Stream;
                    Requests[Lane].MultiprocessorCount =
                        State.Partitions.Partitions[Lane].MultiprocessorCount;
                }
            }
            if (Series->Id == VariantPartitionVmm) {
                if (!State.LaneStatus[1].Address) {
                    Series->Note = "paired domain memory unavailable";
                    Series->Available = FALSE;
                    return 0;
                }
                Series->Note = State.PartitionVmmNote;
                for (Lane = 0; Lane < 2; Lane++) {
                    Requests[Lane].Link = (PULONGLONG)(ULONG_PTR)
                        State.LaneLink[Lane].Address;
                    Requests[Lane].Assigned = (PVOID)(ULONG_PTR)
                        State.LaneAssigned[Lane].Address;
                    Requests[Lane].Keys = (PULONG)(ULONG_PTR)
                        State.LaneKeys[Lane].Address;
                    Requests[Lane].Status = (PPH_CU_LINK64_STATUS)(ULONG_PTR)
                        State.LaneStatus[Lane].Address;
                }
            }
            Start = NowMicroseconds();
            CHECK(PhCuLink64Submit(&Requests[0]) == S_OK);
            CHECK(PhCuLink64Submit(&Requests[1]) == S_OK);
            Result = PhCuLink64Collect(&Requests[0], &Status);
            CHECK(Result == S_OK);
            Result = PhCuLink64Collect(&Requests[1], &Status);
            *Elapsed = NowMicroseconds() - Start;
            CHECK(Result == S_OK);
            for (Lane = 0; Lane < 2; Lane++) {
                CHECK(!VerifyLane(&Requests[Lane], Lane,
                                  Requests[Lane].Assigned, TRUE));
            }
            Series->Verified++;
            break;

        case VariantScreen:
            if (!State.SeedTable) {
                Series->Note = "the graph exceeds a block's shared memory";
                Series->Available = FALSE;
                return 0;
            }
            memset(&Screen, 0, sizeof(Screen));
            Screen.SizeOfStruct = sizeof(Screen);
            Screen.HashFunctionId = State.Shape.HashFunctionId;
            Screen.Layout = State.Shape.Layout;
            Screen.NumberOfKeys = State.Shape.NumberOfKeys;
            Screen.NumberOfVertices = State.Shape.NumberOfVertices;
            Screen.Bank1Vertices = State.Shape.Bank1Vertices;
            Screen.VertexMask = State.Shape.VertexMask;
            Screen.NumberOfCandidates = SCREEN_CANDIDATES;
            Screen.Keys = State.DeviceKeys;
            Screen.SeedTable = State.DeviceSeedTable;
            Screen.Verdicts = State.DeviceVerdicts;
            Screen.Status = State.DeviceStatus[0];
            Screen.Stream = State.Streams[0];
            Start = NowMicroseconds();
            Result = PhCuLink64Screen(&Screen, &Status);
            *Elapsed = NowMicroseconds() - Start;
            CHECK(Result == S_OK);
            CHECK(Status.Winner == State.ScreenWinner);
            CUDA_CHECK(cudaMemcpy(State.VerdictReadback,
                                  State.DeviceVerdicts,
                                  SCREEN_CANDIDATES * sizeof(ULONG),
                                  cudaMemcpyDeviceToHost));
            CHECK(memcmp(State.VerdictReadback, State.Verdicts,
                         SCREEN_CANDIDATES * sizeof(ULONG)) == 0);
            Series->Count++;
            Series->Verified++;
            return 0;

        case VariantScreenGlobal:
            if (!State.SeedTable) {
                Series->Note = "the graph exceeds a block's shared memory";
                Series->Available = FALSE;
                return 0;
            }
            Start = NowMicroseconds();
            for (Candidate = 0; Candidate < SCREEN_CANDIDATES; Candidate++) {
                memcpy(Requests[0].Seeds,
                       &State.SeedTable[Candidate * PH_CU_LINK64_MAX_SEEDS],
                       sizeof(Requests[0].Seeds));
                Result = PhCuLink64SubmitBuild(&Requests[0]);
                CHECK(Result == S_OK);
                Result = PhCuLink64Collect(&Requests[0], &Status);
                CHECK(SUCCEEDED(Result) == (State.Verdicts[Candidate] != 0));
            }
            *Elapsed = NowMicroseconds() - Start;
            Series->Count++;
            Series->Verified++;
            return 0;

        default:
            return 1;
    }

    Series->Count++;
    if (Series->Id != VariantPair && Series->Id != VariantPairStreams &&
        Series->Id != VariantPartition &&
        Series->Id != VariantPartitionVmm) {
        Series->Verified++;
    }
    return 0;
}

static
double
Median(
    _Inout_updates_(Count) double *Samples,
    _In_ ULONG Count
    )
{
    if (!Count) {
        return 0;
    }
    qsort(Samples, Count, sizeof(double), CompareSamples);
    return (Count & 1) ? Samples[Count / 2] :
        (Samples[Count / 2 - 1] + Samples[Count / 2]) / 2;
}

//
// Say where this size's lanes and host memory actually ended up.  A
// capability reported for the device is no evidence of a placement, so
// each line states what was obtained.
//

static
VOID
PrintPlacement(
    VOID
    )
{
    PCPH_CU_PARTITION_SET Set = &State.Partitions;
    ULONG Lane;

    if (Set->NumberOfPartitions >= 2) {
        printf("  partitions: %u, SplitByLocalityDomain=%u (%s)",
               (unsigned)Set->NumberOfPartitions,
               (unsigned)Set->SplitByLocalityDomain,
               Set->SplitByLocalityDomain ?
                   "each lane holds one domain's SMs" :
                   "count fallback, no locality split");
        for (Lane = 0; Lane < 2; Lane++) {
            printf("; lane %u domain %d, %u SMs", (unsigned)Lane,
                   (int)Set->Partitions[Lane].LocalityDomainId,
                   (unsigned)Set->Partitions[Lane].MultiprocessorCount);
        }
        printf("\n");
    } else {
        printf("  partitions: none\n");
    }

    for (Lane = 0; Lane < 2; Lane++) {
        if (!State.LaneLink[Lane].Address) {
            continue;
        }
        printf("  lane %u memory: asked for domain %d, forest in %d, "
               "assigned in %d (-1 is the whole device), mapped %u\n",
               (unsigned)Lane,
               (int)Set->Partitions[Lane].LocalityDomainId,
               (int)State.LaneLink[Lane].LocalityDomainId,
               (int)State.LaneAssigned[Lane].LocalityDomainId,
               (unsigned)State.LaneLink[Lane].UsesVirtualMemoryManagement);
    }

    printf("  host staging node: %d (%s)\n", (int)State.HostNode,
           Options.HostNumaGiven ? "--HostNuma" :
           State.HostNode >= 0 ? "nearest the device" : "none known");
    if (State.NumaNote[0]) {
        printf("  staging memory: %s\n", State.NumaNote);
    }
    if (State.ZeroCopyNote[0]) {
        printf("  shared memory: %s\n", State.ZeroCopyNote);
    }
}

//
// Run every selected variant for one size and report.
//

static
INT
RunSize(
    _In_ ULONG NumberOfKeys,
    _Inout_opt_ FILE *Csv
    )
{
    static BENCH_SERIES Series[MAXIMUM_VARIANTS];
    const double L2 = (double)State.Info.L2CacheSizeInBytes;
    double Elapsed;
    double Baseline = 0;
    double Value;
    ULONG Round;
    ULONG Step;
    ULONG Index;
    ULONG Samples;
    ULONG Verified;
    ULONG Primer;

    CHECK(!PrepareSize(NumberOfKeys));

    printf("\nkeys=%u vertices=%u (bank A %u) hash=%s layout=%u "
           "forest=%.1f MiB (%.2fx L2) acyclic after %u (lane 0) and %u "
           "(lane 1) attempts\n",
           (unsigned)NumberOfKeys, (unsigned)State.Shape.NumberOfVertices,
           (unsigned)State.Shape.Bank1Vertices, Options.Hash->Name,
           (unsigned)Options.Layout, (double)State.LinkBytes / 1048576.0,
           L2 > 0 ? (double)State.LinkBytes / L2 : 0.0,
           (unsigned)State.AttemptsToSolve[0],
           (unsigned)State.AttemptsToSolve[1]);
    PrintPlacement();

    memset(Series, 0, sizeof(Series));
    for (Index = 0; Index < Options.NumberOfVariants; Index++) {
        Series[Index].Id = Options.Variants[Index];
        Series[Index].Available = TRUE;

        //
        // The first run faults in pages and loads the variant's own
        // kernels.  It is kept apart from the samples and reported on
        // its own.  The seed search has already run the core kernels by
        // now, so this is no measure of a cold process.
        //

        CHECK(!ResetCacheState());
        CHECK(!RunVariant(&Series[Index], &Elapsed));
        Series[Index].First = Elapsed;
        Series[Index].Count = 0;
        Series[Index].Verified = 0;
    }

    for (Round = 0; Round < Options.Rounds; Round++) {
        for (Step = 0; Step < 2 * Options.NumberOfVariants; Step++) {

            //
            // Forward through the variants, then back.
            //

            Index = Step < Options.NumberOfVariants ? Step :
                2 * Options.NumberOfVariants - 1 - Step;
            if (!Series[Index].Available) {
                continue;
            }
            Samples = Series[Index].Count;
            Verified = Series[Index].Verified;
            if (Samples >= MAXIMUM_SAMPLES) {
                continue;
            }
            CHECK(!ResetCacheState());
            if (Series[Index].Id != VariantHost) {
                Priming = TRUE;
                for (Primer = 0; Primer < Options.Prime; Primer++) {
                    CHECK(!RunVariant(&Series[Index], &Elapsed));
                }
                Priming = FALSE;
                Series[Index].Count = Samples;
                Series[Index].Verified = Verified;
            }
            CHECK(!RunVariant(&Series[Index], &Elapsed));
            Series[Index].Samples[Samples] = Elapsed;
        }
    }

    printf("  %-14s %12s %12s %12s %8s %9s %10s  %s\n", "variant",
           "median us", "min us", "max us", "ratio", "verified", "1st run us",
           "note");
    for (Index = 0; Index < Options.NumberOfVariants; Index++) {
        BENCH_SERIES *Entry = &Series[Index];

        if (!Entry->Available) {
            printf("  %-14s %12s %12s %12s %8s %9s %10s  %s\n",
                   VariantNames[Entry->Id], "-", "-", "-", "-", "-", "-",
                   Entry->Note ? Entry->Note : "not available");
            continue;
        }
        CHECK(Entry->Count && Entry->Count <= ARRAYSIZE(Entry->Samples));
        Value = Median(Entry->Samples, Entry->Count);
        if (Index == 0) {
            Baseline = Value;
        }
        printf("  %-14s %12.1f %12.1f %12.1f %8.3f %4u/%-4u %10.1f  %s\n",
               VariantNames[Entry->Id], Value, Entry->Samples[0],
               Entry->Samples[Entry->Count - 1],
               Baseline > 0 ? Value / Baseline : 0.0,
               (unsigned)Entry->Verified, (unsigned)Entry->Count,
               Entry->First, Entry->Note ? Entry->Note : "");
        if (Csv) {
            fprintf(Csv, "%u,%u,%s,%u,%s,%.1f,%.1f,%.1f,%u,%u,%.1f,\"%s\"\n",
                    (unsigned)NumberOfKeys,
                    (unsigned)State.Shape.NumberOfVertices,
                    Options.Hash->Name, (unsigned)Options.Layout,
                    VariantNames[Entry->Id], Value, Entry->Samples[0],
                    Entry->Samples[Entry->Count - 1],
                    (unsigned)Entry->Verified, (unsigned)Entry->Count,
                    Entry->First, Entry->Note ? Entry->Note : "");
        }
    }
    fflush(stdout);
    return 0;
}

//
// The table-create program.  Run it on the same keys with the peeling
// solver and with the Link64 opt-in, alternating, and compare the phase
// times it reports.  This drives the program through a POSIX shell.
//

#ifdef PH_WINDOWS

static
INT
RunPipeline(
    _In_ ULONG NumberOfKeys,
    _Inout_opt_ FILE *Csv
    )
{
    (void)NumberOfKeys;
    (void)Csv;
    fprintf(stderr, "--Create needs a POSIX shell.\n");
    return 1;
}

#else

static
BOOLEAN
ReadCsvField(
    _In_ const char *Path,
    _In_ const char *Name,
    _Out_writes_(Size) char *Value,
    _In_ SIZE_T Size
    )
{
    static char Header[1 << 17];
    static char Row[1 << 17];
    FILE *File;
    const char *Cursor;
    const char *End;
    SIZE_T Length = strlen(Name);
    ULONG Column = 0;
    ULONG Target = 0;
    BOOLEAN Found = FALSE;

    Value[0] = '\0';
    File = fopen(Path, "r");
    if (!File) {
        return FALSE;
    }
    if (!fgets(Header, sizeof(Header), File) ||
        !fgets(Row, sizeof(Row), File)) {
        fclose(File);
        return FALSE;
    }
    fclose(File);

    for (Cursor = Header; *Cursor; Cursor = *End ? End + 1 : End) {
        End = Cursor + strcspn(Cursor, ",\r\n");
        if ((SIZE_T)(End - Cursor) == Length &&
            strncmp(Cursor, Name, Length) == 0) {
            Target = Column;
            Found = TRUE;
            break;
        }
        Column++;
    }
    if (!Found) {
        return FALSE;
    }

    //
    // No field before the ones read here is quoted.
    //

    Column = 0;
    for (Cursor = Row; *Cursor; Cursor = *End ? End + 1 : End) {
        End = Cursor + strcspn(Cursor, ",\r\n");
        if (Column == Target) {
            Length = (SIZE_T)(End - Cursor);
            if (Length >= Size) {
                Length = Size - 1;
            }
            memcpy(Value, Cursor, Length);
            Value[Length] = '\0';
            return TRUE;
        }
        Column++;
    }
    return FALSE;
}

static
VOID
SetLink64Environment(
    _In_ BOOLEAN Enabled
    )
{
    if (Enabled) {
        setenv("PH_CUDA_LINK64", "1", 1);
        setenv("PH_CUDA_LINK64_TRACE", "1", 1);
    } else {
        setenv("PH_CUDA_LINK64", "0", 1);
        unsetenv("PH_CUDA_LINK64_TRACE");
    }
}

//
// Count the solves that the Link64 path reported in a captured stderr.
//

static
ULONG
CountLink64Solves(
    _In_ const char *Path
    )
{
    static char Line[4096];
    FILE *File;
    ULONG Count = 0;

    File = fopen(Path, "r");
    if (!File) {
        return 0;
    }
    while (fgets(Line, sizeof(Line), File)) {
        if (strstr(Line, "PH_CHM02_CUDA_LINK64_ASSIGN_OK")) {
            Count++;
        }
    }
    fclose(File);
    return Count;
}

//
// What one run of the table-create program reports.  The program checks
// every key of the table before it reports success.
//

typedef enum _CREATE_METRIC {
    CreateIsAcyclic = 0,
    CreateAssign,
    CreateSolver,
    CreateAddKeys,
    CreateVerify,
    CreateSolve,
    CreateProcess,
    CreateMetricCount
} CREATE_METRIC;

typedef struct _CREATE_RUN {
    double Metrics[CreateMetricCount];
    char Winner[320];
    char Vertices[32];
} CREATE_RUN;

static
INT
RunCreate(
    _In_ ULONG NumberOfKeys,
    _In_ BOOLEAN Link64,
    _In_ const char *KeysPath,
    _In_ ULONG Run,
    _Out_ CREATE_RUN *Report
    )
{
    static const char *Columns[] = {
        "CuIsAcyclicMicroseconds",
        "CuAssignMicroseconds",
        NULL,
        "CuAddKeysMicroseconds",
        "CuVerifyMicroseconds",
        "SolveMicroseconds",
    };
    static char Command[16384];
    static char Output[1024];
    static char CsvPath[1280];
    static char ErrPath[1280];
    char Field[256];
    char Seed[64];
    FILE *Pipe;
    double Start;
    ULONG Index;
    ULONG Solves;
    int Status;
    int Length;

    memset(Report, 0, sizeof(*Report));
    Length = snprintf(Output, sizeof(Output), "%s/create-%u-%s-%u",
                      Options.WorkDirectory, (unsigned)NumberOfKeys,
                      Link64 ? "link64" : "peel", (unsigned)Run);
    CHECK(Length > 0 && (SIZE_T)Length < sizeof(Output));
    Length = snprintf(ErrPath, sizeof(ErrPath), "%s/stderr.txt", Output);
    CHECK(Length > 0 && (SIZE_T)Length < sizeof(ErrPath));

    //
    // A single Philox shard keeps both solvers on the same draws.
    // Otherwise a large retry can reuse the first bank under Link64.
    //

    Length = snprintf(Command, sizeof(Command),
             "mkdir -p \"%s\" && rm -f \"%s\"/*.csv && \"%s\" \"%s\" \"%s\" "
             "Chm02 %s And 1 --CuConcurrency=1 --CuDevices=%d --NoFileIo "
             "--Quiet --DoNotTryUseHash16Impl "
             "--SkipMemoryCoverageInFirstGraphWinsMode %s "
             "--CuAttemptShard=0,1 --MaxSolveAttempts=%u "
             "--Rng=Philox43210 --RngSeed=20261227 --CuRngSeed=20261227 "
             "> \"%s/stdout.txt\" 2> \"%s\"",
             Output, Output, Options.Create, KeysPath, Output,
             Options.Hash->Name, State.Device,
             Options.Layout == PH_CU_LINK64_LAYOUT_FAST_RANGE ?
                 "--UseFastRange" :
             Options.Layout == PH_CU_LINK64_LAYOUT_BIPARTITE_POW2 ?
                 "--UseBipartiteGraph" : "",
             (unsigned)Options.MaximumAttempts, Output, ErrPath);
    CHECK(Length > 0 && (SIZE_T)Length < sizeof(Command));

    SetLink64Environment(Link64);
    Start = NowMicroseconds();
    Status = system(Command);
    Report->Metrics[CreateProcess] = NowMicroseconds() - Start;
    SetLink64Environment(FALSE);
    if (Status != 0) {
        fprintf(stderr, "The table-create program failed: %s\n", Command);
        return 1;
    }

    //
    // The solver under test must be the one that ran.
    //

    Solves = CountLink64Solves(ErrPath);
    if (Solves != (Link64 ? 1u : 0u)) {
        fprintf(stderr, "%s: %u Link64 solves were reported.\n", Output,
                (unsigned)Solves);
        return 1;
    }

    //
    // The program names its CSV after the time of the run.
    //

    Length = snprintf(Command, sizeof(Command), "ls \"%s\"/*.csv", Output);
    CHECK(Length > 0 && (SIZE_T)Length < sizeof(Command));
    Pipe = popen(Command, "r");
    CHECK(Pipe != NULL);
    CHECK(fgets(CsvPath, sizeof(CsvPath), Pipe) != NULL);
    pclose(Pipe);
    CsvPath[strcspn(CsvPath, "\r\n")] = '\0';

    CHECK(ReadCsvField(CsvPath, "TableCreateResult", Field, sizeof(Field)));
    CHECK(strcmp(Field, "S_OK") == 0);
    for (Index = 0; Index < ARRAYSIZE(Columns); Index++) {
        if (!Columns[Index]) {
            continue;
        }
        CHECK(ReadCsvField(CsvPath, Columns[Index], Field, sizeof(Field)));
        Report->Metrics[Index] = atof(Field);
    }
    Report->Metrics[CreateSolver] = Report->Metrics[CreateIsAcyclic] +
                                    Report->Metrics[CreateAssign];
    CHECK(ReadCsvField(CsvPath, "NumberOfVertices", Report->Vertices,
                       sizeof(Report->Vertices)));

    //
    // The attempt that won, and its seeds.
    //

    CHECK(ReadCsvField(CsvPath, "Attempts", Field, sizeof(Field)));
    snprintf(Report->Winner, sizeof(Report->Winner), "attempt %s seeds",
             Field);
    for (Index = 1; Index <= Options.Hash->NumberOfSeeds; Index++) {
        snprintf(Seed, sizeof(Seed), "Seed%u", (unsigned)Index);
        CHECK(ReadCsvField(CsvPath, Seed, Field, sizeof(Field)));
        CHECK(strlen(Report->Winner) + strlen(Field) + 2 <
              sizeof(Report->Winner));
        strcat(Report->Winner, Index > 1 ? "," : " ");
        strcat(Report->Winner, Field);
    }
    return 0;
}

static
INT
RunPipeline(
    _In_ ULONG NumberOfKeys,
    _Inout_opt_ FILE *Csv
    )
{
    static const char *Names[CreateMetricCount] = {
        "is-acyclic", "assign", "solver", "add-keys", "verify", "solve",
        "process",
    };
    static double Samples[2][CreateMetricCount][MAXIMUM_SAMPLES];
    static char KeysPath[1024];
    static CREATE_RUN Report;
    static char Winner[320];
    static char Vertices[32];
    double Medians[2][CreateMetricCount];
    FILE *File;
    PULONG Keys;
    ULONG Counts[2] = { 0, 0 };
    ULONG Index;
    ULONG Round;
    ULONG Step;
    ULONG Mode;
    ULONG Metric;
    int Length;

    Keys = (PULONG)malloc((SIZE_T)NumberOfKeys * sizeof(ULONG));
    CHECK(Keys != NULL);
    for (Index = 0; Index < NumberOfKeys; Index++) {
        Keys[Index] = MixKey(Index + 1u);
    }
    qsort(Keys, NumberOfKeys, sizeof(ULONG), CompareKeys);
    Length = snprintf(KeysPath, sizeof(KeysPath), "%s/Bench-%u.keys",
                      Options.WorkDirectory, (unsigned)NumberOfKeys);
    CHECK(Length > 0 && (SIZE_T)Length < sizeof(KeysPath));
    File = fopen(KeysPath, "wb");
    CHECK(File != NULL);
    CHECK(fwrite(Keys, sizeof(ULONG), NumberOfKeys, File) == NumberOfKeys);
    fclose(File);
    free(Keys);

    //
    // One untimed run of each loads the program and the keys into the
    // page cache, and fixes the outcome every later run must repeat.
    //

    CHECK(!RunCreate(NumberOfKeys, FALSE, KeysPath, 0, &Report));
    strcpy(Winner, Report.Winner);
    strcpy(Vertices, Report.Vertices);
    CHECK(!RunCreate(NumberOfKeys, TRUE, KeysPath, 0, &Report));
    if (strcmp(Winner, Report.Winner) != 0) {
        fprintf(stderr, "The solvers disagree: %s and %s\n", Winner,
                Report.Winner);
        return 1;
    }

    for (Round = 0; Round < Options.Rounds; Round++) {
        for (Step = 0; Step < 4; Step++) {

            //
            // Peel, Link64, Link64, peel.
            //

            Mode = (Step == 1 || Step == 2);
            if (Counts[Mode] >= MAXIMUM_SAMPLES) {
                continue;
            }
            CHECK(!RunCreate(NumberOfKeys, (BOOLEAN)Mode, KeysPath,
                             1 + Round, &Report));
            CHECK(strcmp(Winner, Report.Winner) == 0);
            for (Metric = 0; Metric < CreateMetricCount; Metric++) {
                Samples[Mode][Metric][Counts[Mode]] = Report.Metrics[Metric];
            }
            Counts[Mode]++;
        }
    }

    for (Mode = 0; Mode < 2; Mode++) {
        CHECK(Counts[Mode] && Counts[Mode] <= MAXIMUM_SAMPLES);
        for (Metric = 0; Metric < CreateMetricCount; Metric++) {
            Medians[Mode][Metric] = Median(Samples[Mode][Metric],
                                           Counts[Mode]);
        }
    }

    printf("\nkeys=%u vertices=%s table-create program, hash=%s, %s, %u "
           "runs each, every table verified by the program\n",
           (unsigned)NumberOfKeys, Vertices, Options.Hash->Name, Winner,
           (unsigned)Counts[0]);
    printf("  %-14s %12s %12s %12s %8s\n", "phase", "peel us", "link64 us",
           "link64 min", "ratio");
    for (Metric = 0; Metric < CreateMetricCount; Metric++) {
        printf("  %-14s %12.1f %12.1f %12.1f %8.3f\n", Names[Metric],
               Medians[0][Metric], Medians[1][Metric],
               Samples[1][Metric][0],
               Medians[0][Metric] > 0 ?
                   Medians[1][Metric] / Medians[0][Metric] : 0.0);
        if (Csv) {
            for (Mode = 0; Mode < 2; Mode++) {
                fprintf(Csv, "%u,%s,%s,%u,create-%s-%s,%.1f,%.1f,%.1f,%u,"
                        "%u,0,\"\"\n", (unsigned)NumberOfKeys, Vertices,
                        Options.Hash->Name, (unsigned)Options.Layout,
                        Mode ? "link64" : "peel", Names[Metric],
                        Medians[Mode][Metric], Samples[Mode][Metric][0],
                        Samples[Mode][Metric][Counts[Mode] - 1],
                        (unsigned)Counts[Mode], (unsigned)Counts[Mode]);
            }
        }
    }
    fflush(stdout);
    return 0;
}

#endif // PH_WINDOWS

static
VOID
PrintInfo(
    VOID
    )
{
    PCPH_CU_LOCALITY_INFO Info = &State.Info;

    printf("device %d: compute capability %u.%u, %u multiprocessors, "
           "L2 %u bytes, shared memory per block %u bytes\n",
           State.Device, (unsigned)Info->ComputeCapabilityMajor,
           (unsigned)Info->ComputeCapabilityMinor,
           (unsigned)Info->MultiprocessorCount,
           (unsigned)Info->L2CacheSizeInBytes,
           (unsigned)Info->MaximumSharedMemoryPerBlock);
    printf("locality domains: %u of %u multiprocessors (%s), green "
           "contexts %u, split by domain %u\n",
           (unsigned)Info->LocalityDomainCount,
           (unsigned)Info->LocalityDomainMultiprocessorCount,
           Info->LocalityDomainsReported ? "reported" : "inferred",
           (unsigned)Info->GreenContextsSupported,
           (unsigned)Info->LocalityDomainSplitSupported);
    printf("memory: virtual memory management %u, persisting L2 %u bytes, "
           "access window %u bytes\n",
           (unsigned)Info->VirtualAddressManagementSupported,
           (unsigned)Info->MaximumPersistingL2CacheSizeInBytes,
           (unsigned)Info->MaximumAccessPolicyWindowSizeInBytes);
    printf("host: pci %04x:%02x:%02x, numa node %d, device node %d, cpus "
           "local %u allowed %u bindable %u, page %u bytes\n",
           (unsigned)Info->PciDomain, (unsigned)Info->PciBus,
           (unsigned)Info->PciDevice, (int)Info->HostNumaNode,
           (int)Info->DeviceNumaNode, (unsigned)Info->NumberOfLocalCpus,
           (unsigned)Info->NumberOfAllowedCpus,
           (unsigned)Info->NumberOfBindableCpus,
           (unsigned)Info->HostPageSize);
    printf("coherence: host native atomics %u, pageable access %u, host "
           "page tables %u, host memory addressable in place %u\n",
           (unsigned)Info->HostNativeAtomicSupported,
           (unsigned)Info->PageableMemoryAccess,
           (unsigned)Info->PageableMemoryAccessUsesHostPageTables,
           (unsigned)Info->IsCoherentHost);
    printf("screen: up to %u vertices per block\n",
           (unsigned)PhCuLink64ScreenMaximumVertices());
}

static
VOID
PrintUsage(
    _In_ const char *Program
    )
{
    ULONG Index;

    fprintf(stderr,
            "usage: %s [options]\n"
            "  --Keys=N[,N...]       Key counts (default 4000,31000,100000,"
            "1000000)\n"
            "  --Variants=a[,b...]   Variants in order; the first is the "
            "baseline\n"
            "  --Hash=NAME           Hash function (default "
            "MultiplyXorShiftMultiplyRX)\n"
            "  --Layout=NAME         FastRange, BipartitePow2 or "
            "ClassicPow2\n"
            "  --Ratio=PERCENT       Bank size as a share of the key count "
            "(default 115)\n"
            "  --Rounds=N            Forward and reverse passes (default "
            "15)\n"
            "  --Prime=N             Untimed runs before each timed device "
            "run (default 1)\n"
            "  --Threads=N           Threads per block (default: solver's)\n"
            "  --KeysPerThread=N     Minimum keys per build thread\n"
            "  --Partitions=N        Partitions for the partition variants "
            "(default 2)\n"
            "  --HostNuma=NODE       Host node for staging and in-place "
            "memory\n"
            "                        (default: the node nearest the device)\n"
            "  --MaximumAttempts=N   Seed search limit (default 20000)\n"
            "  --Seed=N              Seed for the seed search\n"
            "  --Create=PATH         Also time this table-create program\n"
            "  --WorkDirectory=PATH  Scratch for --Create (default .)\n"
            "  --Csv=PATH            Append results as CSV\n"
            "  --Info                Describe the device and exit\n"
            "variants:", Program);
    for (Index = 0; Index < VariantCount; Index++) {
        fprintf(stderr, " %s", VariantNames[Index]);
    }
    fprintf(stderr, "\n");
}

static
BOOLEAN
ParseList(
    _In_ const char *Text,
    _In_ BOOLEAN AsVariants
    )
{
    char Buffer[1024];
    char *Token;
    char *End;
    unsigned long long Size;
    ULONG Index;
    BOOLEAN Found;

    strncpy(Buffer, Text, sizeof(Buffer) - 1);
    Buffer[sizeof(Buffer) - 1] = '\0';
    if (AsVariants) {
        Options.NumberOfVariants = 0;
    } else {
        Options.NumberOfSizes = 0;
    }

    for (Token = strtok(Buffer, ","); Token; Token = strtok(NULL, ",")) {
        if (!AsVariants) {
            if (Options.NumberOfSizes >= MAXIMUM_SIZES) {
                return FALSE;
            }

            //
            // The solver takes at most MAXIMUM_KEYS keys.  Refuse a
            // larger count here, where it would otherwise be truncated.
            //

            Size = strtoull(Token, &End, 0);
            if (*End || !Size || Size > MAXIMUM_KEYS) {
                return FALSE;
            }
            Options.Sizes[Options.NumberOfSizes++] = (ULONG)Size;
            continue;
        }
        Found = FALSE;
        for (Index = 0; Index < VariantCount; Index++) {
            if (strcmp(Token, VariantNames[Index]) == 0) {
                if (Options.NumberOfVariants >= MAXIMUM_VARIANTS) {
                    return FALSE;
                }
                Options.Variants[Options.NumberOfVariants++] =
                    (BENCH_VARIANT_ID)Index;
                Found = TRUE;
            }
        }
        if (!Found) {
            return FALSE;
        }
    }
    return TRUE;
}

static
BOOLEAN
ParseArguments(
    _In_ INT NumberOfArguments,
    _In_ char **Arguments
    )
{
    const char *Argument;
    char *End;
    long Node;
    ULONG Index;
    INT Position;
    BOOLEAN Found;

    Options.Hash = &Hashes[5];
    Options.Layout = PH_CU_LINK64_LAYOUT_FAST_RANGE;
    Options.Ratio = 115;
    Options.Rounds = 15;
    Options.Prime = 1;
    Options.Partitions = 2;
    Options.MaximumAttempts = 20000;
    Options.HostNuma = -1;
    Options.Seed = 0x243f6a8885a308d3ull;
    Options.WorkDirectory = ".";
    (void)ParseList("4000,31000,100000,1000000", FALSE);
    (void)ParseList("link64,link64,host,build,verify,prestrip,reject,vmm,"
                    "window,"
                    "staged,numa,zerocopy,pair,pair-streams,partition,"
                    "partition-vmm,screen,screen-global", TRUE);

    for (Position = 1; Position < NumberOfArguments; Position++) {
        Argument = Arguments[Position];
        if (strncmp(Argument, "--Keys=", 7) == 0) {
            if (!ParseList(Argument + 7, FALSE)) {
                return FALSE;
            }
        } else if (strncmp(Argument, "--Variants=", 11) == 0) {
            if (!ParseList(Argument + 11, TRUE)) {
                return FALSE;
            }
        } else if (strncmp(Argument, "--Hash=", 7) == 0) {
            Found = FALSE;
            for (Index = 0; Index < ARRAYSIZE(Hashes); Index++) {
                if (strcmp(Argument + 7, Hashes[Index].Name) == 0) {
                    Options.Hash = &Hashes[Index];
                    Found = TRUE;
                }
            }
            if (!Found) {
                return FALSE;
            }
        } else if (strcmp(Argument, "--Layout=FastRange") == 0) {
            Options.Layout = PH_CU_LINK64_LAYOUT_FAST_RANGE;
        } else if (strcmp(Argument, "--Layout=BipartitePow2") == 0) {
            Options.Layout = PH_CU_LINK64_LAYOUT_BIPARTITE_POW2;
        } else if (strcmp(Argument, "--Layout=ClassicPow2") == 0) {
            Options.Layout = PH_CU_LINK64_LAYOUT_CLASSIC_POW2;
        } else if (strncmp(Argument, "--Ratio=", 8) == 0) {
            Options.Ratio = (ULONG)strtoul(Argument + 8, NULL, 0);
        } else if (strncmp(Argument, "--Rounds=", 9) == 0) {
            Options.Rounds = (ULONG)strtoul(Argument + 9, NULL, 0);
        } else if (strncmp(Argument, "--Prime=", 8) == 0) {
            Options.Prime = (ULONG)strtoul(Argument + 8, NULL, 0);
        } else if (strncmp(Argument, "--Threads=", 10) == 0) {
            Options.Threads = (ULONG)strtoul(Argument + 10, NULL, 0);
        } else if (strncmp(Argument, "--KeysPerThread=", 16) == 0) {
            Options.KeysPerThread = (ULONG)strtoul(Argument + 16, NULL, 0);
        } else if (strncmp(Argument, "--Partitions=", 13) == 0) {
            Options.Partitions = (ULONG)strtoul(Argument + 13, NULL, 0);
        } else if (strncmp(Argument, "--HostNuma=", 11) == 0) {
            Node = strtol(Argument + 11, &End, 0);
            if (*End || End == Argument + 11 || Node < 0 || Node > 1023) {
                return FALSE;
            }
            Options.HostNuma = (LONG)Node;
            Options.HostNumaGiven = TRUE;
        } else if (strncmp(Argument, "--MaximumAttempts=", 18) == 0) {
            Options.MaximumAttempts = (ULONG)strtoul(Argument + 18, NULL, 0);
        } else if (strncmp(Argument, "--Seed=", 7) == 0) {
            Options.Seed = strtoull(Argument + 7, NULL, 0);
        } else if (strncmp(Argument, "--Create=", 9) == 0) {
            Options.Create = Argument + 9;
        } else if (strncmp(Argument, "--WorkDirectory=", 16) == 0) {
            Options.WorkDirectory = Argument + 16;
        } else if (strncmp(Argument, "--Csv=", 6) == 0) {
            Options.Csv = Argument + 6;
        } else if (strcmp(Argument, "--Info") == 0) {
            Options.InfoOnly = TRUE;
        } else {
            return FALSE;
        }
    }
    return (BOOLEAN)(Options.Ratio >= 100 && Options.Ratio <= 10000 &&
                     Options.Rounds >= 1 &&
                     Options.Rounds <= MAXIMUM_SAMPLES / 2 &&
                     Options.NumberOfSizes > 0);
}

INT
main(
    INT NumberOfArguments,
    char **Arguments
    )
{
    cudaError_t DeviceCountResult;
    FILE *Csv = NULL;
    INT Devices = 0;
    INT Device = 0;
    ULONG Index;

    if (!ParseArguments(NumberOfArguments, Arguments)) {
        PrintUsage(Arguments[0]);
        return 2;
    }
    RandomState = Options.Seed;

    DeviceCountResult = cudaGetDeviceCount(&Devices);
    if (DeviceCountResult == cudaErrorNoDevice ||
        DeviceCountResult == cudaErrorInsufficientDriver ||
        (DeviceCountResult == cudaSuccess && Devices == 0)) {
        fprintf(stderr, "No CUDA device is available.\n");
        return 77;
    }
    CUDA_CHECK(DeviceCountResult);
    CUDA_CHECK(cudaGetDevice(&Device));
    CUDA_CHECK(cudaFree(NULL));

    State.Device = Device;
    CHECK(PhCuLocalityQuery(Device, &State.Info) == S_OK);
    PrintInfo();
    if (Options.InfoOnly) {
        return 0;
    }

    //
    // Keep this thread on the CPUs nearest the device, among those it
    // may already use.
    //

    printf("thread binding: %s\n",
           PhCuLocalityBindThread(&State.Info) == S_OK ?
           "bound to the device's CPUs" : "left alone");

    if (Options.Csv) {
        Csv = fopen(Options.Csv, "a");
        CHECK(Csv != NULL);
        fprintf(Csv, "keys,vertices,hash,layout,variant,median_us,min_us,"
                "max_us,verified,samples,first_us,note\n");
    }

    for (Index = 0; Index < Options.NumberOfSizes; Index++) {
        if (Options.NumberOfVariants) {
            CHECK(!RunSize(Options.Sizes[Index], Csv));
            CHECK(!ReleaseSize());
        }
        if (Options.Create) {
            CHECK(!RunPipeline(Options.Sizes[Index], Csv));
        }
    }

    if (Csv) {
        fclose(Csv);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
