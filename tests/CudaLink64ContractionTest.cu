/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaLink64ContractionTest.cu

Abstract:

    Compare every second-bank retry with a fresh serial Link64 solve.
    Verify every successful table on the device and compare the complete
    assigned array against both the host oracle and direct device build.

--*/

#include <cuda_runtime.h>
#include <thread>
#include <cstdio>
#include <cstring>
#include <vector>

#include <PerfectHash/PerfectHashCudaLink64Contraction.h>
#include <PerfectHash/PerfectHashCudaLocality.h>

//
// Exercise the private compactor directly, including the counts and
// ordering of pairs that the public API discards on a skewed draw.
//

#define PH_LINK64_CONTRACTION_TEST
#include "Link64Contraction.cu"

#define CHECK(Expression)                                                   \
    do {                                                                    \
        if (!(Expression)) {                                                \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, #Expression); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

#define KEY_COUNT 4099u
#define MAX_VERTICES 196608u

static ULONG Keys[65536];
static ULONGLONG HostLink[MAX_VERTICES];
static ULONG HostAssigned[MAX_VERTICES];
static ULONG DeviceCopy[MAX_VERTICES];

static
ULONG
Mix(
    _In_ ULONG Value
    )
{
    Value ^= Value >> 16;
    Value *= 0x7feb352du;
    Value ^= Value >> 15;
    Value *= 0x846ca68bu;
    return Value ^ (Value >> 16);
}

static
INT
CheckDraw(
    _In_ PVOID State,
    _In_ PPH_CU_LINK64_REQUEST Request,
    _Out_ BOOLEAN *Solved
    )
{
    PH_CU_LINK64_REQUEST Host = *Request;
    PH_CU_LINK64_STATUS Status;
    SIZE_T Bytes = (SIZE_T)Host.NumberOfVertices * Host.AssignedBytes;
    HRESULT Expected;
    HRESULT Result;

    Host.Keys = Keys;
    Host.Link = HostLink;
    Host.Assigned = HostAssigned;
    Expected = PhCuLink64SolveHost(&Host);
    CHECK(Expected == S_OK || Expected == PH_E_GRAPH_CYCLIC_FAILURE);

    Result = PhCuLink64ContractBuild(State, Request, &Status);
    CHECK(Result == Expected);
    *Solved = (Result == S_OK);
    if (!*Solved) {
        CHECK(Status.Abort == PH_CU_LINK64_ABORT_CYCLE);
        return 0;
    }

    CHECK(PhCuLink64SubmitResolve(Request) == S_OK);
    CHECK(PhCuLink64Collect(Request, &Status) == S_OK);
    CHECK(cudaMemcpy(DeviceCopy, Request->Assigned, Bytes,
                     cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(memcmp(DeviceCopy, HostAssigned, Bytes) == 0);

    CHECK(PhCuLink64Solve(Request, &Status) == S_OK);
    CHECK(cudaMemcpy(DeviceCopy, Request->Assigned, Bytes,
                     cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(memcmp(DeviceCopy, HostAssigned, Bytes) == 0);
    return 0;
}

static
INT
CheckBoundarySolve(
    _In_ PH_CU_LINK64_REQUEST Request,
    _In_ ULONG Count,
    _Out_writes_(Count) PULONG DeviceKeys,
    _In_reads_(Count) const uint32_t *Vertices,
    _In_ ULONG Moment
    )
{
    PVOID State;
    BOOLEAN Solved;
    ULONG Index;

    //
    // Use the high half for A and rotate the unique low half into B.
    // At floor(20 * Moment / 19) the skew test must reject. One more
    // vertex must admit the same groups and yield the canonical bytes.
    //

    CHECK(Count <= ARRAYSIZE(Keys));
    Request.HashFunctionId = PerfectHashHashMultiplyShiftRFunctionId;
    Request.Layout = PH_CU_LINK64_LAYOUT_FAST_RANGE;
    Request.Seeds[0] = Request.Seeds[1] = 1;
    Request.Seeds[2] = 16 << 8;
    Request.NumberOfKeys = Count;
    Request.AssignedBytes = sizeof(USHORT);
    Request.AssignedMask = 65535;
    Request.Bank1Vertices = 65536;
    Request.Bank2Vertices = 20 * Moment / 19;
    Request.NumberOfVertices = Request.Bank1Vertices + Request.Bank2Vertices;
    CHECK(Request.NumberOfVertices < MAX_VERTICES);
    for (Index = 0; Index < Count; Index++) {
        Keys[Index] = (Vertices[Index] << 16) | Index;
    }
    CHECK(cudaMemcpyAsync(DeviceKeys, Keys, Count * sizeof(*Keys),
                          cudaMemcpyHostToDevice,
                          (cudaStream_t)Request.Stream) == cudaSuccess);
    CHECK(PhCuLink64ContractPrepare(&Request, &State) == S_FALSE);
    CHECK(!State);
    Request.Bank2Vertices++;
    Request.NumberOfVertices++;
    CHECK(PhCuLink64ContractPrepare(&Request, &State) == S_OK);
    CHECK(CheckDraw(State, &Request, &Solved) == 0);
    CHECK(Solved);
    PhCuLink64ContractDestroy(State);
    return 0;
}

static
INT
CheckGroups(
    _In_ PH_CU_LINK64_REQUEST Request,
    _Out_ PULONG DeviceKeys
    )
{
    const ULONG Lengths[] = {
        2, 3, 33, 257, 4097, 65535, 65536, 65537, 131101, 33
    };
    cudaStream_t Stream = (cudaStream_t)Request.Stream;
    std::vector<uint32_t> Vertices;
    std::vector<uint2> Records;
    std::vector<uint32_t> Output;
    uint32_t *Input;
    uint2 *DeviceRecords;
    LINK64_PAIRS Pairs;
    PLINK64_GROUP_COUNTS Counts;
    LINK64_GROUP_COUNTS Totals;
    ULONGLONG Moment = 0;
    ULONG Edges = 0;
    ULONG Count = 0;
    ULONG Run;
    ULONG Index;
    ULONG Repeat;
    SIZE_T Bytes;

    //
    // Start all but the last run one element before a tile boundary.
    // The last run starts at lane 28 immediately after a clipped run.
    // Its edges must move down in that same tile and keep the correct
    // distance to the head across the row boundary. The sum must also
    // survive 32-bit overflow.
    //

    for (Run = 0; Run < ARRAYSIZE(Lengths); Run++) {
        ULONG Length = Lengths[Run];
        ULONG Tile = Count / CONTRACT_TILE_ITEMS + 1;
        ULONG Start = Run + 1 == ARRAYSIZE(Lengths) ?
                      Count : Tile * CONTRACT_TILE_ITEMS - 1;
        ULONG Degree = Length < 65536 ? Length : 65536;

        for (Index = Count; Index < Start; Index++) {
            Vertices.push_back(Index);
        }
        Vertices.insert(Vertices.end(), Length, Start);
        Count = Start + Length;
        Edges += Degree - 1;
        Moment += (ULONGLONG)Degree * (Degree - 1);
        if (Length == 257) {
            CHECK(CheckBoundarySolve(Request, Count, DeviceKeys,
                                     Vertices.data(), (ULONG)Moment) == 0);
        }
    }
    for (Index = 0; Index < Count; Index++) {
        Records.push_back(make_uint2(Mix(Index), 2 * Index + (Index & 1)));
    }

    Bytes = Count * sizeof(uint32_t);
    Output.resize(3 * Count);
    CHECK(cudaMalloc(&Input, Bytes) == cudaSuccess);
    CHECK(cudaMalloc(&DeviceRecords, Count * sizeof(uint2)) == cudaSuccess);
    CHECK(cudaMalloc(&Pairs.Keys, 3 * Bytes) == cudaSuccess);
    Pairs.Priors = Pairs.Keys + Count;
    Pairs.Deltas = Pairs.Priors + Count;
    CHECK(cudaMalloc(&Counts, sizeof(*Counts) +
                      Link64ContractScratchBytes(Count)) == cudaSuccess);
    CHECK(cudaMemcpyAsync(Input, Vertices.data(), Bytes,
                          cudaMemcpyHostToDevice, Stream) == cudaSuccess);
    CHECK(cudaMemcpyAsync(DeviceRecords, Records.data(), Count * sizeof(uint2),
                          cudaMemcpyHostToDevice, Stream) == cudaSuccess);

    for (Repeat = 0; Repeat < 5; Repeat++) {
        ULONG Edge = 0;

        CHECK(cudaMemsetAsync(Pairs.Keys, 0xff, 3 * Bytes, Stream) ==
              cudaSuccess);
        CHECK(Link64ContractGroups(Count, Input, DeviceRecords, Pairs,
                                   Counts, Stream) == cudaSuccess);
        CHECK(cudaMemcpyAsync(&Totals, Counts, sizeof(Totals),
                              cudaMemcpyDeviceToHost, Stream) == cudaSuccess);
        CHECK(cudaMemcpyAsync(Output.data(), Pairs.Keys, 3 * Bytes,
                              cudaMemcpyDeviceToHost, Stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(Stream) == cudaSuccess);
        CHECK(Totals.Moment == Moment);
        CHECK(Totals.Edges == Edges);
        for (Index = 0; Index < Count; Index++) {
            ULONG Offset = Index - Vertices[Index];

            if (Offset && Offset < 65536) {
                CHECK(Output[Edge] == Records[Index].x);
                CHECK(Output[Count + Edge] == Records[Index - 1].x);
                CHECK(Output[2 * Count + Edge] ==
                      Records[Index].y - Records[Index - 1].y);
                Edge++;
            }
        }
        CHECK(Edge == Edges);
        CHECK(Output[Edge] == UINT32_MAX);
        CHECK(Output[Count + Edge] == UINT32_MAX);
        CHECK(Output[2 * Count + Edge] == UINT32_MAX);
    }
    CHECK(cudaFree(Counts) == cudaSuccess);
    CHECK(cudaFree(Pairs.Keys) == cudaSuccess);
    CHECK(cudaFree(DeviceRecords) == cudaSuccess);
    CHECK(cudaFree(Input) == cudaSuccess);
    return 0;
}

static
INT
CheckRetries(
    _In_ PH_CU_LINK64_REQUEST Request
    )
{
    PVOID State = nullptr;
    PH_CU_LINK64_STATUS Status;
    PH_CU_LINK64_REQUEST Changed;
    BOOLEAN Solved;
    ULONG Wins = 0;
    ULONG Draw;

    Request.Seeds[0] = Mix(377) | 1;
    Request.Seeds[2] = 19 | (11 << 8);
    Request.Seeds[3] = Mix(73) | 1;
    Changed = Request;
    Changed.Flags.Unused = 1;
    CHECK(PhCuLink64ContractPrepare(&Changed, &State) == E_INVALIDARG);
    CHECK(!State);
    CHECK(PhCuLink64ContractPrepare(&Request, &State) == S_OK);
    CHECK(State);
    CHECK(PhCuLink64ContractBuild(State, &Changed, &Status) == E_INVALIDARG);

    Changed = Request;
    Changed.Seeds[0] += 2;
    CHECK(PhCuLink64ContractBuild(State, &Changed, &Status) == E_INVALIDARG);
    Changed = Request;
    Changed.Seeds[2] ^= 4;
    CHECK(PhCuLink64ContractBuild(State, &Changed, &Status) == E_INVALIDARG);
    Changed = Request;
    Changed.Seeds[3] += 2;
    CHECK(PhCuLink64ContractBuild(State, &Changed, &Status) == E_INVALIDARG);
    Changed = Request;
    Changed.Keys++;
    CHECK(PhCuLink64ContractBuild(State, &Changed, &Status) == E_INVALIDARG);
    Changed = Request;
    Changed.NumberOfKeys--;
    CHECK(PhCuLink64ContractBuild(State, &Changed, &Status) == E_INVALIDARG);

    //
    // Force every key into one B bucket on the first draw. It must
    // fail. Subsequent draws vary all parts of the second-bank hash.
    //

    for (Draw = 0; Draw < 6; Draw++) {
        ULONG Shift = 1 + ((Draw * 7) % 31);

        Request.Seeds[1] = Draw ? (Mix(Draw) | 1) : 0;
        if (Request.HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
            Request.Seeds[2] = 19 | (Shift << 8);
        } else {
            Request.Seeds[2] = 19 | (11 << 8) | (Shift << 16);
        }
        Request.Seeds[4] = Mix(131 + Draw) | 1;
        CHECK(CheckDraw(State, &Request, &Solved) == 0);
        CHECK(Draw || !Solved);
        Wins += Solved;
    }
    CHECK(Wins);
    PhCuLink64ContractDestroy(State);

    //
    // A single first-bank hub should trigger a redraw, leaving the
    // caller with no persistent allocation to reclaim.
    //

    Request.Seeds[0] = 0;
    CHECK(PhCuLink64ContractPrepare(&Request, &State) == S_FALSE);
    CHECK(!State);
    return 0;
}

static
INT
CheckReprepare(
    _In_ PH_CU_LINK64_REQUEST Request,
    _Inout_ PULONG DeviceKeys
    )
{
    PH_CU_LINK64_REQUEST Changed = Request;
    PH_CU_LINK64_STATUS Status;
    cudaStream_t Stream = (cudaStream_t)Request.Stream;
    PVOID State = nullptr;
    PVOID Original;
    BOOLEAN Solved;
    HRESULT Build;
    HRESULT Prepare;

    Changed.NumberOfKeys = 0;
    CHECK(PhCuLink64ContractReprepare(&Changed, &State) == E_INVALIDARG);
    CHECK(!State);
    Changed = Request;
    Changed.Seeds[0] = 0;
    CHECK(PhCuLink64ContractReprepare(&Changed, &State) == S_FALSE);
    CHECK(State);
    Original = State;
    CHECK(PhCuLink64ContractBuild(State, &Changed, &Status) == E_INVALIDARG);
    CHECK(PhCuLink64ContractReprepare(&Request, &State) == S_OK);
    CHECK(State == Original);
    CHECK(CheckDraw(State, &Request, &Solved) == 0 && Solved);

    //
    // A thread without a current context cannot borrow the workspace.
    // A rejected refresh also invalidates it on the original thread.
    //

    std::thread([&]() {
        Build = PhCuLink64ContractBuild(State, &Request, &Status);
        Prepare = PhCuLink64ContractReprepare(&Request, &State);
    }).join();
    CHECK(Build == E_INVALIDARG && Prepare == E_INVALIDARG);
    CHECK(State == Original);
    CHECK(PhCuLink64ContractBuild(State, &Request, &Status) == E_INVALIDARG);
    CHECK(PhCuLink64ContractReprepare(&Request, &State) == S_OK);

    Changed = Request;
    Changed.NumberOfKeys = Request.NumberOfKeys - 1;
    CHECK(PhCuLink64ContractReprepare(&Changed, &State) == E_INVALIDARG);
    CHECK(State == Original);
    CHECK(PhCuLink64ContractBuild(State, &Request, &Status) == E_INVALIDARG);
    Changed = Request;
    Changed.Stream = nullptr;
    CHECK(PhCuLink64ContractReprepare(&Changed, &State) == E_INVALIDARG);
    CHECK(State == Original);

    Request.Seeds[0] = 2;
    CHECK(PhCuLink64ContractReprepare(&Request, &State) == S_OK);
    CHECK(CheckDraw(State, &Request, &Solved) == 0 && !Solved);
    Changed = Request;
    Changed.Seeds[0] = 0;
    CHECK(PhCuLink64ContractReprepare(&Changed, &State) == S_FALSE);
    CHECK(State == Original);
    CHECK(PhCuLink64ContractBuild(State, &Changed, &Status) == E_INVALIDARG);
    CHECK(PhCuLink64ContractBuild(State, &Request, &Status) == E_INVALIDARG);

    //
    // With one second-bank bucket, a single duplicate first vertex
    // creates a cycle. Replace that key and require a fresh forest.
    //

    Request.Seeds[0] = 1;
    Keys[0] = Request.Bank1Vertices + 1;
    CHECK(cudaMemcpyAsync(DeviceKeys, Keys, sizeof(*Keys),
                          cudaMemcpyHostToDevice, Stream) == cudaSuccess);
    CHECK(PhCuLink64ContractReprepare(&Request, &State) == S_OK);
    CHECK(CheckDraw(State, &Request, &Solved) == 0 && !Solved);
    Keys[0] = 0;
    CHECK(cudaMemcpyAsync(DeviceKeys, Keys, sizeof(*Keys),
                          cudaMemcpyHostToDevice, Stream) == cudaSuccess);
    CHECK(PhCuLink64ContractReprepare(&Request, &State) == S_OK);
    CHECK(State == Original);
    CHECK(CheckDraw(State, &Request, &Solved) == 0 && Solved);
    PhCuLink64ContractDestroy(State);
    return 0;
}

INT
main(
    VOID
    )
{
    const PERFECT_HASH_HASH_FUNCTION_ID Hashes[] = {
        PerfectHashHashMultiplyShiftRFunctionId,
        PerfectHashHashMultiplyShiftRXFunctionId,
        PerfectHashHashMulshrolate2RXFunctionId,
        PerfectHashHashMulshrolate4RXFunctionId,
        PerfectHashHashXorShiftMultiplyRXFunctionId,
        PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId,
    };
    PH_CU_LINK64_REQUEST Request = {};
    PH_CU_PARTITION_SET Partitions = {};
    cudaStream_t Stream;
    cudaError_t Error;
    INT Devices;
    ULONG Index;
    PVOID State;
    BOOLEAN Solved;
    PULONG DeviceKeys;

    Error = cudaGetDeviceCount(&Devices);
    if (Error == cudaErrorNoDevice || Error == cudaErrorInsufficientDriver ||
        (Error == cudaSuccess && !Devices)) {
        return 77;
    }
    CHECK(Error == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&Stream, cudaStreamNonBlocking) ==
          cudaSuccess);
    CHECK(cudaMalloc(&DeviceKeys, sizeof(Keys)) == cudaSuccess);
    CHECK(cudaMalloc(&Request.Link, sizeof(HostLink)) == cudaSuccess);
    CHECK(cudaMalloc(&Request.Assigned, sizeof(HostAssigned)) == cudaSuccess);
    CHECK(cudaMalloc(&Request.Status, sizeof(*Request.Status)) == cudaSuccess);

    Request.SizeOfStruct = sizeof(Request);
    Request.Flags.Verify = TRUE;
    Request.NumberOfKeys = KEY_COUNT;
    Request.AssignedMask = 8191;
    Request.Keys = DeviceKeys;
    Request.Stream = Stream;
    for (Index = 0; Index < KEY_COUNT; Index++) {
        Keys[Index] = Mix(Index + 1);
    }
    CHECK(cudaMemcpyAsync(DeviceKeys, Keys, KEY_COUNT * sizeof(*Keys),
                          cudaMemcpyHostToDevice, Stream) == cudaSuccess);

    for (Index = 0; Index < ARRAYSIZE(Hashes); Index++) {
        Request.HashFunctionId = Hashes[Index];
        Request.Layout = PH_CU_LINK64_LAYOUT_FAST_RANGE;
        Request.Bank1Vertices = 8003;
        Request.Bank2Vertices = 7717;
        Request.NumberOfVertices =
            Request.Bank1Vertices + Request.Bank2Vertices;
        Request.AssignedBytes = sizeof(ULONG);
        CHECK(CheckRetries(Request) == 0);

        Request.Layout = PH_CU_LINK64_LAYOUT_BIPARTITE_POW2;
        Request.Bank1Vertices = 8192;
        Request.VertexMask = 8191;
        Request.NumberOfVertices = 2 * Request.Bank1Vertices;
        Request.AssignedBytes = sizeof(USHORT);
        CHECK(CheckRetries(Request) == 0);
    }

    CHECK(CheckGroups(Request, DeviceKeys) == 0);

    //
    // An injective first bank eliminates every edge. This still needs
    // to publish the same forest as a direct build.
    //

    Request.HashFunctionId = PerfectHashHashMultiplyShiftRFunctionId;
    Request.Seeds[0] = 1;
    for (Index = 0; Index < KEY_COUNT; Index++) {
        Keys[Index] = Index;
    }
    CHECK(cudaMemcpyAsync(DeviceKeys, Keys, KEY_COUNT * sizeof(*Keys),
                          cudaMemcpyHostToDevice, Stream) == cudaSuccess);
    CHECK(PhCuLink64ContractPrepare(&Request, &State) == S_OK);
    CHECK(CheckDraw(State, &Request, &Solved) == 0);
    CHECK(Solved);
    PhCuLink64ContractDestroy(State);
    CHECK(CheckReprepare(Request, DeviceKeys) == 0);

    //
    // A stream outside the supplied partition set cannot silently
    // borrow a different partition's memory.
    //

    Partitions.NumberOfPartitions = 1;
    Request.Partitions = &Partitions;
    CHECK(PhCuLink64ContractPrepare(&Request, &State) == E_INVALIDARG);
    CHECK(!State);
    Request.Partitions = nullptr;
    Request.Layout = PH_CU_LINK64_LAYOUT_CLASSIC_POW2;
    CHECK(PhCuLink64ContractPrepare(&Request, &State) == E_INVALIDARG);
    CHECK(!State);
    PhCuLink64ContractDestroy(State);
    CHECK(cudaFree(Request.Status) == cudaSuccess);
    CHECK(cudaFree(Request.Assigned) == cudaSuccess);
    CHECK(cudaFree(Request.Link) == cudaSuccess);
    CHECK(cudaFree(DeviceKeys) == cudaSuccess);
    CHECK(cudaStreamDestroy(Stream) == cudaSuccess);
    return 0;
}
