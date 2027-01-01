/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaLink64Test.c

Abstract:

    Exercise the Link64 solver and the CUDA locality helpers on a live
    device.

    The serial host solver is the oracle.  Both solvers link every root
    beneath the smaller root, so a solved table must match the oracle bit
    for bit whatever order the device threads ran in.  Each device result
    is also checked directly: every key's two assigned values must sum to
    the key's index, every parent must have a smaller number than its
    child, and no vertex may have a parent in bank B.

    Sections:

        api         Argument validation.
        matrix      Six hash functions, three layouts, 16-bit and 32-bit
                    assigned values, random keys, several launch shapes,
                    with and without the degree-one pre-strip.
        hard        Hubs, long paths and spanning trees assembled from a
                    pool of hashed keys, each with and without one extra
                    key that closes a cycle, a duplicate edge or a
                    self-loop.
        screen      One block per candidate seed set in shared memory.
        partition   Two solves at once, each confined to half the device.
        memory      Large allocations and the persisting cache window.
        host        Device topology, thread binding and staging memory.
        unified     Keys and results in memory both sides can address,
                    including the host route for tiny tables.

--*/

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <PerfectHash/PerfectHash.h>
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <sched.h>
#endif

#include <PerfectHash/PerfectHashCudaLink64.h>
#include "../src/PerfectHash/CuLocality.h"

#define MAXIMUM_KEYS 1000000u
#define MAXIMUM_VERTICES 4194304u
#define MAXIMUM_CANDIDATES 128u
#define SMALL_POOL_KEYS 600000u
#define LARGE_POOL_KEYS 1600000u

#define LAYOUT_COUNT 3
#define HASH_COUNT 6

static const PERFECT_HASH_HASH_FUNCTION_ID HashIds[HASH_COUNT] = {
    PerfectHashHashMultiplyShiftRFunctionId,
    PerfectHashHashMultiplyShiftRXFunctionId,
    PerfectHashHashMulshrolate2RXFunctionId,
    PerfectHashHashMulshrolate4RXFunctionId,
    PerfectHashHashXorShiftMultiplyRXFunctionId,
    PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId,
};

static const char *HashNames[HASH_COUNT] = {
    "MultiplyShiftR",
    "MultiplyShiftRX",
    "Mulshrolate2RX",
    "Mulshrolate4RX",
    "XorShiftMultiplyRX",
    "MultiplyXorShiftMultiplyRX",
};

static const ULONG Layouts[LAYOUT_COUNT] = {
    PH_CU_LINK64_LAYOUT_FAST_RANGE,
    PH_CU_LINK64_LAYOUT_BIPARTITE_POW2,
    PH_CU_LINK64_LAYOUT_CLASSIC_POW2,
};

static const char *LayoutNames[LAYOUT_COUNT] = {
    "FastRange",
    "BipartitePow2",
    "ClassicPow2",
};

//
// Launch shapes.  Zero selects the default.  The narrow shapes run the
// keys almost in order and the wide ones put one key on every thread.
//

typedef struct _LAUNCH_SHAPE {
    ULONG MultiprocessorCount;
    ULONG ThreadsPerBlock;
    ULONG MinimumKeysPerThread;
} LAUNCH_SHAPE;

static const LAUNCH_SHAPE LaunchShapes[] = {
    { 0, 0, 0 },
    { 0, 32, 1 },
    { 0, 1024, 4 },
    { 1, 64, 1 },
    { 2, 128, 16 },
};

typedef struct _TEST_BUFFERS {
    PULONG Keys;
    PULONGLONG OracleLink;
    PULONG OracleAssigned;
    PULONGLONG LinkCopy;
    PULONG AssignedCopy;
    PULONG AssignedCopy2;
    PULONG Roots;

    PULONG DeviceKeys;
    PULONGLONG DeviceLink;
    PVOID DeviceAssigned;
    PULONG DeviceScratch;
    PPH_CU_LINK64_STATUS DeviceStatus;

    PULONGLONG DeviceLink2;
    PVOID DeviceAssigned2;
    PPH_CU_LINK64_STATUS DeviceStatus2;

    PULONG SeedTable;
    PULONG Verdicts;
    PULONG DeviceSeedTable;
    PULONG DeviceVerdicts;
} TEST_BUFFERS;

static TEST_BUFFERS Buffers;
static ULONGLONG RandomState = 0x243f6a8885a308d3ull;
static BOOLEAN Quick;
static ULONG Solves;
static ULONG Rejections;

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

//
// Copy pageable host memory to the device and wait for it.  The copy can
// return before the transfer has finished, and the non-blocking streams
// some tests go on to use do not wait for the default stream.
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

//
// A bijection on 32 bits, so distinct inputs give distinct keys.  Zero
// maps to zero, and a zero key hashes to vertex zero twice under every
// multiplicative hash, so callers keep the input nonzero.
//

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

static
ULONG
RoundUpPowerOfTwo(
    _In_ ULONG Value
    )
{
    ULONG Result = 1;

    while (Result < Value) {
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
ULONG
ReadAssigned(
    _In_ ULONG AssignedBytes,
    _In_ const VOID *Assigned,
    _In_ ULONG Vertex
    )
{
    if (AssignedBytes == sizeof(USHORT)) {
        return ((const USHORT *)Assigned)[Vertex];
    }
    return ((const ULONG *)Assigned)[Vertex];
}

//
// Describe a graph for the given number of keys.  The bank sizes for
// FastRange are odd and unequal on purpose.
//

static
VOID
InitializeRequest(
    _Out_ PPH_CU_LINK64_REQUEST Request,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout,
    _In_ ULONG AssignedBytes,
    _In_ ULONG NumberOfKeys
    )
{
    const ULONG Edges = RoundUpPowerOfTwo(NumberOfKeys);
    ULONG Bank;

    memset(Request, 0, sizeof(*Request));
    Request->SizeOfStruct = sizeof(*Request);
    Request->HashFunctionId = HashFunctionId;
    Request->Layout = Layout;
    Request->AssignedBytes = AssignedBytes;
    Request->NumberOfKeys = NumberOfKeys;

    switch (Layout) {
        case PH_CU_LINK64_LAYOUT_FAST_RANGE:
            Bank = (ULONG)(((ULONGLONG)NumberOfKeys * 115) / 100) + 2;
            Request->Bank1Vertices = Bank | 1;
            Request->Bank2Vertices = (Bank | 1) + 2;
            Request->NumberOfVertices = Request->Bank1Vertices +
                                        Request->Bank2Vertices;
            Request->AssignedMask = AssignedBytes == sizeof(USHORT) ?
                0xffffu : 0xffffffffu;
            break;

        case PH_CU_LINK64_LAYOUT_BIPARTITE_POW2:
            Bank = RoundUpPowerOfTwo(
                (ULONG)(((ULONGLONG)NumberOfKeys * 115) / 100) + 1);
            Request->Bank1Vertices = Bank;
            Request->VertexMask = Bank - 1;
            Request->NumberOfVertices = Bank * 2;
            Request->AssignedMask = Edges - 1;
            break;

        default:
            Bank = RoundUpPowerOfTwo(
                (ULONG)(((ULONGLONG)NumberOfKeys * 24) / 10) + 2);
            Request->Bank1Vertices = Bank;
            Request->VertexMask = Bank - 1;
            Request->NumberOfVertices = Bank;
            Request->AssignedMask = Edges - 1;
            break;
    }

    Request->Keys = Buffers.DeviceKeys;
    Request->Link = Buffers.DeviceLink;
    Request->Assigned = Buffers.DeviceAssigned;
    Request->Scratch = Buffers.DeviceScratch;
    Request->Status = Buffers.DeviceStatus;
}

//
// Override the shape with explicit vertex counts, for the hard cases.
//

static
VOID
SetVertices(
    _Inout_ PPH_CU_LINK64_REQUEST Request,
    _In_ ULONG Bank1Vertices,
    _In_ ULONG Bank2Vertices
    )
{
    switch (Request->Layout) {
        case PH_CU_LINK64_LAYOUT_FAST_RANGE:
            Request->Bank1Vertices = Bank1Vertices;
            Request->Bank2Vertices = Bank2Vertices;
            Request->NumberOfVertices = Bank1Vertices + Bank2Vertices;
            break;

        case PH_CU_LINK64_LAYOUT_BIPARTITE_POW2:
            Request->Bank1Vertices = Bank1Vertices;
            Request->VertexMask = Bank1Vertices - 1;
            Request->NumberOfVertices = Bank1Vertices * 2;
            break;

        default:
            Request->Bank1Vertices = Bank1Vertices;
            Request->VertexMask = Bank1Vertices - 1;
            Request->NumberOfVertices = Bank1Vertices;
            break;
    }
}

static
VOID
SetNumberOfKeys(
    _Inout_ PPH_CU_LINK64_REQUEST Request,
    _In_ ULONG NumberOfKeys
    )
{
    Request->NumberOfKeys = NumberOfKeys;
    if (Request->Layout != PH_CU_LINK64_LAYOUT_FAST_RANGE) {
        Request->AssignedMask = RoundUpPowerOfTwo(NumberOfKeys) - 1;
    }
}

//
// Pick seeds the way a solver would: odd multipliers, and for the
// power-of-two layouts a first shift that leaves exactly the vertex bits.
// The two inner shifts stay nonzero, as a zero shift would cancel an
// xorshift term entirely.
//

static
VOID
RandomizeSeeds(
    _Inout_ PPH_CU_LINK64_REQUEST Request
    )
{
    ULONG Index;
    ULONG Byte1;
    ULONG Byte2;
    ULONG Byte3;
    ULONG Shift;

    for (Index = 0; Index < PH_CU_LINK64_MAX_SEEDS; Index++) {
        Request->Seeds[Index] = (ULONG)NextRandom() | 1u;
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
    Request->Seeds[2] = Byte1 | (Byte2 << 8) | (Byte3 << 16);
}

static
VOID
SetLaunchShape(
    _Inout_ PPH_CU_LINK64_REQUEST Request,
    _In_ ULONG ShapeIndex
    )
{
    const LAUNCH_SHAPE *Shape;

    Shape = &LaunchShapes[ShapeIndex % ARRAYSIZE(LaunchShapes)];
    Request->MultiprocessorCount = Shape->MultiprocessorCount;
    Request->ThreadsPerBlock = Shape->ThreadsPerBlock;
    Request->MinimumKeysPerThread = Shape->MinimumKeysPerThread;
}

//
// Run the oracle with the request's graph and seeds.
//

static
HRESULT
RunOracle(
    _In_ PPH_CU_LINK64_REQUEST Request
    )
{
    PH_CU_LINK64_REQUEST Oracle = *Request;

    Oracle.Flags.AsULong = 0;
    Oracle.Keys = Buffers.Keys;
    Oracle.Link = Buffers.OracleLink;
    Oracle.Assigned = Buffers.OracleAssigned;
    return PhCuLink64SolveHost(&Oracle);
}

//
// Verify the device forest and find its roots in one pass.  Parents
// precede children, so the root of each parent has already been computed.
//

static
_Success_(return == 0)
INT
CheckForest(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_reads_(Request->NumberOfVertices) const ULONGLONG *Link,
    _Out_writes_(Request->NumberOfVertices) PULONG Roots,
    _Out_ PULONG NumberOfLinks
    )
{
    const BOOLEAN Signed = Request->Layout == PH_CU_LINK64_LAYOUT_CLASSIC_POW2;
    const ULONG Mask = Signed ? 0x7fffffffu : 0xffffffffu;
    ULONG Vertex;
    ULONG Parent;
    ULONG Links = 0;

    for (Vertex = 0; Vertex < Request->NumberOfVertices; Vertex++) {
        Parent = (ULONG)Link[Vertex] & Mask;
        if (!Parent) {
            Roots[Vertex] = Vertex;
            continue;
        }
        Links++;

        //
        // A parent has a smaller number than its child, and with banks
        // it is always in bank A.
        //

        Parent--;
        CHECK(Parent < Request->NumberOfVertices);
        CHECK(Parent < Vertex);
        if (!Signed) {
            CHECK(Parent < Request->Bank1Vertices);
        }
        Roots[Vertex] = Roots[Parent];
    }
    *NumberOfLinks = Links;
    return 0;
}

//
// Every key's two assigned values must sum to the key's index.  The
// indices are distinct, so this is a bijection onto [0, NumberOfKeys).
//

static
INT
CheckBijection(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_ const VOID *Assigned
    )
{
    ULONG Index;
    ULONG Vertex1;
    ULONG Vertex2;
    ULONG Sum;

    for (Index = 0; Index < Request->NumberOfKeys; Index++) {
        CHECK(PhCuLink64HashKey(Request, Buffers.Keys[Index], &Vertex1,
                                &Vertex2));
        CHECK(Vertex1 < Request->NumberOfVertices);
        CHECK(Vertex2 < Request->NumberOfVertices);
        CHECK(Vertex1 != Vertex2);
        Sum = ReadAssigned(Request->AssignedBytes, Assigned, Vertex1) +
              ReadAssigned(Request->AssignedBytes, Assigned, Vertex2);
        CHECK((Sum & Request->AssignedMask) == Index);
    }
    return 0;
}

//
// Solve on the device and check the outcome against the oracle's.
//

static
INT
RunDevice(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_ HRESULT OracleResult,
    _In_ BOOLEAN CompareAssigned,
    _Out_opt_ PPH_CU_LINK64_STATUS StatusPointer
    )
{
    const SIZE_T LinkBytes = (SIZE_T)Request->NumberOfVertices *
                             sizeof(ULONGLONG);
    const SIZE_T AssignedBytes = (SIZE_T)Request->NumberOfVertices *
                                 Request->AssignedBytes;
    const BOOLEAN Prestrip = Request->Flags.Prestrip;
    PH_CU_LINK64_STATUS Status;
    HRESULT Result;
    ULONG Links = 0;
    ULONG Vertex;

    CHECK(Request->NumberOfVertices <= MAXIMUM_VERTICES);
    Result = PhCuLink64Solve(Request, &Status);
    if (StatusPointer) {
        *StatusPointer = Status;
    }

    CHECK(Result == S_OK ||
          Result == PH_E_GRAPH_CYCLIC_FAILURE ||
          Result == PH_E_GRAPH_VERTEX_COLLISION_FAILURE);
    CHECK(SUCCEEDED(Result) == SUCCEEDED(OracleResult));
    CHECK(Status.VerifyFailures == 0);

    CUDA_CHECK(cudaMemcpy(Buffers.LinkCopy, Request->Link, LinkBytes,
                          cudaMemcpyDeviceToHost));
    CHECK(!CheckForest(Request, Buffers.LinkCopy, Buffers.Roots, &Links));

    if (FAILED(Result)) {
        CHECK(Status.Abort != PH_CU_LINK64_ABORT_NONE);
        CHECK(Links < Request->NumberOfKeys);
        Rejections++;
        return 0;
    }

    Solves++;
    CHECK(Status.Abort == PH_CU_LINK64_ABORT_NONE);
    CUDA_CHECK(cudaMemcpy(Buffers.AssignedCopy, Request->Assigned,
                          AssignedBytes, cudaMemcpyDeviceToHost));
    CHECK(!CheckBijection(Request, Buffers.AssignedCopy));

    //
    // The pre-strip keeps degree-one keys out of the forest and places
    // their leaves after the resolve.  The forest is then smaller than
    // the oracle's and the leaf values can differ from it, so the
    // bijection checked above is the whole of what it promises.
    //

    if (Prestrip) {
        CHECK(Links <= Request->NumberOfKeys);
        return 0;
    }

    //
    // One link per key, the same trees as the oracle, and the same
    // values.
    //

    CHECK(Links == Request->NumberOfKeys);
    for (Vertex = 0; Vertex < Request->NumberOfVertices; Vertex++) {
        ULONG Walk = Vertex;
        ULONG Parent;

        for (;;) {
            Parent = (ULONG)Buffers.OracleLink[Walk] &
                (Request->Layout == PH_CU_LINK64_LAYOUT_CLASSIC_POW2 ?
                 0x7fffffffu : 0xffffffffu);
            if (!Parent) {
                break;
            }
            Walk = Parent - 1u;
        }
        CHECK(Buffers.Roots[Vertex] == Walk);
    }
    if (CompareAssigned) {
        CHECK(memcmp(Buffers.AssignedCopy, Buffers.OracleAssigned,
                     AssignedBytes) == 0);
    }
    return 0;
}

//
// Argument validation.  None of these reach the device.
//

static
INT
TestApi(
    VOID
    )
{
    PH_CU_LINK64_REQUEST Request;
    PH_CU_LINK64_REQUEST Good;
    PH_CU_LINK64_STATUS Status;
    PH_CU_LINK64_SCREEN Screen;
    ULONG Vertex1;
    ULONG Vertex2;

    InitializeRequest(&Good, HashIds[0], PH_CU_LINK64_LAYOUT_FAST_RANGE,
                      sizeof(ULONG), 100);
    RandomizeSeeds(&Good);

    //
    // Every entry point checks its arguments before it reads them.
    //

#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCuLink64SubmitBuild(NULL) == E_INVALIDARG);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCuLink64SubmitResolve(NULL) == E_INVALIDARG);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCuLink64Submit(NULL) == E_INVALIDARG);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCuLink64Collect(NULL, &Status) == E_INVALIDARG);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCuLink64Collect(&Good, NULL) == E_INVALIDARG);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCuLink64SolveHost(NULL) == E_INVALIDARG);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(!PhCuLink64HashKey(NULL, 1, &Vertex1, &Vertex2));
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(!PhCuLink64HashKey(&Good, 1, NULL, &Vertex2));
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(!PhCuLink64HashKey(&Good, 1, &Vertex1, NULL));
    CHECK(PhCuLink64HashKey(&Good, 1, &Vertex1, &Vertex2));

#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCuLink64Solve(NULL, &Status) == E_INVALIDARG);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCuLink64Solve(&Good, NULL) == E_INVALIDARG);

    Request = Good;
    Request.Flags.Unused = 1;
    CHECK(!IsValidPhCuLink64Flags(&Request.Flags));
    CHECK(PhCuLink64SubmitBuild(&Request) == E_INVALIDARG);
    CHECK(PhCuLink64SubmitResolve(&Request) == E_INVALIDARG);
    CHECK(PhCuLink64Submit(&Request) == E_INVALIDARG);
    CHECK(PhCuLink64Collect(&Request, &Status) == E_INVALIDARG);
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);
    CHECK(PhCuLink64SolveHost(&Request) == E_INVALIDARG);
    CHECK(!PhCuLink64HashKey(&Request, 1, &Vertex1, &Vertex2));

    Request = Good;
    Request.SizeOfStruct--;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);
    CHECK(PhCuLink64Collect(&Request, &Status) == E_INVALIDARG);
    CHECK(!PhCuLink64HashKey(&Request, 1, &Vertex1, &Vertex2));

    //
    // Reject malformed host requests before clearing the status block
    // or waiting on the stream.
    //

    Request = Good;
    Request.Flags.HostAddressable = TRUE;
    Status.Abort = PH_CU_LINK64_ABORT_CYCLE;
    Request.Flags.Unused = 1;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);
    CHECK(Status.Abort == PH_CU_LINK64_ABORT_CYCLE);
    Request.Flags.Unused = 0;
    Request.NumberOfKeys = 0;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);
    CHECK(Status.Abort == PH_CU_LINK64_ABORT_CYCLE);

    Request = Good;
    Request.Keys = NULL;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);

    Request = Good;
    Request.NumberOfKeys = 0;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);

    Request = Good;
    Request.AssignedBytes = 3;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);

    Request = Good;
    Request.AssignedMask = 0x1234;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);

    //
    // A mask that cannot represent every key index.
    //

    Request = Good;
    Request.AssignedMask = 63;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);

    Request = Good;
    Request.AssignedBytes = sizeof(USHORT);
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);

    Request = Good;
    Request.Bank2Vertices++;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);

    Request = Good;
    Request.Layout = 7;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);

    //
    // The host solver refuses what the device refuses.
    //

    Request = Good;
    Request.Bank2Vertices++;
    CHECK(PhCuLink64SolveHost(&Request) == E_INVALIDARG);

    Request = Good;
    Request.Bank1Vertices = 0;
    CHECK(PhCuLink64SolveHost(&Request) == E_INVALIDARG);

    Request = Good;
    Request.AssignedMask = 63;
    CHECK(PhCuLink64SolveHost(&Request) == E_INVALIDARG);

    Request = Good;
    Request.AssignedMask = 0x1234;
    CHECK(PhCuLink64SolveHost(&Request) == E_INVALIDARG);

    Request = Good;
    Request.AssignedBytes = sizeof(USHORT);
    CHECK(PhCuLink64SolveHost(&Request) == E_INVALIDARG);

    Request = Good;
    Request.Layout = 7;
    CHECK(PhCuLink64SolveHost(&Request) == E_INVALIDARG);

    Request = Good;
    Request.Flags.Prestrip = TRUE;
    Request.Scratch = NULL;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);

    Request = Good;
    Request.HashFunctionId = PerfectHashInvalidHashFunctionId;
    CHECK(PhCuLink64Solve(&Request, &Status) ==
          PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU);
    CHECK(PhCuLink64SolveHost(&Request) ==
          PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU);

    //
    // A single space keeps its parent in 31 bits.
    //

    InitializeRequest(&Request, HashIds[0], PH_CU_LINK64_LAYOUT_CLASSIC_POW2,
                      sizeof(ULONG), 100);
    Request.NumberOfVertices = 0x80000000u;
    Request.VertexMask = 0x7fffffffu;
    CHECK(PhCuLink64Solve(&Request, &Status) == PH_E_NOT_IMPLEMENTED);
    CHECK(PhCuLink64SolveHost(&Request) == PH_E_NOT_IMPLEMENTED);

    //
    // A mask or a final shift that could index past a bank.
    //

    InitializeRequest(&Request, HashIds[0],
                      PH_CU_LINK64_LAYOUT_BIPARTITE_POW2, sizeof(ULONG),
                      100);
    RandomizeSeeds(&Request);
    Request.VertexMask = Request.Bank1Vertices;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);
    CHECK(PhCuLink64SolveHost(&Request) == E_INVALIDARG);

    InitializeRequest(&Request, HashIds[0], PH_CU_LINK64_LAYOUT_CLASSIC_POW2,
                      sizeof(ULONG), 100);
    RandomizeSeeds(&Request);
    Request.VertexMask = Request.NumberOfVertices;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);
    CHECK(PhCuLink64SolveHost(&Request) == E_INVALIDARG);

    InitializeRequest(&Request, PerfectHashHashMultiplyShiftRXFunctionId,
                      PH_CU_LINK64_LAYOUT_CLASSIC_POW2, sizeof(ULONG), 100);
    RandomizeSeeds(&Request);
    Request.Seeds[2] &= ~0xffu;
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);
    CHECK(PhCuLink64SolveHost(&Request) == E_INVALIDARG);

    InitializeRequest(&Request, PerfectHashHashMultiplyShiftRXFunctionId,
                      PH_CU_LINK64_LAYOUT_BIPARTITE_POW2, sizeof(ULONG),
                      100);
    RandomizeSeeds(&Request);
    Request.Seeds[2] = (Request.Seeds[2] & ~0xffu) |
                       ((Request.Seeds[2] & 0xffu) - 1u);
    CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);
    CHECK(PhCuLink64SolveHost(&Request) == E_INVALIDARG);

    memset(&Screen, 0, sizeof(Screen));
    CHECK(PhCuLink64Screen(&Screen, &Status) == E_INVALIDARG);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCuLink64Screen(NULL, &Status) == E_INVALIDARG);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCuLink64CollectScreen(NULL, &Status) == E_INVALIDARG);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCuLink64CollectScreen(&Screen, NULL) == E_INVALIDARG);
    CHECK(PhCuLink64CollectScreen(&Screen, &Status) == E_INVALIDARG);

    //
    // Start with a valid layout. The pointers only need to be present
    // because each invalid screen must be refused before launch.
    //

    Screen.SizeOfStruct = sizeof(Screen);
    Screen.HashFunctionId = Good.HashFunctionId;
    Screen.Layout = PH_CU_LINK64_LAYOUT_FAST_RANGE;
    Screen.NumberOfKeys = Good.NumberOfKeys;
    Screen.NumberOfVertices = Good.NumberOfVertices;
    Screen.Bank1Vertices = Good.Bank1Vertices;
    Screen.Bank2Vertices = Good.Bank2Vertices;
    Screen.NumberOfCandidates = 1;
    Screen.Keys = Good.Keys;
    Screen.SeedTable = Good.Keys;
    Screen.Verdicts = (PULONG)Good.Assigned;
    Screen.Status = Good.Status;

    //
    // Screens reject even the flags defined for solve requests.
    //

    Screen.Flags.Unused = 1;
    CHECK(PhCuLink64SubmitScreen(&Screen) == E_INVALIDARG);
    CHECK(PhCuLink64CollectScreen(&Screen, &Status) == E_INVALIDARG);
    CHECK(PhCuLink64Screen(&Screen, &Status) == E_INVALIDARG);
    Screen.Flags.Unused = 0;
    Screen.Flags.Verify = TRUE;
    CHECK(IsValidPhCuLink64Flags(&Screen.Flags));
    CHECK(PhCuLink64SubmitScreen(&Screen) == E_INVALIDARG);
    CHECK(PhCuLink64CollectScreen(&Screen, &Status) == E_INVALIDARG);
    CHECK(PhCuLink64Screen(&Screen, &Status) == E_INVALIDARG);
    Screen.Flags.Verify = FALSE;
    Screen.SizeOfStruct--;
    CHECK(PhCuLink64CollectScreen(&Screen, &Status) == E_INVALIDARG);
    Screen.SizeOfStruct = sizeof(Screen);

    if (Good.NumberOfVertices <= PhCuLink64ScreenMaximumVertices()) {
        Screen.Bank2Vertices++;
        CHECK(PhCuLink64SubmitScreen(&Screen) == E_INVALIDARG);
        Screen.Bank2Vertices = Good.Bank2Vertices;
        Screen.Layout = 7;
        CHECK(PhCuLink64SubmitScreen(&Screen) == E_INVALIDARG);
    }
    return 0;
}

//
// One trial: the oracle, then the device under four configurations.
//

static
INT
RunTrial(
    _Inout_ PPH_CU_LINK64_REQUEST Request,
    _In_ ULONG Trial,
    _Out_ PBOOLEAN Solved
    )
{
    const SIZE_T LinkBytes = (SIZE_T)Request->NumberOfVertices *
                             sizeof(ULONGLONG);
    const SIZE_T AssignedBytes = (SIZE_T)Request->NumberOfVertices *
                                 Request->AssignedBytes;
    HRESULT OracleResult;

    OracleResult = RunOracle(Request);
    CHECK(OracleResult == S_OK ||
          OracleResult == PH_E_GRAPH_CYCLIC_FAILURE ||
          OracleResult == PH_E_GRAPH_VERTEX_COLLISION_FAILURE);
    *Solved = SUCCEEDED(OracleResult);

    //
    // The default shape.
    //

    Request->Flags.AsULong = 0;
    Request->Flags.Verify = TRUE;
    SetLaunchShape(Request, 0);
    CHECK(!RunDevice(Request, OracleResult, TRUE, NULL));

    //
    // Another shape, with the caller clearing the forest.
    //

    CUDA_CHECK(cudaMemset(Request->Link, 0, LinkBytes));
    Request->Flags.LinkIsClear = TRUE;
    SetLaunchShape(Request, 1 + Trial);
    CHECK(!RunDevice(Request, OracleResult, TRUE, NULL));

    //
    // The pre-strip assigns leaves differently from the oracle, but must
    // itself give the same answer in every shape.
    //

    Request->Flags.LinkIsClear = FALSE;
    Request->Flags.Prestrip = TRUE;
    SetLaunchShape(Request, 0);
    CHECK(!RunDevice(Request, OracleResult, FALSE, NULL));

    if (*Solved && Request->NumberOfKeys <= 100003) {
        memcpy(Buffers.AssignedCopy2, Buffers.AssignedCopy, AssignedBytes);
        SetLaunchShape(Request, 2 + Trial);
        CHECK(!RunDevice(Request, OracleResult, FALSE, NULL));
        CHECK(memcmp(Buffers.AssignedCopy, Buffers.AssignedCopy2,
                     AssignedBytes) == 0);
    }
    return 0;
}

static
INT
TestMatrix(
    VOID
    )
{
    static const ULONG FullCounts[] = {
        1, 2, 3, 17, 255, 4096, 31000, 100003, 1000000
    };
    static const ULONG QuickCounts[] = { 1, 17, 4096, 31000 };
    const ULONG *Counts = Quick ? QuickCounts : FullCounts;
    const ULONG NumberOfCounts = Quick ? ARRAYSIZE(QuickCounts) :
                                         ARRAYSIZE(FullCounts);
    const ULONG Wanted = Quick ? 1 : 2;
    PH_CU_LINK64_REQUEST Request;
    ULONG HashIndex;
    ULONG LayoutIndex;
    ULONG CountIndex;
    ULONG Width;
    ULONG Trial;
    ULONG Index;
    ULONG NumberOfKeys;
    ULONG Solved;
    ULONG Rejected;
    ULONG Target;
    ULONG LargeSolved = 0;
    ULONG LargeRejected = 0;
    BOOLEAN WasSolved;
    BOOLEAN Large;

    for (HashIndex = 0; HashIndex < HASH_COUNT; HashIndex++) {
        for (LayoutIndex = 0; LayoutIndex < LAYOUT_COUNT; LayoutIndex++) {
            for (CountIndex = 0; CountIndex < NumberOfCounts; CountIndex++) {
                for (Width = sizeof(USHORT); Width <= sizeof(ULONG);
                     Width += sizeof(USHORT)) {

                    NumberOfKeys = Counts[CountIndex];
                    if (Width == sizeof(USHORT) && NumberOfKeys > 65536) {
                        continue;
                    }

                    for (Index = 0; Index < NumberOfKeys; Index++) {
                        Buffers.Keys[Index] = MixKey(
                            Index + 1u + (ULONG)(HashIndex * 0x01000193u) +
                            (CountIndex << 24));
                    }
                    CHECK(!Upload(Buffers.DeviceKeys, Buffers.Keys,
                                  (SIZE_T)NumberOfKeys * sizeof(ULONG)));

                    InitializeRequest(&Request, HashIds[HashIndex],
                                      Layouts[LayoutIndex], Width,
                                      NumberOfKeys);

                    //
                    // Keep going until both outcomes have been seen.  A
                    // graph of a few keys is almost never cyclic, so only
                    // ask that of the larger sizes.  At the largest size
                    // the purely multiplicative hashes almost never give
                    // an acyclic graph for random keys, so that size runs
                    // a fixed number of trials and is judged as a whole.
                    //

                    Large = NumberOfKeys >= 1000000;
                    Target = Large ? 1 : Wanted;
                    Solved = 0;
                    Rejected = 0;
                    for (Trial = 0; Trial < (Large ? 8u : 96u); Trial++) {
                        if (Solved >= Target &&
                            (Rejected >= Target || NumberOfKeys < 255)) {
                            break;
                        }
                        RandomizeSeeds(&Request);
                        if (RunTrial(&Request, Trial, &WasSolved)) {
                            fprintf(stderr,
                                    "matrix: %s %s keys=%u width=%u "
                                    "trial=%u\n",
                                    HashNames[HashIndex],
                                    LayoutNames[LayoutIndex],
                                    (unsigned)NumberOfKeys,
                                    (unsigned)Width, (unsigned)Trial);
                            return 1;
                        }
                        if (WasSolved) {
                            Solved++;
                        } else {
                            Rejected++;
                        }
                    }
                    if (Large) {
                        LargeSolved += Solved;
                        LargeRejected += Rejected;
                        continue;
                    }
                    if (Solved < Target ||
                        (Rejected < Target && NumberOfKeys >= 255)) {
                        fprintf(stderr,
                                "matrix: %s %s keys=%u width=%u saw %u "
                                "solved and %u rejected\n",
                                HashNames[HashIndex],
                                LayoutNames[LayoutIndex],
                                (unsigned)NumberOfKeys, (unsigned)Width,
                                (unsigned)Solved, (unsigned)Rejected);
                        return 1;
                    }
                }
            }
        }
    }
    if (!Quick) {
        printf("matrix: largest size saw %u solved and %u rejected\n",
               (unsigned)LargeSolved, (unsigned)LargeRejected);
        CHECK(LargeSolved >= 6);
        CHECK(LargeRejected >= 6);
    }
    return 0;
}

//
// Hard cases.  A pool of keys is hashed once for a small graph, and
// structures that a random key set would almost never contain are then
// assembled from it.
//

typedef struct _KEY_POOL {
    ULONG NumberOfKeys;
    ULONG NumberOfVertices;
    PULONG Keys;
    PULONG First;
    PULONG Second;
    PBYTE Used;
    PULONG Parents;
    PBYTE Visited;

    //
    // Keys incident to each vertex, as offsets into Incident.
    //

    PULONG Offsets;
    PULONG Incident;

    PULONG Chosen;
    ULONG NumberChosen;
} KEY_POOL, *PKEY_POOL;

static KEY_POOL Pool;

static
ULONG
PoolFind(
    _In_ ULONG Vertex
    )
{
    while (Pool.Parents[Vertex] != Vertex) {
        Pool.Parents[Vertex] = Pool.Parents[Pool.Parents[Vertex]];
        Vertex = Pool.Parents[Vertex];
    }
    return Vertex;
}

static
VOID
PoolReset(
    VOID
    )
{
    ULONG Index;

    for (Index = 0; Index < Pool.NumberOfVertices; Index++) {
        Pool.Parents[Index] = Index;
    }
    memset(Pool.Used, 0, Pool.NumberOfKeys);
    memset(Pool.Visited, 0, Pool.NumberOfVertices);
    Pool.NumberChosen = 0;
}

//
// Take a pool key if it joins two trees.
//

static
BOOLEAN
PoolTake(
    _In_ ULONG Index
    )
{
    const ULONG First = PoolFind(Pool.First[Index]);
    const ULONG Second = PoolFind(Pool.Second[Index]);

    if (First == Second || Pool.Used[Index]) {
        return FALSE;
    }
    Pool.Parents[First] = Second;
    Pool.Used[Index] = 1;
    Pool.Chosen[Pool.NumberChosen++] = Index;
    return TRUE;
}

static
INT
PoolBuild(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_ ULONG NumberOfKeys,
    _In_ ULONG Salt
    )
{
    ULONG Index;
    ULONG Vertex;
    ULONG Sum;
    ULONG Count;

    Pool.NumberOfKeys = NumberOfKeys;
    Pool.NumberOfVertices = Request->NumberOfVertices;

    memset(Pool.Offsets, 0,
           ((SIZE_T)Pool.NumberOfVertices + 1) * sizeof(ULONG));
    for (Index = 0; Index < NumberOfKeys; Index++) {
        Pool.Keys[Index] = MixKey(Index + Salt);
        CHECK(PhCuLink64HashKey(Request, Pool.Keys[Index],
                                &Pool.First[Index], &Pool.Second[Index]));
        CHECK(Pool.First[Index] < Pool.NumberOfVertices);
        CHECK(Pool.Second[Index] < Pool.NumberOfVertices);
        Pool.Offsets[Pool.First[Index]]++;
        Pool.Offsets[Pool.Second[Index]]++;
    }

    Sum = 0;
    for (Vertex = 0; Vertex <= Pool.NumberOfVertices; Vertex++) {
        Count = Vertex < Pool.NumberOfVertices ? Pool.Offsets[Vertex] : 0;
        Pool.Offsets[Vertex] = Sum;
        Sum += Count;
    }
    for (Index = 0; Index < NumberOfKeys; Index++) {
        Pool.Incident[Pool.Offsets[Pool.First[Index]]++] = Index;
        Pool.Incident[Pool.Offsets[Pool.Second[Index]]++] = Index;
    }
    for (Vertex = Pool.NumberOfVertices; Vertex > 0; Vertex--) {
        Pool.Offsets[Vertex] = Pool.Offsets[Vertex - 1];
    }
    Pool.Offsets[0] = 0;
    return 0;
}

//
// A spanning forest in pool order.
//

static
VOID
PoolChooseSpanning(
    VOID
    )
{
    ULONG Index;

    PoolReset();
    for (Index = 0; Index < Pool.NumberOfKeys &&
         Pool.NumberChosen + 1 < Pool.NumberOfVertices; Index++) {
        (void)PoolTake(Index);
    }
}

//
// A hub first: every key at the busiest vertex of the second endpoint's
// range, then a spanning forest around it.  The hub's keys all contend
// for the same tree.
//

static
VOID
PoolChooseHub(
    VOID
    )
{
    ULONG Index;
    ULONG Vertex;
    ULONG Hub = Pool.Second[0];
    ULONG Best = 0;
    ULONG Count;

    PoolReset();
    for (Index = 0; Index < 4096 && Index < Pool.NumberOfKeys; Index++) {
        Vertex = Pool.Second[Index];
        Count = Pool.Offsets[Vertex + 1] - Pool.Offsets[Vertex];
        if (Count > Best) {
            Best = Count;
            Hub = Vertex;
        }
    }
    for (Index = Pool.Offsets[Hub]; Index < Pool.Offsets[Hub + 1]; Index++) {
        (void)PoolTake(Pool.Incident[Index]);
    }
    for (Index = 0; Index < Pool.NumberOfKeys &&
         Pool.NumberChosen + 1 < Pool.NumberOfVertices; Index++) {
        (void)PoolTake(Index);
    }
}

//
// One long path: keep stepping to a vertex not yet visited.
//

static
VOID
PoolChoosePath(
    VOID
    )
{
    ULONG Current = Pool.First[0];
    ULONG Index;
    ULONG Key;
    ULONG Other;
    BOOLEAN Extended;

    PoolReset();
    Pool.Visited[Current] = 1;
    do {
        Extended = FALSE;
        for (Index = Pool.Offsets[Current];
             Index < Pool.Offsets[Current + 1]; Index++) {
            Key = Pool.Incident[Index];
            Other = Pool.First[Key] == Current ? Pool.Second[Key] :
                                                 Pool.First[Key];
            if (Pool.Visited[Other]) {
                continue;
            }
            if (PoolTake(Key)) {
                Pool.Visited[Other] = 1;
                Current = Other;
                Extended = TRUE;
                break;
            }
        }
    } while (Extended);
}

static
VOID
PoolShuffle(
    VOID
    )
{
    ULONG Index;
    ULONG Other;
    ULONG Swap;

    for (Index = Pool.NumberChosen; Index > 1; Index--) {
        Other = (ULONG)(NextRandom() % Index);
        Swap = Pool.Chosen[Index - 1];
        Pool.Chosen[Index - 1] = Pool.Chosen[Other];
        Pool.Chosen[Other] = Swap;
    }
}

//
// Find an unused key that would close a cycle among the chosen keys.
// MatchPair asks for one that duplicates a chosen key's two endpoints,
// and SelfLoop for one whose endpoints coincide.
//

static
_Success_(return != FALSE)
BOOLEAN
PoolFindExtra(
    _In_ BOOLEAN MatchPair,
    _In_ BOOLEAN SelfLoop,
    _Out_ PULONG Extra
    )
{
    ULONG Index;
    ULONG Inner;
    ULONG Key;
    ULONG Chosen;

    if (SelfLoop) {
        for (Index = 0; Index < Pool.NumberOfKeys; Index++) {
            if (Pool.First[Index] == Pool.Second[Index]) {
                *Extra = Index;
                return TRUE;
            }
        }
        return FALSE;
    }

    if (MatchPair) {
        for (Index = 0; Index < Pool.NumberChosen && Index < 64; Index++) {
            Chosen = Pool.Chosen[Index];
            for (Inner = Pool.Offsets[Pool.First[Chosen]];
                 Inner < Pool.Offsets[Pool.First[Chosen] + 1]; Inner++) {
                Key = Pool.Incident[Inner];
                if (!Pool.Used[Key] &&
                    Pool.First[Key] == Pool.First[Chosen] &&
                    Pool.Second[Key] == Pool.Second[Chosen]) {
                    *Extra = Key;
                    return TRUE;
                }
            }
        }
        return FALSE;
    }

    for (Index = 0; Index < Pool.NumberOfKeys; Index++) {
        if (!Pool.Used[Index] &&
            Pool.First[Index] != Pool.Second[Index] &&
            PoolFind(Pool.First[Index]) == PoolFind(Pool.Second[Index])) {
            *Extra = Index;
            return TRUE;
        }
    }
    return FALSE;
}

//
// Load the chosen keys, with one optional extra at Position, and run
// the device several times in different shapes.
//

static
INT
PoolRun(
    _Inout_ PPH_CU_LINK64_REQUEST Request,
    _In_ BOOLEAN HasExtra,
    _In_ ULONG Extra,
    _In_ ULONG Position,
    _In_ ULONG ExpectedAbort
    )
{
    const ULONG Repeats = Quick ? 2 : 6;
    PH_CU_LINK64_STATUS Status;
    HRESULT OracleResult;
    ULONG Count = 0;
    ULONG Index;
    ULONG Repeat;

    for (Index = 0; Index < Pool.NumberChosen; Index++) {
        if (HasExtra && Index == Position) {
            Buffers.Keys[Count++] = Pool.Keys[Extra];
        }
        Buffers.Keys[Count++] = Pool.Keys[Pool.Chosen[Index]];
    }
    if (HasExtra && Position >= Pool.NumberChosen) {
        Buffers.Keys[Count++] = Pool.Keys[Extra];
    }
    CHECK(Count > 0);

    SetNumberOfKeys(Request, Count);
    CHECK(!Upload(Buffers.DeviceKeys, Buffers.Keys,
                  (SIZE_T)Count * sizeof(ULONG)));

    OracleResult = RunOracle(Request);
    if (ExpectedAbort == PH_CU_LINK64_ABORT_NONE) {
        CHECK(OracleResult == S_OK);
    } else if (ExpectedAbort == PH_CU_LINK64_ABORT_SELF_LOOP) {
        CHECK(OracleResult == PH_E_GRAPH_VERTEX_COLLISION_FAILURE);
    } else {
        CHECK(OracleResult == PH_E_GRAPH_CYCLIC_FAILURE);
    }

    Request->Flags.AsULong = 0;
    Request->Flags.Verify = TRUE;
    for (Repeat = 0; Repeat < Repeats; Repeat++) {
        Request->Flags.Prestrip = (Repeat & 1);
        SetLaunchShape(Request, Repeat >> 1);
        CHECK(!RunDevice(Request, OracleResult, TRUE, &Status));

        //
        // The extra key is the only defect, so the reason is exact.
        //

        CHECK(Status.Abort == ExpectedAbort);
    }
    return 0;
}

static
INT
PoolRunStructure(
    _Inout_ PPH_CU_LINK64_REQUEST Request,
    _In_ const char *Name
    )
{
    const BOOLEAN Signed = Request->Layout == PH_CU_LINK64_LAYOUT_CLASSIC_POW2;
    ULONG Extra;
    ULONG Positions[3];
    ULONG Index;

    if (Pool.NumberChosen < 8) {
        fprintf(stderr, "hard: %s chose only %u keys\n", Name,
                (unsigned)Pool.NumberChosen);
        return 1;
    }

    Positions[0] = 0;
    Positions[1] = Pool.NumberChosen / 2;
    Positions[2] = Pool.NumberChosen;

    CHECK(!PoolRun(Request, FALSE, 0, 0, PH_CU_LINK64_ABORT_NONE));

    //
    // One key that closes a cycle, wherever it falls in the key order.
    //

    if (!PoolFindExtra(FALSE, FALSE, &Extra)) {
        fprintf(stderr, "hard: %s found no closing key\n", Name);
        return 1;
    }
    for (Index = 0; Index < ARRAYSIZE(Positions); Index++) {
        CHECK(!PoolRun(Request, TRUE, Extra, Positions[Index],
                       PH_CU_LINK64_ABORT_CYCLE));
    }

    //
    // Two keys on the same pair of vertices.  A large graph may have no
    // such pair in the pool.
    //

    if (PoolFindExtra(TRUE, FALSE, &Extra)) {
        CHECK(!PoolRun(Request, TRUE, Extra, Positions[1],
                       PH_CU_LINK64_ABORT_CYCLE));
    } else if (Pool.NumberOfVertices <= 4096) {
        fprintf(stderr, "hard: %s found no duplicate pair\n", Name);
        return 1;
    }

    //
    // A key whose endpoints coincide, which only a single space allows.
    //

    if (Signed) {
        if (!PoolFindExtra(FALSE, TRUE, &Extra)) {
            fprintf(stderr, "hard: %s found no self-loop\n", Name);
            return 1;
        }
        for (Index = 0; Index < ARRAYSIZE(Positions); Index++) {
            CHECK(!PoolRun(Request, TRUE, Extra, Positions[Index],
                           PH_CU_LINK64_ABORT_SELF_LOOP));
        }
    }
    return 0;
}

static
INT
TestHard(
    VOID
    )
{
    PH_CU_LINK64_REQUEST Request;
    ULONG HashIndex;
    ULONG LayoutIndex;
    ULONG Size;
    ULONG Width;
    ULONG PoolKeys;
    const char *Name = "";
    INT Failed;

    for (HashIndex = 0; HashIndex < HASH_COUNT; HashIndex++) {
        for (LayoutIndex = 0; LayoutIndex < LAYOUT_COUNT; LayoutIndex++) {
            for (Size = 0; Size < (Quick ? 1u : 2u); Size++) {
                for (Width = sizeof(USHORT); Width <= sizeof(ULONG);
                     Width += sizeof(USHORT)) {

                    //
                    // The large graph has more keys than 16 bits index.
                    //

                    if (Size == 1 && Width == sizeof(USHORT)) {
                        continue;
                    }

                    InitializeRequest(&Request, HashIds[HashIndex],
                                      Layouts[LayoutIndex], Width, 1);
                    if (Layouts[LayoutIndex] ==
                        PH_CU_LINK64_LAYOUT_FAST_RANGE) {
                        if (Size == 0) {
                            SetVertices(&Request, 1021, 1031);
                        } else {
                            SetVertices(&Request, 65521, 65551);
                        }
                    } else if (Layouts[LayoutIndex] ==
                               PH_CU_LINK64_LAYOUT_BIPARTITE_POW2) {
                        SetVertices(&Request, Size ? 65536 : 1024, 0);
                    } else {
                        SetVertices(&Request, Size ? 131072 : 2048, 0);
                    }
                    RandomizeSeeds(&Request);
                    PoolKeys = Size ? LARGE_POOL_KEYS : SMALL_POOL_KEYS;
                    CHECK(!PoolBuild(&Request, PoolKeys,
                                     0x00010001u + (HashIndex << 28) +
                                     (LayoutIndex << 24)));

                    Failed = 0;
                    if (!Failed) {
                        Name = "spanning";
                        PoolChooseSpanning();
                        Failed = PoolRunStructure(&Request, Name);
                    }
                    if (!Failed) {
                        Name = "hub";
                        PoolChooseHub();
                        Failed = PoolRunStructure(&Request, Name);
                    }
                    if (!Failed) {
                        Name = "path";
                        PoolChoosePath();
                        Failed = PoolRunStructure(&Request, Name);
                    }
                    if (!Failed) {
                        Name = "shuffled path";
                        PoolShuffle();
                        Failed = PoolRunStructure(&Request, Name);
                    }
                    if (Failed) {
                        fprintf(stderr,
                                "hard: %s %s %s vertices=%u width=%u\n",
                                Name, HashNames[HashIndex],
                                LayoutNames[LayoutIndex],
                                (unsigned)Request.NumberOfVertices,
                                (unsigned)Width);
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

//
// The screen must never choose seeds that a solve refuses.  With eight
// vertices to a bank, key 1 and MultiplyShiftRX seeds {1, 3, 0}, the
// endpoints are 1 and 3: inside the forest, while the zero shift lets
// other keys reach far past it.  A solve refuses those seeds whatever the
// keys are, so the screen must give that candidate a verdict of zero and
// go on to the next one.
//

static
INT
TestScreenSeedsFit(
    VOID
    )
{
    static const ULONG ScreenLayouts[] = {
        PH_CU_LINK64_LAYOUT_BIPARTITE_POW2,
        PH_CU_LINK64_LAYOUT_CLASSIC_POW2,
    };
    PH_CU_LINK64_REQUEST Request;
    PH_CU_LINK64_SCREEN Screen;
    PH_CU_LINK64_STATUS Status;
    PULONG Row;
    ULONG LayoutIndex;
    ULONG Candidates;
    ULONG Vertex1;
    ULONG Vertex2;

    Buffers.Keys[0] = 1;
    CHECK(!Upload(Buffers.DeviceKeys, Buffers.Keys, sizeof(ULONG)));

    for (LayoutIndex = 0; LayoutIndex < ARRAYSIZE(ScreenLayouts);
         LayoutIndex++) {
        InitializeRequest(&Request, PerfectHashHashMultiplyShiftRXFunctionId,
                          ScreenLayouts[LayoutIndex], sizeof(ULONG), 1);
        SetVertices(&Request, 8, 8);

        //
        // Candidate 0 does not fit.  Candidate 1 shifts down to the three
        // vertex bits, and a graph of one key is always acyclic.
        //

        memset(Buffers.SeedTable, 0,
               2 * PH_CU_LINK64_MAX_SEEDS * sizeof(ULONG));
        Row = Buffers.SeedTable;
        Row[0] = 1;
        Row[1] = 3;
        Row[2] = 0;
        Row += PH_CU_LINK64_MAX_SEEDS;
        Row[0] = 0x9e3779b1u;
        Row[1] = 0x3c6ef373u;
        Row[2] = 32u - Log2(Request.VertexMask + 1u);
        CHECK(!Upload(Buffers.DeviceSeedTable, Buffers.SeedTable,
                      2 * PH_CU_LINK64_MAX_SEEDS * sizeof(ULONG)));

        //
        // The endpoints of the first candidate really are in range, so
        // only the rule about the shift can refuse it.
        //

        memcpy(Request.Seeds, Buffers.SeedTable, sizeof(Request.Seeds));
        CHECK(PhCuLink64HashKey(&Request, 1, &Vertex1, &Vertex2));
        CHECK(Vertex1 < Request.NumberOfVertices);
        CHECK(Vertex2 < Request.NumberOfVertices);
        CHECK(Vertex1 != Vertex2);
        CHECK(PhCuLink64Solve(&Request, &Status) == E_INVALIDARG);
        CHECK(RunOracle(&Request) == E_INVALIDARG);

        memset(&Screen, 0, sizeof(Screen));
        Screen.SizeOfStruct = sizeof(Screen);
        Screen.HashFunctionId = Request.HashFunctionId;
        Screen.Layout = Request.Layout;
        Screen.NumberOfKeys = 1;
        Screen.NumberOfVertices = Request.NumberOfVertices;
        Screen.Bank1Vertices = Request.Bank1Vertices;
        Screen.VertexMask = Request.VertexMask;
        Screen.Keys = Buffers.DeviceKeys;
        Screen.SeedTable = Buffers.DeviceSeedTable;
        Screen.Verdicts = Buffers.DeviceVerdicts;
        Screen.Status = Buffers.DeviceStatus;

        //
        // Alone, the candidate that does not fit leaves no winner.  With
        // the second candidate beside it, the second one wins.
        //

        for (Candidates = 1; Candidates <= 2; Candidates++) {
            Screen.NumberOfCandidates = Candidates;
            CUDA_CHECK(cudaMemset(Buffers.DeviceVerdicts, 0xff,
                                  2 * sizeof(ULONG)));
            CHECK(PhCuLink64Screen(&Screen, &Status) ==
                  (Candidates == 1 ? PH_E_GRAPH_CYCLIC_FAILURE : S_OK));
            CHECK(Status.Winner == (Candidates == 1 ?
                                    PH_CU_LINK64_SCREEN_NO_WINNER : 1u));
            CUDA_CHECK(cudaMemcpy(Buffers.AssignedCopy,
                                  Buffers.DeviceVerdicts,
                                  Candidates * sizeof(ULONG),
                                  cudaMemcpyDeviceToHost));
            CHECK(Buffers.AssignedCopy[0] == 0);
            if (Candidates == 2) {
                CHECK(Buffers.AssignedCopy[1] == 1);
            }
        }

        //
        // The winner solves.
        //

        memcpy(Request.Seeds, &Buffers.SeedTable[PH_CU_LINK64_MAX_SEEDS],
               sizeof(Request.Seeds));
        Request.Flags.Verify = TRUE;
        CHECK(RunOracle(&Request) == S_OK);
        CHECK(!RunDevice(&Request, S_OK, TRUE, NULL));
    }
    printf("screen: seeds that do not fit the layout lose on both "
           "power-of-two layouts\n");
    return 0;
}

//
// The screen: one block per candidate.  Compare every verdict with the
// oracle, then solve the winner.
//

static
INT
TestScreen(
    VOID
    )
{
    static const ULONG Counts[] = { 16, 17, 1000, 4096, 12000, 24000 };
    static const ULONG ThreadCounts[] = { 0, 64, 1024 };
    const ULONG MaximumVertices = PhCuLink64ScreenMaximumVertices();
    const ULONG Candidates = Quick ? 24 : MAXIMUM_CANDIDATES;
    PH_CU_LINK64_REQUEST Request;
    PH_CU_LINK64_SCREEN Screen;
    PH_CU_LINK64_STATUS Status;
    HRESULT Result;
    HRESULT OracleResult;
    ULONG HashIndex;
    ULONG LayoutIndex;
    ULONG CountIndex;
    ULONG ThreadIndex;
    ULONG Candidate;
    ULONG Index;
    ULONG NumberOfKeys;
    ULONG Winner;
    ULONG Screened = 0;
    ULONG Declined = 0;

    if (!MaximumVertices) {
        printf("screen: skipped, no shared memory\n");
        return 0;
    }

    for (HashIndex = 0; HashIndex < HASH_COUNT; HashIndex++) {
        for (LayoutIndex = 0; LayoutIndex < LAYOUT_COUNT; LayoutIndex++) {
            for (CountIndex = 0; CountIndex < ARRAYSIZE(Counts);
                 CountIndex++) {

                NumberOfKeys = Counts[CountIndex];
                if (Quick && NumberOfKeys > 4096) {
                    continue;
                }
                for (Index = 0; Index < NumberOfKeys; Index++) {
                    Buffers.Keys[Index] = MixKey(Index + 0x5eed0000u +
                                                 (HashIndex << 20));
                }
                CHECK(!Upload(Buffers.DeviceKeys, Buffers.Keys,
                              (SIZE_T)NumberOfKeys * sizeof(ULONG)));

                InitializeRequest(&Request, HashIds[HashIndex],
                                  Layouts[LayoutIndex], sizeof(ULONG),
                                  NumberOfKeys);

                memset(&Screen, 0, sizeof(Screen));
                Screen.SizeOfStruct = sizeof(Screen);
                Screen.HashFunctionId = Request.HashFunctionId;
                Screen.Layout = Request.Layout;
                Screen.NumberOfKeys = NumberOfKeys;
                Screen.NumberOfVertices = Request.NumberOfVertices;
                Screen.Bank1Vertices = Request.Bank1Vertices;
                Screen.VertexMask = Request.VertexMask;
                Screen.NumberOfCandidates = Candidates;
                Screen.Keys = Buffers.DeviceKeys;
                Screen.SeedTable = Buffers.DeviceSeedTable;
                Screen.Verdicts = Buffers.DeviceVerdicts;
                Screen.Status = Buffers.DeviceStatus;

                if (Request.NumberOfVertices > MaximumVertices) {
                    CHECK(PhCuLink64Screen(&Screen, &Status) ==
                          PH_E_NOT_IMPLEMENTED);
                    Declined++;
                    continue;
                }

                //
                // Record the oracle's verdict for each candidate.
                //

                Winner = PH_CU_LINK64_SCREEN_NO_WINNER;
                for (Candidate = 0; Candidate < Candidates; Candidate++) {
                    RandomizeSeeds(&Request);

                    //
                    // One candidate whose final shift reaches past the
                    // forest.  Both sides must refuse it.
                    //

                    if (Candidate == 1 && Request.Layout !=
                        PH_CU_LINK64_LAYOUT_FAST_RANGE) {
                        Request.Seeds[2] &= ~0xffu;
                    }
                    memcpy(&Buffers.SeedTable[Candidate *
                                              PH_CU_LINK64_MAX_SEEDS],
                           Request.Seeds, sizeof(Request.Seeds));
                    OracleResult = RunOracle(&Request);
                    Buffers.Verdicts[Candidate] = SUCCEEDED(OracleResult);
                    if (SUCCEEDED(OracleResult) &&
                        Winner == PH_CU_LINK64_SCREEN_NO_WINNER) {
                        Winner = Candidate;
                    }
                }
                CHECK(!Upload(Buffers.DeviceSeedTable, Buffers.SeedTable,
                              (SIZE_T)Candidates * PH_CU_LINK64_MAX_SEEDS *
                              sizeof(ULONG)));

                for (ThreadIndex = 0; ThreadIndex < ARRAYSIZE(ThreadCounts);
                     ThreadIndex++) {
                    Screen.ThreadsPerBlock = ThreadCounts[ThreadIndex];
                    CUDA_CHECK(cudaMemset(Buffers.DeviceVerdicts, 0xff,
                                          (SIZE_T)Candidates *
                                          sizeof(ULONG)));
                    Result = PhCuLink64Screen(&Screen, &Status);
                    CHECK(Result == (Winner ==
                                     PH_CU_LINK64_SCREEN_NO_WINNER ?
                                     PH_E_GRAPH_CYCLIC_FAILURE : S_OK));
                    CHECK(Status.Winner == Winner);
                    CUDA_CHECK(cudaMemcpy(Buffers.AssignedCopy,
                                          Buffers.DeviceVerdicts,
                                          (SIZE_T)Candidates * sizeof(ULONG),
                                          cudaMemcpyDeviceToHost));
                    for (Candidate = 0; Candidate < Candidates;
                         Candidate++) {
                        if (Buffers.AssignedCopy[Candidate] !=
                            Buffers.Verdicts[Candidate]) {
                            fprintf(stderr,
                                    "screen: %s %s keys=%u candidate=%u "
                                    "device=%u oracle=%u\n",
                                    HashNames[HashIndex],
                                    LayoutNames[LayoutIndex],
                                    (unsigned)NumberOfKeys,
                                    (unsigned)Candidate,
                                    (unsigned)Buffers.AssignedCopy[Candidate],
                                    (unsigned)Buffers.Verdicts[Candidate]);
                            return 1;
                        }
                    }
                    Screened++;
                }

                //
                // Solve the winner in global memory.
                //

                if (Winner != PH_CU_LINK64_SCREEN_NO_WINNER) {
                    memcpy(Request.Seeds,
                           &Buffers.SeedTable[Winner *
                                              PH_CU_LINK64_MAX_SEEDS],
                           sizeof(Request.Seeds));
                    OracleResult = RunOracle(&Request);
                    CHECK(OracleResult == S_OK);
                    Request.Flags.Verify = TRUE;
                    CHECK(!RunDevice(&Request, OracleResult, TRUE, NULL));
                }
            }
        }
    }
    printf("screen: %u launches matched the oracle, %u shapes declined "
           "(limit %u vertices)\n",
           (unsigned)Screened, (unsigned)Declined,
           (unsigned)MaximumVertices);
    CHECK(Screened > 0);
    return TestScreenSeedsFit();
}

//
// Two solves at once with different seeds, each on a stream confined to
// its own share of the device.
//

static
INT
TestPartition(
    _In_ INT Device
    )
{
    const ULONG NumberOfKeys = Quick ? 31000 : 250000;
    const ULONG Rounds = Quick ? 3 : 12;
    PH_CU_PARTITION_SET Set;
    PH_CU_PARTITION_CREATE_FLAGS Flags = { 0 };
    PCPH_CU_LOCALITY_INTERFACE Api;
    PH_CU_LARGE_ALLOCATION Storage[2] = { 0 };
    PH_CU_LOCALITY_INFO Info;
    const SIZE_T KeyBytes = (SIZE_T)NumberOfKeys * sizeof(ULONG);
    const SIZE_T LinkBytes = (SIZE_T)MAXIMUM_VERTICES * sizeof(ULONGLONG);
    const SIZE_T TableBytes = (SIZE_T)MAXIMUM_VERTICES * sizeof(ULONG);
    const SIZE_T Bytes = sizeof(PH_CU_LINK64_STATUS) + LinkBytes +
                         TableBytes + KeyBytes;
    PH_CU_LINK64_REQUEST Requests[2];
    PH_CU_LINK64_STATUS Status;
    HRESULT Results[2];
    HRESULT OracleResult;
    HRESULT Result;
    SIZE_T AssignedBytes;
    ULONG Index;
    ULONG Round;
    ULONG Lane;
    ULONG Solved = 0;
    ULONG Total = 0;

    CHECK(PhCuLocalityQuery(Device, &Info) == S_OK);

    Flags.Unused = 1;
    CHECK(!IsValidPhCuPartitionCreateFlags(&Flags));
    Api = PhCuLocalityGetInterfaceV2(sizeof(*Api));
    CHECK(Api != NULL);
    CHECK(Api->PartitionCreate(Device, 2, &Flags, &Set) == E_INVALIDARG);
    CHECK(PhCuPartitionCreate(Device, 2, &Flags, &Set) == E_INVALIDARG);
    CHECK(Set.NumberOfPartitions == 0);
    Flags.Unused = 0;

    //
    // Without the force flag a single-domain device declines.
    //

    Result = PhCuPartitionCreate(Device, 0, NULL, &Set);
    if (Info.LocalityDomainCount < 2) {
        CHECK(Result == PH_E_NOT_IMPLEMENTED);
    } else if (SUCCEEDED(Result)) {
        CHECK(Set.NumberOfPartitions == Info.LocalityDomainCount);
        PhCuPartitionDestroy(&Set);
    }

    Flags.Force = TRUE;
    CHECK(IsValidPhCuPartitionCreateFlags(&Flags));
    Result = PhCuPartitionCreate(Device, 2, &Flags, &Set);
    if (Result == PH_E_NOT_IMPLEMENTED) {
        printf("partition: skipped, the driver cannot divide this device\n");
        return 0;
    }
    CHECK(Result == S_OK);
    CHECK(Set.NumberOfPartitions == 2);
    CHECK(PhCuPartitionAllocate(&Set, 2, Bytes, Storage) == E_INVALIDARG);
    for (Lane = 0; Lane < 2; Lane++) {
        CHECK(Set.Partitions[Lane].Stream != NULL);
        CHECK(Set.Partitions[Lane].MultiprocessorCount > 0);
        Total += Set.Partitions[Lane].MultiprocessorCount;
    }
    CHECK(Total <= Info.MultiprocessorCount);
    printf("partition: %u + %u of %u multiprocessors, by %s\n",
           (unsigned)Set.Partitions[0].MultiprocessorCount,
           (unsigned)Set.Partitions[1].MultiprocessorCount,
           (unsigned)Info.MultiprocessorCount,
           Set.SplitByLocalityDomain ? "locality domain" : "count");

    for (Index = 0; Index < NumberOfKeys; Index++) {
        Buffers.Keys[Index] = MixKey(Index + 0x0badc0deu);
    }
    if (Set.SplitByLocalityDomain) {
        for (Lane = 0; Lane < 2; Lane++) {
            PBYTE Base;

            CHECK(PhCuPartitionAllocate(&Set, Lane, Bytes,
                                         &Storage[Lane]) == S_OK);
            CHECK(Storage[Lane].UsesVirtualMemoryManagement);
            CHECK(Storage[Lane].LocalityDomainId ==
                  Set.Partitions[Lane].LocalityDomainId);
            Base = (PBYTE)(ULONG_PTR)Storage[Lane].Address;
            CHECK(!Upload(Base + Bytes - KeyBytes, Buffers.Keys, KeyBytes));
        }
    } else {
        CHECK(PhCuPartitionAllocate(&Set, 0, Bytes, Storage) ==
              PH_E_NOT_IMPLEMENTED);
        CHECK(Storage[0].Address == 0);
        CHECK(!Upload(Buffers.DeviceKeys, Buffers.Keys, KeyBytes));
    }

    for (Round = 0; Round < Rounds; Round++) {
        for (Lane = 0; Lane < 2; Lane++) {
            InitializeRequest(&Requests[Lane],
                              HashIds[(Round + Lane) % HASH_COUNT],
                              Layouts[Round % LAYOUT_COUNT], sizeof(ULONG),
                              NumberOfKeys);
            RandomizeSeeds(&Requests[Lane]);
            Requests[Lane].Flags.Verify = TRUE;
            Requests[Lane].Stream = Set.Partitions[Lane].Stream;
            Requests[Lane].MultiprocessorCount =
                Set.Partitions[Lane].MultiprocessorCount;
            if (Set.SplitByLocalityDomain) {
                PBYTE Base = (PBYTE)(ULONG_PTR)Storage[Lane].Address;

                Requests[Lane].Status = (PPH_CU_LINK64_STATUS)Base;
                Base += sizeof(PH_CU_LINK64_STATUS);
                Requests[Lane].Link = (PULONGLONG)Base;
                Base += LinkBytes;
                Requests[Lane].Assigned = Base;
                Requests[Lane].Keys = (PULONG)(Base + TableBytes);
            } else if (Lane == 1) {
                Requests[1].Link = Buffers.DeviceLink2;
                Requests[1].Assigned = Buffers.DeviceAssigned2;
                Requests[1].Status = Buffers.DeviceStatus2;
            }
        }

        //
        // Queue both before waiting for either.
        //

        CHECK(PhCuLink64Submit(&Requests[0]) == S_OK);
        CHECK(PhCuLink64Submit(&Requests[1]) == S_OK);
        Results[0] = PhCuLink64Collect(&Requests[0], &Status);
        CHECK(Status.VerifyFailures == 0);
        Results[1] = PhCuLink64Collect(&Requests[1], &Status);
        CHECK(Status.VerifyFailures == 0);

        for (Lane = 0; Lane < 2; Lane++) {
            OracleResult = RunOracle(&Requests[Lane]);
            CHECK(SUCCEEDED(OracleResult) == SUCCEEDED(Results[Lane]));
            if (FAILED(OracleResult)) {
                continue;
            }
            Solved++;
            AssignedBytes = (SIZE_T)Requests[Lane].NumberOfVertices *
                            sizeof(ULONG);
            CUDA_CHECK(cudaMemcpy(Buffers.AssignedCopy,
                                  Requests[Lane].Assigned, AssignedBytes,
                                  cudaMemcpyDeviceToHost));
            CHECK(memcmp(Buffers.AssignedCopy, Buffers.OracleAssigned,
                         AssignedBytes) == 0);
            CHECK(!CheckBijection(&Requests[Lane], Buffers.AssignedCopy));
        }
    }
    printf("partition: %u of %u concurrent solves were acyclic and matched "
           "the oracle\n", (unsigned)Solved, (unsigned)(Rounds * 2));
    CHECK(Solved > 0);

    CHECK(PhCuLargeFree(&Storage[0]) == S_OK);
    CHECK(PhCuLargeFree(&Storage[1]) == S_OK);
    PhCuPartitionDestroy(&Set);
    CHECK(Set.NumberOfPartitions == 0);
    return 0;
}

//
// Large allocations and the persisting cache window.
//

static
INT
TestMemory(
    _In_ INT Device
    )
{
    const ULONG NumberOfKeys = Quick ? 31000 : 250000;
    PH_CU_LOCALITY_INFO Info;
    PH_CU_LARGE_ALLOCATION Large;
    PH_CU_LARGE_ALLOCATION Small;
    PH_CU_LARGE_ALLOCATION Placed;
    PH_CU_LINK64_REQUEST Request;
    HRESULT OracleResult;
    HRESULT Result;
    cudaStream_t Stream;
    ULONGLONG Bytes;
    ULONGLONG SavedLimit = 0;
    size_t LimitBefore = 0;
    size_t LimitDuring = 0;
    size_t LimitAfter = 0;
    ULONG Index;
    ULONG Trial;
    ULONG Solved = 0;

    CHECK(PhCuLocalityQuery(Device, &Info) == S_OK);

    for (Index = 0; Index < NumberOfKeys; Index++) {
        Buffers.Keys[Index] = MixKey(Index + 0x00c0ffeeu);
    }
    CHECK(!Upload(Buffers.DeviceKeys, Buffers.Keys,
                  (SIZE_T)NumberOfKeys * sizeof(ULONG)));
    InitializeRequest(&Request, HashIds[5], PH_CU_LINK64_LAYOUT_FAST_RANGE,
                      sizeof(ULONG), NumberOfKeys);

    //
    // A request below the threshold uses the ordinary allocator.
    //

    CHECK(PhCuLargeAllocate(Device, 1u << 20, PH_CU_NO_LOCALITY_DOMAIN,
                            &Small) == S_OK);
    CHECK(Small.Address != 0);
    CHECK(!Small.UsesVirtualMemoryManagement);
    CHECK(PhCuLargeFree(&Small) == S_OK);
    CHECK(Small.Address == 0);

    Bytes = (ULONGLONG)Request.NumberOfVertices * sizeof(ULONGLONG);
    if (Bytes < PH_CU_LARGE_ALLOCATION_THRESHOLD) {
        Bytes = PH_CU_LARGE_ALLOCATION_THRESHOLD;
    }
    Bytes += 12345;
    CHECK(PhCuLargeAllocate(Device, Bytes, PH_CU_NO_LOCALITY_DOMAIN,
                            &Large) == S_OK);
    CHECK(Large.Address != 0);
    CHECK(Large.Size >= Bytes);
    CHECK(Large.LocalityDomainId == PH_CU_NO_LOCALITY_DOMAIN);
    CHECK(Large.UsesVirtualMemoryManagement ==
          Info.VirtualAddressManagementSupported);
    if (Large.UsesVirtualMemoryManagement) {
        CHECK(Large.Granularity >= (2u << 20));
        CHECK(Large.Size % Large.Granularity == 0);
        CHECK(Large.Address % Large.Granularity == 0);
    }
    printf("memory: %llu bytes mapped as %llu at granularity %llu, %s\n",
           (unsigned long long)Bytes, (unsigned long long)Large.Size,
           (unsigned long long)Large.Granularity,
           Large.UsesVirtualMemoryManagement ?
           "virtual memory management" : "ordinary allocator");

    //
    // Naming a locality domain must still succeed on a device that has
    // only one, by falling back to an unplaced mapping.
    //

    CHECK(PhCuLargeAllocate(Device, PH_CU_LARGE_ALLOCATION_THRESHOLD, 0,
                            &Placed) == S_OK);
    CHECK(Placed.Address != 0);

    //
    // The allocation reports the placement it obtained, which is the
    // requested domain only on a device that reports more than one.
    //

    CHECK(Placed.LocalityDomainId == 0 ||
          Placed.LocalityDomainId == PH_CU_NO_LOCALITY_DOMAIN);
    if (!Info.LocalityDomainsReported || Info.LocalityDomainCount < 2) {
        CHECK(Placed.LocalityDomainId == PH_CU_NO_LOCALITY_DOMAIN);
    }
    CUDA_CHECK(cudaMemset((PVOID)(ULONG_PTR)Placed.Address, 0x5a,
                          (SIZE_T)Placed.Size));

    //
    // The fill may still be running.  Freeing must wait for it.
    //

    CHECK(PhCuLargeFree(&Placed) == S_OK);
    CUDA_CHECK(cudaDeviceSynchronize());

    //
    // Solve with the forest in the large mapping and a persisting window
    // over its bank A half.
    //

    CUDA_CHECK(cudaStreamCreateWithFlags(&Stream, cudaStreamNonBlocking));
    Request.Link = (PULONGLONG)(ULONG_PTR)Large.Address;
    Request.Stream = Stream;
    if (Info.MaximumPersistingL2CacheSizeInBytes) {
        CUDA_CHECK(cudaDeviceGetLimit(&LimitBefore,
                                      cudaLimitPersistingL2CacheSize));
    }
    CHECK(PhCuStreamSetPersistingWindow(&Info, Stream, Request.Link, 1,
                                        NULL) == E_POINTER);
    Result = PhCuStreamSetPersistingWindow(
        &Info, Stream, Request.Link,
        (ULONGLONG)Request.Bank1Vertices * sizeof(ULONGLONG), &SavedLimit);
    CHECK(Result == S_OK || Result == PH_E_NOT_IMPLEMENTED);
    printf("memory: persisting window %s (device maximum %u bytes)\n",
           Result == S_OK ? "set" : "not available",
           (unsigned)Info.MaximumPersistingL2CacheSizeInBytes);
    CHECK((Result == S_OK) ==
          (Info.MaximumPersistingL2CacheSizeInBytes != 0));

    //
    // The window raises the context's persisting limit and reports the
    // limit it replaced, which clearing the window must put back.
    //

    if (Result == S_OK) {
        CUDA_CHECK(cudaDeviceGetLimit(&LimitDuring,
                                      cudaLimitPersistingL2CacheSize));
        CHECK(LimitDuring > 0);
        CHECK(SavedLimit == LimitBefore);
    }

    for (Trial = 0; Trial < 24; Trial++) {
        RandomizeSeeds(&Request);
        OracleResult = RunOracle(&Request);
        Request.Flags.Verify = TRUE;
        CHECK(!RunDevice(&Request, OracleResult, TRUE, NULL));
        if (SUCCEEDED(OracleResult)) {
            Solved++;
        }
    }
    CHECK(Solved > 0);

    Result = PhCuStreamSetPersistingWindow(&Info, Stream, NULL, 0,
                                           &SavedLimit);
    CHECK(Result == S_OK || Result == PH_E_NOT_IMPLEMENTED);
    if (Result == S_OK) {
        CUDA_CHECK(cudaDeviceGetLimit(&LimitAfter,
                                      cudaLimitPersistingL2CacheSize));
        CHECK(LimitAfter == LimitBefore);
    }
    if (Result == S_OK && Info.MaximumAccessPolicyWindowSizeInBytes >=
                          (8u << 20)) {
        PH_CU_LOCALITY_INFO Synthetic = Info;
        cudaStreamAttrValue Attribute;

        //
        // Exercise the multi-domain policy on a single-domain device.
        // Inspect the actual stream attribute and the restored limit.
        //

        Synthetic.LocalityDomainCount = 2;
        Synthetic.L2CacheSizeInBytes = 8u << 20;
        CHECK(PhCuStreamSetPersistingWindow(&Synthetic, Stream, Request.Link,
                                            8u << 20, &SavedLimit) == S_OK);
        CUDA_CHECK(cudaStreamGetAttribute(
            Stream, cudaStreamAttributeAccessPolicyWindow, &Attribute));
        CHECK(Attribute.accessPolicyWindow.num_bytes == (4u << 20));
        CUDA_CHECK(cudaDeviceGetLimit(&LimitDuring,
                                      cudaLimitPersistingL2CacheSize));
        CHECK(LimitDuring <= (4u << 20));
        CHECK(PhCuStreamSetPersistingWindow(&Synthetic, Stream, NULL, 0,
                                            &SavedLimit) == S_OK);
        CUDA_CHECK(cudaDeviceGetLimit(&LimitAfter,
                                      cudaLimitPersistingL2CacheSize));
        CHECK(LimitAfter == LimitBefore);
    }
    CUDA_CHECK(cudaStreamSynchronize(Stream));
    CUDA_CHECK(cudaStreamDestroy(Stream));
    CHECK(PhCuLargeFree(&Large) == S_OK);
    CHECK(Large.Address == 0);
    return 0;
}

//
// Topology, thread binding and staging memory.
//

static
INT
TestHost(
    _In_ INT Device
    )
{
    const ULONGLONG Bytes = 9u << 20;
    PH_CU_LOCALITY_INFO Info;
    PH_CU_LOCALITY_INFO Bad;
    PH_CU_HOST_ALLOC_FLAGS Flags = { 0 };
    PCPH_CU_LOCALITY_INTERFACE Api;
    HRESULT Result;
    PBYTE Address = NULL;
    ULONGLONG Index;
    INT Attribute = 0;
#ifdef __linux__
    cpu_set_t Before;
    cpu_set_t After;
    INT Cpu;
#endif

    CHECK(PhCuLocalityGetInterfaceV2(0) == NULL);
    Api = PhCuLocalityGetInterfaceV2(sizeof(PH_CU_LOCALITY_INTERFACE));
    CHECK(Api != NULL);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCuLocalityQuery(Device, NULL) == E_POINTER);
    CHECK(FAILED(PhCuLocalityQuery(4096, &Bad)));
    CHECK(PhCuLocalityQuery(Device, &Info) == S_OK);
    CHECK(Info.SizeOfStruct == sizeof(Info));

    CHECK(PhCuLocalityAllocateHost(&Info, Bytes, NULL,
                                   (PVOID *)&Address) == S_OK);
    CHECK(Address != NULL);
    Api->FreeHost(Address, Bytes);
    Flags.Unused = 1;
    CHECK(!IsValidPhCuHostAllocFlags(&Flags));
    CHECK(Api->AllocateHost(&Info, Bytes, &Flags,
                            (PVOID *)&Address) == E_INVALIDARG);
    CHECK(Address == NULL);
    Flags.Unused = 0;

    Bad = Info;
    Bad.IsCoherentHost = TRUE;
    CHECK(!PhCuLocalityUseHost(&Bad, 0));
    CHECK(PhCuLocalityUseHost(&Bad, 16384));
    CHECK(!PhCuLocalityUseHost(&Bad, 16385));
    Bad.IsCoherentHost = FALSE;
    CHECK(!PhCuLocalityUseHost(&Bad, 1));

    //
    // A caller-supplied node that backs device memory is never eligible.
    //

    Bad.HostNumaNode = 0;
    Bad.DeviceNumaNode = 0;
    Flags.Bind = TRUE;
    CHECK(PhCuLocalityAllocateHost(&Bad, Bytes, &Flags,
                                   (PVOID *)&Address) == S_FALSE);
    CHECK(Address != NULL);
    PhCuLocalityFreeHost(Address, Bytes);

    CUDA_CHECK(cudaDeviceGetAttribute(&Attribute,
                                      cudaDevAttrMultiProcessorCount,
                                      Device));
    CHECK(Info.MultiprocessorCount == (ULONG)Attribute);
    CUDA_CHECK(cudaDeviceGetAttribute(&Attribute,
                                      cudaDevAttrComputeCapabilityMajor,
                                      Device));
    CHECK(Info.ComputeCapabilityMajor == (ULONG)Attribute);
    CHECK(Info.LocalityDomainCount >= 1);
    CHECK(Info.LocalityDomainMultiprocessorCount >= 1);
    CHECK(Info.LocalityDomainMultiprocessorCount <=
          Info.MultiprocessorCount);
    CHECK(Info.L2CacheSizeInBytes > 0);
    CHECK(Info.HostPageSize >= 4096);
    CHECK(Info.NumberOfBindableCpus <= Info.NumberOfAllowedCpus);
    CHECK(Info.NumberOfBindableCpus <= Info.NumberOfLocalCpus ||
          Info.NumberOfLocalCpus == 0);
    CHECK(Info.IsCoherentHost ==
          (Info.HostNativeAtomicSupported &&
           Info.PageableMemoryAccess &&
           Info.PageableMemoryAccessUsesHostPageTables));

    printf("host: compute capability %u.%u, %u multiprocessors, "
           "%u locality domain(s) of %u (%s), L2 %u bytes\n",
           (unsigned)Info.ComputeCapabilityMajor,
           (unsigned)Info.ComputeCapabilityMinor,
           (unsigned)Info.MultiprocessorCount,
           (unsigned)Info.LocalityDomainCount,
           (unsigned)Info.LocalityDomainMultiprocessorCount,
           Info.LocalityDomainsReported ? "reported" : "inferred",
           (unsigned)Info.L2CacheSizeInBytes);
    printf("host: pci %04x:%02x:%02x, numa node %d, device node %d, "
           "cpus local %u allowed %u bindable %u, coherent %u\n",
           (unsigned)Info.PciDomain, (unsigned)Info.PciBus,
           (unsigned)Info.PciDevice, (int)Info.HostNumaNode,
           (int)Info.DeviceNumaNode, (unsigned)Info.NumberOfLocalCpus,
           (unsigned)Info.NumberOfAllowedCpus,
           (unsigned)Info.NumberOfBindableCpus,
           (unsigned)Info.IsCoherentHost);

#ifdef __linux__

    //
    // Binding may narrow the thread's CPUs and must never add one.
    //

    CHECK(Info.NumberOfAllowedCpus > 0);
    CHECK(sched_getaffinity(0, sizeof(Before), &Before) == 0);
    Result = PhCuLocalityBindThread(&Info);
    CHECK(Result == S_OK || Result == S_FALSE);
    if (Info.NumberOfBindableCpus == 0) {
        CHECK(Result == S_FALSE);
    }
    CHECK(sched_getaffinity(0, sizeof(After), &After) == 0);
    CHECK(CPU_COUNT(&After) > 0);
    for (Cpu = 0; Cpu < CPU_SETSIZE; Cpu++) {
        if (CPU_ISSET(Cpu, &After)) {
            CHECK(CPU_ISSET(Cpu, &Before));
        }
    }
    if (Result == S_OK) {
        CHECK((ULONG)CPU_COUNT(&After) == Info.NumberOfBindableCpus);
    } else {
        CHECK(CPU_EQUAL(&Before, &After));
    }
    CHECK(sched_setaffinity(0, sizeof(Before), &Before) == 0);
#else
    Result = PhCuLocalityBindThread(&Info);
    CHECK(Result == S_OK || Result == S_FALSE);
#endif

    //
    // Request local staging memory, huge pages and prefaulting.
    //

    Flags.HugePages = TRUE;
    Flags.Prefault = TRUE;
    CHECK(IsValidPhCuHostAllocFlags(&Flags));
    Result = PhCuLocalityAllocateHost(&Info, Bytes, &Flags,
                                      (PVOID *)&Address);

    //
    // S_FALSE reports memory allocated without a node preference.
    //

    CHECK(Result == S_OK || Result == S_FALSE);
    if (Info.HostNumaNode < 0) {
        CHECK(Result == S_FALSE);
    }
    CHECK(Address != NULL);
    CHECK(((ULONG_PTR)Address & (Info.HostPageSize - 1)) == 0);
    for (Index = 0; Index < Bytes; Index += 4093) {
        Address[Index] = (BYTE)Index;
    }
    for (Index = 0; Index < Bytes; Index += 4093) {
        CHECK(Address[Index] == (BYTE)Index);
    }
    PhCuLocalityFreeHost(Address, Bytes);
    PhCuLocalityFreeHost(NULL, 0);

    CHECK(PhCuLocalityAllocateHost(&Info, 0, NULL, (PVOID *)&Address) ==
          E_INVALIDARG);
    CHECK(Address == NULL);
    CHECK(PhCuLocalityAllocateHost(&Info, Bytes, NULL, NULL) == E_POINTER);

    //
    // Without Bind the node preference is irrelevant.
    //

    Flags.Bind = FALSE;
    Flags.HugePages = FALSE;
    CHECK(PhCuLocalityAllocateHost(&Info, Bytes, &Flags,
                                   (PVOID *)&Address) == S_OK);
    CHECK(Address != NULL);
    PhCuLocalityFreeHost(Address, Bytes);
    return 0;
}

//
// Keys and results in memory that both the host and the device address,
// so nothing is staged or copied back.  On a system where the device
// shares the host page tables this is ordinary host memory.  Elsewhere
// unified memory stands in for it.
//

static
INT
TestUnified(
    _In_ INT Device
    )
{
    static const ULONG Counts[] = {
        300,
        PH_CU_LINK64_HOST_SOLVE_MAXIMUM_KEYS,
        PH_CU_LINK64_HOST_SOLVE_MAXIMUM_KEYS + 1,
        50000
    };
    PH_CU_LOCALITY_INFO Info;
    PH_CU_LINK64_REQUEST Request;
    PH_CU_LINK64_STATUS Status;
    HRESULT OracleResult;
    HRESULT Result;
    PULONG Keys = NULL;
    PULONG Assigned = NULL;
    PULONGLONG Link = NULL;
    SIZE_T KeyBytes = (SIZE_T)50000 * sizeof(ULONG);
    SIZE_T AssignedBytes = (SIZE_T)131072 * sizeof(ULONG);
    SIZE_T LinkBytes = (SIZE_T)131072 * sizeof(ULONGLONG);
    const SIZE_T BusyBytes = (SIZE_T)MAXIMUM_VERTICES * sizeof(ULONGLONG);
    SIZE_T CountBytes;
    cudaStream_t Stream;
    ULONG CountIndex;
    ULONG Trial;
    ULONG Index;
    ULONG Solved = 0;
    ULONG HostSolved = 0;
    BOOLEAN Coherent;
    PH_CU_HOST_ALLOC_FLAGS Flags = { 0 };

    CHECK(PhCuLocalityQuery(Device, &Info) == S_OK);
    Coherent = Info.IsCoherentHost;
    CUDA_CHECK(cudaStreamCreateWithFlags(&Stream, cudaStreamNonBlocking));

    if (Coherent) {
        Flags.Prefault = TRUE;
        Flags.Bind = TRUE;
        CHECK(SUCCEEDED(PhCuLocalityAllocateHost(
                  &Info, KeyBytes, &Flags,
                  (PVOID *)&Keys)));
        CHECK(SUCCEEDED(PhCuLocalityAllocateHost(
                  &Info, AssignedBytes, &Flags,
                  (PVOID *)&Assigned)));
        CHECK(SUCCEEDED(PhCuLocalityAllocateHost(
                  &Info, LinkBytes, &Flags,
                  (PVOID *)&Link)));
    } else {
        CUDA_CHECK(cudaMallocManaged((PVOID *)&Keys, KeyBytes,
                                     cudaMemAttachGlobal));
        CUDA_CHECK(cudaMallocManaged((PVOID *)&Assigned, AssignedBytes,
                                     cudaMemAttachGlobal));
        CUDA_CHECK(cudaMallocManaged((PVOID *)&Link, LinkBytes,
                                     cudaMemAttachGlobal));
    }
    printf("unified: using %s\n",
           Coherent ? "host memory through shared page tables" :
                      "unified memory");

    for (CountIndex = 0; CountIndex < ARRAYSIZE(Counts); CountIndex++) {
        CountBytes = (SIZE_T)Counts[CountIndex] * sizeof(ULONG);
        for (Index = 0; Index < Counts[CountIndex]; Index++) {
            Buffers.Keys[Index] = MixKey(Index + 0x71f1ed00u);
        }
        CHECK(!Upload(Buffers.DeviceKeys, Buffers.Keys, CountBytes));

        for (Trial = 0; Trial < 10; Trial++) {
            InitializeRequest(&Request, HashIds[Trial % HASH_COUNT],
                              Layouts[Trial % LAYOUT_COUNT], sizeof(ULONG),
                              Counts[CountIndex]);
            CHECK(Request.NumberOfVertices <= 131072);
            RandomizeSeeds(&Request);
            OracleResult = RunOracle(&Request);

            //
            // Fill the keys through the request's stream, behind a clear
            // large enough to keep that stream busy.  The solve must see
            // the keys and not the zeros they replace, on the host route
            // as on the device: both follow the stream's order.
            //

            memset(Keys, 0, CountBytes);
            CUDA_CHECK(cudaMemsetAsync(Buffers.DeviceLink2, 0, BusyBytes,
                                       Stream));
            CUDA_CHECK(cudaMemcpyAsync(Keys, Buffers.DeviceKeys, CountBytes,
                                       cudaMemcpyDefault, Stream));

            Request.Keys = Keys;
            Request.Assigned = Assigned;
            Request.Link = Link;
            Request.Stream = Stream;
            Request.Flags.Verify = TRUE;
            Request.Flags.HostAddressable = TRUE;
            Result = PhCuLink64Solve(&Request, &Status);
            CHECK(SUCCEEDED(Result) == SUCCEEDED(OracleResult));
            CHECK(Status.VerifyFailures == 0);
            CHECK((Status.Abort == PH_CU_LINK64_ABORT_NONE) ==
                  SUCCEEDED(Result));
            if (FAILED(Result)) {
                continue;
            }

            //
            // Read the result in place.
            //

            CHECK(memcmp(Assigned, Buffers.OracleAssigned,
                         (SIZE_T)Request.NumberOfVertices *
                         sizeof(ULONG)) == 0);
            CHECK(!CheckBijection(&Request, Assigned));
            Solved++;
            if (Counts[CountIndex] <=
                PH_CU_LINK64_HOST_SOLVE_MAXIMUM_KEYS) {
                HostSolved++;
            }
        }
    }
    printf("unified: %u solves read in place, %u of them on the host "
           "route\n", (unsigned)Solved, (unsigned)HostSolved);
    CHECK(Solved > HostSolved);
    CHECK(HostSolved > 0);

    CUDA_CHECK(cudaStreamSynchronize(Stream));
    CUDA_CHECK(cudaStreamDestroy(Stream));
    if (Coherent) {
        PhCuLocalityFreeHost(Keys, KeyBytes);
        PhCuLocalityFreeHost(Assigned, AssignedBytes);
        PhCuLocalityFreeHost(Link, LinkBytes);
    } else {
        CUDA_CHECK(cudaFree(Keys));
        CUDA_CHECK(cudaFree(Assigned));
        CUDA_CHECK(cudaFree(Link));
    }
    return 0;
}

static
INT
AllocateBuffers(
    VOID
    )
{
    const SIZE_T ScratchWords = 2 * (((SIZE_T)MAXIMUM_VERTICES + 31) >> 5);
    const SIZE_T PoolVertices = 131072 + 16;

    Buffers.Keys = (PULONG)malloc((SIZE_T)MAXIMUM_KEYS * sizeof(ULONG));
    Buffers.OracleLink = (PULONGLONG)malloc((SIZE_T)MAXIMUM_VERTICES *
                                            sizeof(ULONGLONG));
    Buffers.OracleAssigned = (PULONG)malloc((SIZE_T)MAXIMUM_VERTICES *
                                            sizeof(ULONG));
    Buffers.LinkCopy = (PULONGLONG)malloc((SIZE_T)MAXIMUM_VERTICES *
                                          sizeof(ULONGLONG));
    Buffers.AssignedCopy = (PULONG)malloc((SIZE_T)MAXIMUM_VERTICES *
                                          sizeof(ULONG));
    Buffers.AssignedCopy2 = (PULONG)malloc((SIZE_T)MAXIMUM_VERTICES *
                                           sizeof(ULONG));
    Buffers.Roots = (PULONG)malloc((SIZE_T)MAXIMUM_VERTICES * sizeof(ULONG));
    Buffers.SeedTable = (PULONG)malloc((SIZE_T)MAXIMUM_CANDIDATES *
                                       PH_CU_LINK64_MAX_SEEDS *
                                       sizeof(ULONG));
    Buffers.Verdicts = (PULONG)malloc((SIZE_T)MAXIMUM_CANDIDATES *
                                      sizeof(ULONG));
    CHECK(Buffers.Keys && Buffers.OracleLink && Buffers.OracleAssigned &&
          Buffers.LinkCopy && Buffers.AssignedCopy &&
          Buffers.AssignedCopy2 && Buffers.Roots && Buffers.SeedTable &&
          Buffers.Verdicts);

    Pool.Keys = (PULONG)malloc((SIZE_T)LARGE_POOL_KEYS * sizeof(ULONG));
    Pool.First = (PULONG)malloc((SIZE_T)LARGE_POOL_KEYS * sizeof(ULONG));
    Pool.Second = (PULONG)malloc((SIZE_T)LARGE_POOL_KEYS * sizeof(ULONG));
    Pool.Used = (PBYTE)malloc(LARGE_POOL_KEYS);
    Pool.Incident = (PULONG)malloc((SIZE_T)LARGE_POOL_KEYS * 2 *
                                   sizeof(ULONG));
    Pool.Chosen = (PULONG)malloc(PoolVertices * sizeof(ULONG));
    Pool.Parents = (PULONG)malloc(PoolVertices * sizeof(ULONG));
    Pool.Offsets = (PULONG)malloc(PoolVertices * sizeof(ULONG));
    Pool.Visited = (PBYTE)malloc(PoolVertices);
    CHECK(Pool.Keys && Pool.First && Pool.Second && Pool.Used &&
          Pool.Incident && Pool.Chosen && Pool.Parents && Pool.Offsets &&
          Pool.Visited);

    CUDA_CHECK(cudaMalloc((PVOID *)&Buffers.DeviceKeys,
                          (SIZE_T)MAXIMUM_KEYS * sizeof(ULONG)));
    CUDA_CHECK(cudaMalloc((PVOID *)&Buffers.DeviceLink,
                          (SIZE_T)MAXIMUM_VERTICES * sizeof(ULONGLONG)));
    CUDA_CHECK(cudaMalloc(&Buffers.DeviceAssigned,
                          (SIZE_T)MAXIMUM_VERTICES * sizeof(ULONG)));
    CUDA_CHECK(cudaMalloc((PVOID *)&Buffers.DeviceScratch,
                          ScratchWords * sizeof(ULONG)));
    CUDA_CHECK(cudaMalloc((PVOID *)&Buffers.DeviceStatus,
                          sizeof(*Buffers.DeviceStatus)));
    CUDA_CHECK(cudaMalloc((PVOID *)&Buffers.DeviceLink2,
                          (SIZE_T)MAXIMUM_VERTICES * sizeof(ULONGLONG)));
    CUDA_CHECK(cudaMalloc(&Buffers.DeviceAssigned2,
                          (SIZE_T)MAXIMUM_VERTICES * sizeof(ULONG)));
    CUDA_CHECK(cudaMalloc((PVOID *)&Buffers.DeviceStatus2,
                          sizeof(*Buffers.DeviceStatus2)));
    CUDA_CHECK(cudaMalloc((PVOID *)&Buffers.DeviceSeedTable,
                          (SIZE_T)MAXIMUM_CANDIDATES *
                          PH_CU_LINK64_MAX_SEEDS * sizeof(ULONG)));
    CUDA_CHECK(cudaMalloc((PVOID *)&Buffers.DeviceVerdicts,
                          (SIZE_T)MAXIMUM_CANDIDATES * sizeof(ULONG)));
    return 0;
}

static
BOOLEAN
Selected(
    _In_opt_ const char *Only,
    _In_ const char *Name
    )
{
    return !Only || strcmp(Only, Name) == 0;
}

INT
main(
    INT NumberOfArguments,
    char **Arguments
    )
{
    const char *Only = NULL;
    cudaError_t DeviceCountResult;
    INT Devices = 0;
    INT Device = 0;
    INT Index;

    for (Index = 1; Index < NumberOfArguments; Index++) {
        if (strcmp(Arguments[Index], "--quick") == 0) {
            Quick = TRUE;
        } else if (strncmp(Arguments[Index], "--only=", 7) == 0) {
            Only = Arguments[Index] + 7;
        } else {
            fprintf(stderr,
                    "usage: %s [--quick] [--only=api|matrix|hard|screen|"
                    "partition|memory|host|unified]\n", Arguments[0]);
            return 2;
        }
    }

    DeviceCountResult = cudaGetDeviceCount(&Devices);
    if (DeviceCountResult == cudaErrorNoDevice ||
        DeviceCountResult == cudaErrorInsufficientDriver ||
        (DeviceCountResult == cudaSuccess && Devices == 0)) {
        return 77;
    }
    CUDA_CHECK(DeviceCountResult);
    CUDA_CHECK(cudaGetDevice(&Device));
    CHECK(!AllocateBuffers());

    if (Selected(Only, "api")) {
        CHECK(!TestApi());
        printf("api: passed\n");
    }
    if (Selected(Only, "host")) {
        CHECK(!TestHost(Device));
        printf("host: passed\n");
    }
    if (Selected(Only, "matrix")) {
        Solves = 0;
        Rejections = 0;
        CHECK(!TestMatrix());
        printf("matrix: passed, %u solved and %u rejected device runs "
               "matched the oracle\n", (unsigned)Solves,
               (unsigned)Rejections);
    }
    if (Selected(Only, "hard")) {
        Solves = 0;
        Rejections = 0;
        CHECK(!TestHard());
        printf("hard: passed, %u solved and %u rejected device runs "
               "matched the oracle\n", (unsigned)Solves,
               (unsigned)Rejections);
    }
    if (Selected(Only, "screen")) {
        CHECK(!TestScreen());
        printf("screen: passed\n");
    }
    if (Selected(Only, "partition")) {
        CHECK(!TestPartition(Device));
        printf("partition: passed\n");
    }
    if (Selected(Only, "memory")) {
        CHECK(!TestMemory(Device));
        printf("memory: passed\n");
    }
    if (Selected(Only, "unified")) {
        CHECK(!TestUnified(Device));
        printf("unified: passed\n");
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaDeviceReset());
    return 0;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
