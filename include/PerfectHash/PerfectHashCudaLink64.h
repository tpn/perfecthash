/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCudaLink64.h

Abstract:

    This is the C interface to the Link64 solver: a peeling-free CUDA
    solver for the 2-graphs used by Chm02.  A lock-free weighted union-find
    decides acyclicity exactly in a single launch, and a barrier-free
    resolve derives the assigned array directly from the resulting forest.

    Each vertex owns one 64-bit word holding its parent and the difference
    between its potential and that of its parent.  A zero word is a root,
    so one bulk clear initializes every vertex.  See Link64.cuh for the
    device implementation and the invariants it relies on.

    The interface is independent of GRAPH so that the production entry
    points in Graph.cu, the tests and the standalone benchmark all drive
    the same kernels.

--*/

#pragma once

#include <PerfectHash/PerfectHash.h>

#ifdef __cplusplus
extern "C" {
#endif

//
// Layouts mirror PhCuGraphLayout.  FastRange and BipartitePow2 place
// the first endpoint of every edge in bank A, [0, Bank1Vertices), and
// the second endpoint in bank B.  ClassicPow2 uses a single space.
//

#define PH_CU_LINK64_LAYOUT_CLASSIC_POW2   0
#define PH_CU_LINK64_LAYOUT_BIPARTITE_POW2 1
#define PH_CU_LINK64_LAYOUT_FAST_RANGE     2

//
// Seeds must suit the layout.  In a power-of-two layout the final shift
// of an RX hash, and the vertex mask of MultiplyShiftR, decide how far a
// vertex can reach; a request whose shift or mask could index past a
// bank is refused with E_INVALIDARG, on the device and on the host.  The
// screen applies the same rule to each candidate and gives one that
// breaks it a verdict of zero, so its winner is always seeds that a
// solve accepts.
//

//
// Reasons a build stopped before consuming every key.  The first reason
// a thread records is the one reported.  Whether a graph is rejected
// never depends on timing, but a graph with both a self-loop and a cycle
// can report either.
//

#define PH_CU_LINK64_ABORT_NONE      0
#define PH_CU_LINK64_ABORT_CYCLE     1
#define PH_CU_LINK64_ABORT_SELF_LOOP 2

//
// Request flags.
//

#define PH_CU_LINK64_FLAG_VERIFY         0x00000001
#define PH_CU_LINK64_FLAG_LINK_IS_CLEAR  0x00000002
#define PH_CU_LINK64_FLAG_PRESTRIP       0x00000004

//
// The caller's Keys, Link and Assigned can be read and written by the
// host as well as the device: unified memory, or host memory on a system
// where the device shares the host page tables.  PhCuLink64Solve then
// solves a table of at most PH_CU_LINK64_HOST_SOLVE_MAXIMUM_KEYS keys on
// the calling thread.  A table that small is solved there in less time
// than the device takes to launch its kernels and report back; a larger
// one is not.
//
// The host route first waits for the request's stream, so it follows the
// work already queued there exactly as the device route would.  Work
// that fills the buffers from any other stream is the caller's to finish
// before the call, on either route.
//

#define PH_CU_LINK64_FLAG_HOST_ADDRESSABLE 0x00000008

#define PH_CU_LINK64_HOST_SOLVE_MAXIMUM_KEYS 2048

#define PH_CU_LINK64_MAX_SEEDS 8

//
// A single-space graph stores the parent in 31 bits beside a sign.
//

#define PH_CU_LINK64_MAX_SIGNED_VERTICES 0x7fffffffu

//
// The screen stores one 32-bit parent per vertex in shared memory.
//

#define PH_CU_LINK64_SCREEN_NO_WINNER 0xffffffffu

//
// The device writes this block.  Keep it a multiple of eight bytes so a
// single transfer returns every counter.
//

typedef struct _PH_CU_LINK64_STATUS {
    ULONG Abort;
    ULONG VerifyFailures;
    ULONG Winner;
    ULONG Reserved[13];
} PH_CU_LINK64_STATUS, *PPH_CU_LINK64_STATUS;

//
// Describe one solve.  Keys, Link, Assigned and Status are addresses
// the device can read and write: device memory, or host memory on a
// system where the device reads the host page tables directly.
//
// Link must hold NumberOfVertices 64-bit words.  When the caller sets
// PH_CU_LINK64_FLAG_PRESTRIP, Scratch must hold two bitmaps of one bit
// per vertex, each rounded up to a whole number of 32-bit words.
//

typedef struct _PH_CU_LINK64_REQUEST {
    ULONG SizeOfStruct;
    ULONG Flags;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId;
    ULONG Layout;
    ULONG NumberOfKeys;
    ULONG NumberOfVertices;
    ULONG Bank1Vertices;
    union {
        ULONG VertexMask;
        ULONG Bank2Vertices;
    };
    ULONG AssignedMask;
    ULONG AssignedBytes;

    //
    // Launch shape.  Zero selects the default for the device.  A caller
    // that confines a stream to part of the device supplies the number
    // of multiprocessors behind that stream.
    //

    ULONG MultiprocessorCount;
    ULONG ThreadsPerBlock;
    ULONG MinimumKeysPerThread;
    ULONG Padding;

    ULONG Seeds[PH_CU_LINK64_MAX_SEEDS];

    const ULONG *Keys;
    PULONGLONG Link;
    PVOID Assigned;
    PULONG Scratch;
    PPH_CU_LINK64_STATUS Status;
    PVOID Stream;

    //
    // A retry on a partition stream places its temporary and persistent
    // arrays on that same domain. Direct solves use caller-owned buffers.
    //

    const struct _PH_CU_PARTITION_SET *Partitions;
} PH_CU_LINK64_REQUEST, *PPH_CU_LINK64_REQUEST;

//
// Describe one screen: one thread block per candidate seed set, each
// with a private union-find in shared memory.  SeedTable holds
// NumberOfCandidates rows of PH_CU_LINK64_MAX_SEEDS words.  Verdicts
// receives one word per candidate, nonzero when its graph is acyclic.
// Status->Winner receives the lowest acyclic candidate.
//

typedef struct _PH_CU_LINK64_SCREEN {
    ULONG SizeOfStruct;
    ULONG Flags;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId;
    ULONG Layout;
    ULONG NumberOfKeys;
    ULONG NumberOfVertices;
    ULONG Bank1Vertices;
    union {
        ULONG VertexMask;
        ULONG Bank2Vertices;
    };
    ULONG NumberOfCandidates;
    ULONG ThreadsPerBlock;

    const ULONG *Keys;
    const ULONG *SeedTable;
    PULONG Verdicts;
    PPH_CU_LINK64_STATUS Status;
    PVOID Stream;
} PH_CU_LINK64_SCREEN, *PPH_CU_LINK64_SCREEN;

//
// Submit queues work on the request's stream and returns immediately.
// Collect waits for that stream and converts the status block:
//
//      S_OK                                  Solved (and verified).
//      PH_E_GRAPH_CYCLIC_FAILURE             The graph has a cycle.
//      PH_E_GRAPH_VERTEX_COLLISION_FAILURE   A key hashed to a self-loop.
//      PH_E_TABLE_VERIFICATION_FAILED        Verification found a bad key.
//
// The build and resolve halves are also available separately for a
// caller that reports the two phases independently.  Resolve kernels
// return at once when the build recorded an abort, so both halves can
// be queued before the verdict is known.
//

HRESULT
PhCuLink64SubmitBuild(
    _In_ PPH_CU_LINK64_REQUEST Request
    );

HRESULT
PhCuLink64SubmitResolve(
    _In_ PPH_CU_LINK64_REQUEST Request
    );

HRESULT
PhCuLink64Submit(
    _In_ PPH_CU_LINK64_REQUEST Request
    );

HRESULT
PhCuLink64Collect(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _Out_ PPH_CU_LINK64_STATUS Status
    );

HRESULT
PhCuLink64Solve(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _Out_ PPH_CU_LINK64_STATUS Status
    );

//
// Return the largest vertex count whose screen fits in one block's
// shared memory on the current device, or zero when the device or
// layout cannot run the screen.
//

ULONG
PhCuLink64ScreenMaximumVertices(
    VOID
    );

HRESULT
PhCuLink64SubmitScreen(
    _In_ PPH_CU_LINK64_SCREEN Screen
    );

//
// Wait for a submitted screen and report its winner.  The device keeps
// the winner in an encoded form, so that a cleared status block means no
// candidate won: read it through this function, not from the block.
//

HRESULT
PhCuLink64CollectScreen(
    _In_ PPH_CU_LINK64_SCREEN Screen,
    _Out_ PPH_CU_LINK64_STATUS Status
    );

HRESULT
PhCuLink64Screen(
    _In_ PPH_CU_LINK64_SCREEN Screen,
    _Out_ PPH_CU_LINK64_STATUS Status
    );

//
// Host reference.  Solve the same system serially with the same link
// rule.  Tests use it as the oracle for the device verdict, and a caller
// can prefer it for tables too small to repay a kernel launch.  Link
// must hold NumberOfVertices words and is clobbered.  The result is
// bit-identical to the device's: both link every root beneath the
// smaller root, so each tree ends rooted at its smallest vertex, and
// that vertex takes the value zero.  Honors PH_CU_LINK64_FLAG_VERIFY.
//
// PH_CU_LINK64_FLAG_PRESTRIP is the exception.  The host ignores it,
// while the device then places degree-one vertices after the resolve and
// may give them other values.  Both results are bijections.
//

HRESULT
PhCuLink64SolveHost(
    _In_ PPH_CU_LINK64_REQUEST Request
    );

//
// Evaluate the hash for one key with the request's seeds and layout.
// Returns FALSE for an unsupported hash function.
//

BOOLEAN
PhCuLink64HashKey(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_ ULONG Key,
    _Out_ PULONG Vertex1,
    _Out_ PULONG Vertex2
    );

#ifdef __cplusplus
}
#endif

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
