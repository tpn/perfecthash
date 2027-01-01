/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCudaLink64Contraction.h

Abstract:

    Reuse a fixed first bank across several Link64 seed draws. Only
    the differences between keys sharing a first vertex must take part
    in each second-bank retry.

--*/

#pragma once

#include <PerfectHash/PerfectHashCudaLink64.h>

#ifdef __cplusplus
extern "C" {
#endif

//
// Prepare a bipartite request on the current CUDA context. S_OK transfers
// ownership of State to the caller. S_FALSE declines a skewed first bank
// so the caller can try that draw directly and redraw the first bank.
// Any result other than S_OK leaves State null.
//
// If Partitions is supplied, Stream must name a member of the set.
// The sort and pairs use the matching domain or preparation fails.
// Keep the same context, stream, partition set, graph shape, hash,
// immutable Keys and first-bank seeds until Destroy. Each state has a
// single caller.
//

HRESULT
PhCuLink64ContractPrepare(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _Outptr_ PVOID *State
    );

//
// To solve repeatedly, start with *State = NULL and use Reprepare in
// place of Prepare. Bind a CUDA context on the calling thread before
// Reprepare or Build, e.g. with cudaSetDevice. Keep the same context,
// stream, immutable partition set, graph shape and hash throughout.
// Keys and seeds may change between preparations. Finish any queued
// work before starting another solve.
//
// Reprepare retains both the pair and sort allocations until Destroy.
// Only S_OK permits Build. S_FALSE keeps the scratch for a redraw. An
// error leaves an existing state invalid for Build and returns no new
// state. Always destroy a non-null state in its original context, even
// after a decline or error. Do not share a state across callers.
//

HRESULT
PhCuLink64ContractReprepare(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _Inout_ PVOID *State
    );

//
// Retry with a fresh second bank. Seed2 and Seed5 can change, as can
// byte three of Seed3 (byte two for MultiplyShiftR). Both preparation
// and retries wait for the request stream. A cycle returns
// PH_E_GRAPH_CYCLIC_FAILURE. On S_OK the caller can submit the usual
// PhCuLink64SubmitResolve with these same seeds and buffers. Link is
// scratch on every retry. The degree-one pre-strip is unsupported.
//

HRESULT
PhCuLink64ContractBuild(
    _In_ PVOID State,
    _In_ PPH_CU_LINK64_REQUEST Request,
    _Out_ PPH_CU_LINK64_STATUS Status
    );

VOID
PhCuLink64ContractDestroy(
    _In_opt_ PVOID State
    );

#ifdef __cplusplus
}
#endif
