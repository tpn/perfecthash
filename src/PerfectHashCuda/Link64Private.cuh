/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Link64Private.cuh

Abstract:

    Declarations shared by the Link64 translation units.

    The cost of loading a device image grows with the number of kernels
    in it, and a process pays that cost on the first launch from the
    image.  Link64.cu therefore holds only the kernels every solve needs:
    the build and the resolve.  Link64Extra.cu holds the optional ones,
    which are the pre-strip, the verification pass and the shared-memory
    screen, and is loaded only by a request that asks for one of them.

--*/

#pragma once

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

#include <cuda.h>
#include <cuda_runtime.h>

#define PH_CU

#ifndef PH_USE_CUDA
#error PH_USE_CUDA must be defined by this stage.
#endif

#include <PerfectHash/PerfectHash.h>

EXTERN_C_BEGIN
#include "../PerfectHash/CuDeviceAttributes.h"
#include "../PerfectHash/stdafx.h"
#include "../PerfectHash/Graph.h"
EXTERN_C_END

#include "../PerfectHash/PerfectHashTableHashExCpp.hpp"

#include <PerfectHash/PerfectHashCudaLink64.h>
#include "Link64.cuh"

template<PERFECT_HASH_HASH_FUNCTION_ID Id>
using LINK64_HASH_ID = std::integral_constant<PERFECT_HASH_HASH_FUNCTION_ID,
                                              Id>;

template<PhCuGraphLayout Layout>
using LINK64_LAYOUT = std::integral_constant<PhCuGraphLayout, Layout>;

//
// Resolve a hash function and layout to one specialization.  Select
// receives two tag values and returns a pointer, or the caller receives
// NULL for a hash outside the curated set or an unknown layout.
//

template<typename Selector>
HOST
static
PVOID
Link64Select(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout,
    _In_ Selector Select
    )
{
    using Kind = PhCuGraphLayout;

    const auto SelectLayout = [&](auto Id) -> PVOID {
        switch (Layout) {
            case PH_CU_LINK64_LAYOUT_FAST_RANGE:
                return Select(Id, LINK64_LAYOUT<Kind::FastRange>{});
            case PH_CU_LINK64_LAYOUT_BIPARTITE_POW2:
                return Select(Id, LINK64_LAYOUT<Kind::BipartitePow2>{});
            case PH_CU_LINK64_LAYOUT_CLASSIC_POW2:
                return Select(Id, LINK64_LAYOUT<Kind::ClassicPow2>{});
            default:
                return nullptr;
        }
    };

#define EXPAND_AS_LINK64_CASE(Name)                             \
    case PerfectHashHash##Name##FunctionId:                     \
        return SelectLayout(                                    \
            LINK64_HASH_ID<PerfectHashHash##Name##FunctionId>{} \
        );

    switch (HashFunctionId) {
        PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(EXPAND_AS_LINK64_CASE)
        default:
            return nullptr;
    }

#undef EXPAND_AS_LINK64_CASE
}

HOST
HRESULT
Link64ValidateRequest(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_ bool OnDevice
    );

//
// The shared flag type describes solve options.  Screens support none.
//

HOST
FORCEINLINE
BOOLEAN
Link64ScreenFlagsValid(
    _In_ PPH_CU_LINK64_SCREEN Screen
    )
{
    return IsValidPhCuLink64Flags(&Screen->Flags) &&
           Screen->Flags.AsULong == 0;
}

//
// The optional kernels, from Link64Extra.cu.  Each returns the
// specialization for a hash function and layout, or NULL for a hash
// outside the curated set, an unknown layout or an unsupported width.
//

HOST
PVOID
Link64ExtraMarkKernel(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout
    );

HOST
PVOID
Link64ExtraBuildKernel(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout
    );

HOST
PVOID
Link64ExtraFixupKernel(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout,
    _In_ ULONG AssignedBytes
    );

HOST
PVOID
Link64ExtraVerifyKernel(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout,
    _In_ ULONG AssignedBytes
    );

HOST
PVOID
Link64ExtraScreenKernel(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout
    );

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab filetype=cuda formatoptions=croql   :
