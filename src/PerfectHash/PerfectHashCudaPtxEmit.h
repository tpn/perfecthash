/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCudaPtxEmit.h

Abstract:

    Direct PTX emission from a validated online table descriptor.

--*/

#pragma once

#include "stdafx.h"
#include <PerfectHash/PerfectHashOnlineJit.h>

HRESULT
PhEmitCudaPtx(
    _In_ const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR *Descriptor,
    _In_opt_ const PH_ONLINE_JIT_CUDA_PTX_OPTIONS *Options,
    _Out_ PCHAR *PtxText,
    _Out_opt_ PSIZE_T PtxSize
    );
