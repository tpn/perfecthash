/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    IcallPgoAdapter.c

Abstract:

    Clang normally links compiler-rt privately into the executable. Preload
    cannot interpose its hidden symbols. Add this file to the final link
    with -Wl,--wrap=__llvm_profile_instrument_target -lPerfectHashIcallPgo.
    Pass the real, locally bound weighted update routine to the shim.

--*/

#include <stdint.h>

#ifndef _In_
#define _In_
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef
void
(*PPH_ICALL_WRITER)(
    _In_ uint64_t TargetValue,
    _In_ void *Data,
    _In_ uint32_t ValueIndex,
    _In_ uint64_t CountValue
    );

typedef
int
(*PPH_ICALL_REGISTER)(
    void
    );

extern
void
__llvm_profile_instrument_target_value(
    _In_ uint64_t TargetValue,
    _In_ void *Data,
    _In_ uint32_t ValueIndex,
    _In_ uint64_t CountValue
    );

extern
int
__llvm_profile_register_write_file_atexit(
    void
    );

extern
void
PhIcallPgoRecord(
    _In_ uint64_t TargetValue,
    _In_ void *Data,
    _In_ uint32_t ValueIndex,
    _In_ PPH_ICALL_WRITER Writer,
    _In_ PPH_ICALL_REGISTER Register
    );

__attribute__((no_profile_instrument_function))
void
__wrap___llvm_profile_instrument_target(
    _In_ uint64_t TargetValue,
    _In_ void *Data,
    _In_ uint32_t ValueIndex
    )
{
    PhIcallPgoRecord(TargetValue,
                     Data,
                     ValueIndex,
                     __llvm_profile_instrument_target_value,
                     __llvm_profile_register_write_file_atexit);
}

#ifdef __cplusplus
}
#endif
