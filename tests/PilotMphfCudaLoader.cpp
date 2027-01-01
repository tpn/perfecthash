/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotMphfCudaLoader.cpp

Abstract:

    Verify that a static online client can load the CUDA constructor.
    CTest hides all devices so only a call through the plugin can
    produce the expected failure.

--*/

#include <PerfectHash/PerfectHashOnlineJit.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <PerfectHash/PerfectHashCompat.h>
#endif
#include <PerfectHash/PerfectHashErrors.h>
#include <cstdio>

int
main()
{
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    const uint32_t Keys[] = { 0, 1, 17, 52 };
    PH_ONLINE_JIT_CREATE_FLAGS Flags{};
    int32_t Result;
    bool Passed;

    if (PhOnlineJitOpen(&Context) < 0 || !Context) {
        return 1;
    }
    Flags.CompactPilot = 1;
    Result = PhOnlineJitCreateTable32Ex(Context,
                                        PhOnlineJitHashMulshrolate2RX,
                                        Keys,
                                        4,
                                        &Flags,
                                        &Table);
    Passed = Result == PH_E_CUDA_DRIVER_API_CALL_FAILED && !Table;
    if (Table) {
        PhOnlineJitReleaseTable(Table);
    }
    PhOnlineJitClose(Context);
    if (!Passed) {
        std::fprintf(stderr, "Unexpected CUDA dispatch result 0x%08x\n",
                     static_cast<unsigned>(Result));
        return 2;
    }
    return 0;
}
