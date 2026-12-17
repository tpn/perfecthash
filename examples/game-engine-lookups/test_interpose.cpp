// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <cstdlib>

// Export just one legacy entry point from the test client. The configured
// SDK still supplies all wide probes. Reject the mix before any call.
#if defined(GAME_OVERRIDE_PhOnlineJitReleaseTable)
extern "C" void PhOnlineJitReleaseTable(PH_ONLINE_JIT_TABLE *)
{
    std::abort();
}
#elif defined(GAME_OVERRIDE_PhOnlineJitIndex64Batch)
extern "C" int32_t PhOnlineJitIndex64Batch(PH_ONLINE_JIT_TABLE *,
                                           const uint64_t *, size_t, uint32_t *)
{
    std::abort();
}
#elif defined(GAME_OVERRIDE_PhOnlineJitCompileTableEx)
extern "C" int32_t PhOnlineJitCompileTableEx(
    PH_ONLINE_JIT_CONTEXT *, PH_ONLINE_JIT_TABLE *, PH_ONLINE_JIT_BACKEND,
    uint32_t, PH_ONLINE_JIT_MAX_ISA, uint32_t, PH_ONLINE_JIT_BACKEND *, uint32_t *)
{
    std::abort();
}
#elif defined(GAME_OVERRIDE_PhOnlineJitClose)
extern "C" void PhOnlineJitClose(PH_ONLINE_JIT_CONTEXT *)
{
    std::abort();
}
#else
#error Select one SDK symbol to override.
#endif
