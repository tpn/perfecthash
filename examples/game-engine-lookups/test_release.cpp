// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <cstdlib>

// Export just the legacy release function from the client. The configured
// SDK still supplies all the wide probes. Reject the mix before setup.
extern "C" void PhOnlineJitReleaseTable(PH_ONLINE_JIT_TABLE *)
{
    std::abort();
}
