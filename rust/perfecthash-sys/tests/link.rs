// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

// Also compiled directly by build.rs when selecting an installed SDK.
// The build script only links this program, even for native builds.
#[cfg(not(test))]
#[path = "../src/lib.rs"]
#[allow(dead_code)]
mod perfecthash_sys;

use perfecthash_sys::*;

#[cfg(not(test))]
fn main() {
    link_all_host_symbols();
}

// Unused extern declarations would otherwise never reach the linker.
#[cfg_attr(test, test)]
fn link_all_host_symbols() {
    std::hint::black_box([
        PhOnlineJitGetHashAbiVersion as *const (),
        PhOnlineJitOpen as *const (),
        PhOnlineJitClose as *const (),
        PhOnlineJitSetMaxConcurrency as *const (),
        PhOnlineJitSetCudaSolveOptions as *const (),
        PhOnlineJitSetDeterministicRngSeed as *const (),
        PhOnlineJitSetCreateSeeds as *const (),
        PhOnlineJitCreateTable32 as *const (),
        PhOnlineJitCreateTable32Ex as *const (),
        PhOnlineJitCreateTable64 as *const (),
        PhOnlineJitCreateTable64Ex as *const (),
        PhDownsizeKeys128 as *const (),
        PhOnlineJitCreateTable128 as *const (),
        PhOnlineJitCreateTable128Ex as *const (),
        PhOnlineJitGetDownsizePlan128 as *const (),
        PhOnlineJitFind128 as *const (),
        PhOnlineJitFind128Batch as *const (),
        PhOnlineJitCompileTable as *const (),
        PhOnlineJitCompileTableEx as *const (),
        PhOnlineJitGetCudaSource as *const (),
        PhOnlineJitGetCudaSourceEx as *const (),
        PhOnlineJitFreeCudaSource as *const (),
        PhOnlineJitGetCudaPtxSupportedFlags as *const (),
        PhOnlineJitGetCudaPtxEx as *const (),
        PhOnlineJitFreeCudaPtx as *const (),
        PhOnlineJitGetCudaTableData as *const (),
        PhOnlineJitFreeCudaTableData as *const (),
        PhOnlineJitGetCudaTableDescriptor as *const (),
        PhOnlineJitGetTableInfo as *const (),
        PhOnlineJitGetTableMetrics as *const (),
        PhOnlineGetRawTableMetrics as *const (),
        PhOnlineCreateRawTableWithConcurrency as *const (),
        PhOnlineJitIndex32 as *const (),
        PhOnlineJitIndex64 as *const (),
        PhOnlineJitIndex32x2 as *const (),
        PhOnlineJitFind64 as *const (),
        PhOnlineJitIndex32x4 as *const (),
        PhOnlineJitIndex32x8 as *const (),
        PhOnlineJitIndex32x16 as *const (),
        PhOnlineJitIndex32Batch as *const (),
        PhOnlineJitIndex64Batch as *const (),
        PhOnlineJitIndex32BatchPrefetch as *const (),
        PhOnlineJitIndex64BatchPrefetch as *const (),
        PhOnlineJitLookupExact32 as *const (),
        PhOnlineJitLookupExact64 as *const (),
        PhOnlineJitReleaseTable as *const (),
    ]);
}
