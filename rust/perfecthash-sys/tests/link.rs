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
        PhOnlineJitSetMaxSolveAttempts as *const (),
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
    #[cfg(perfecthash_index128)]
    std::hint::black_box(PhOnlineJitIndex128 as *const ());
    #[cfg(perfecthash_index128_batch)]
    std::hint::black_box(PhOnlineJitIndex128Batch as *const ());
    #[cfg(perfecthash_fast_range_options)]
    std::hint::black_box(PhOnlineJitSetFastRangeOptions as *const ());
    #[cfg(perfecthash_streaming)]
    std::hint::black_box(PhOnlineJitIndex32BatchStreaming as *const ());
    #[cfg(perfecthash_pilot_import)]
    std::hint::black_box(PhOnlineJitImportCompactPilot as *const ());
    #[cfg(perfecthash_cpu_affinity)]
    std::hint::black_box([
        PhOnlineJitQueryRecommendedCpuAffinityForSize as *const (),
        PhOnlineJitGetTableRecommendedCpuAffinity as *const (),
    ]);
}

#[cfg(all(test, perfecthash_pilot_import))]
#[test]
fn compact_pilot_import_round_trip() {
    use std::ptr::null_mut;

    let keys = [1u32, 3, 5, 7, 11, 13, 17, 19];
    let mut original = keys.map(|_| u32::MAX);
    let mut restored = keys.map(|_| 0);
    let mut context = null_mut();
    let mut table = null_mut();
    let mut imported = null_mut();
    let mut descriptor = PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR {
        SizeOfStruct: std::mem::size_of::<PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR>() as u32,
        ..Default::default()
    };
    let mut data = null_mut();
    let mut size = 0;

    // SAFETY: The descriptor and bytes come from the same live table.
    // Import copies the bytes. Each output array spans the key count.
    unsafe {
        assert_eq!(PhOnlineJitOpen(&mut context), 0);
        assert_eq!(PhOnlineJitSetMaxConcurrency(context, 1), 0);
        assert_eq!(PhOnlineJitSetMaxSolveAttempts(context, 4096), 0);
        assert_eq!(PhOnlineJitSetCreateSeeds(context, std::ptr::null(), 0), 0);
        assert_eq!(
            PhOnlineJitCreateTable32Ex(
                context,
                PhOnlineJitHashMultiplyShiftR,
                keys.as_ptr(),
                keys.len() as u64,
                PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT,
                &mut table,
            ),
            0
        );
        assert_eq!(PhOnlineJitGetCudaTableDescriptor(table, &mut descriptor), 0);
        assert_eq!(
            PhOnlineJitGetCudaTableData(table, &mut data, &mut size, null_mut(), null_mut()),
            0
        );
        assert_eq!(
            PhOnlineJitImportCompactPilot(&descriptor, data, size, &mut imported),
            0
        );
        PhOnlineJitFreeCudaTableData(data);
        assert_eq!(
            PhOnlineJitIndex32Batch(table, keys.as_ptr(), keys.len(), original.as_mut_ptr()),
            0
        );
        PhOnlineJitReleaseTable(table);
        assert_eq!(
            PhOnlineJitIndex32Batch(imported, keys.as_ptr(), keys.len(), restored.as_mut_ptr()),
            0
        );
        PhOnlineJitReleaseTable(imported);
        PhOnlineJitClose(context);
    }
    assert_eq!(restored, original);
}
