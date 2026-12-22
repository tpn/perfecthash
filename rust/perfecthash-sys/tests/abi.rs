// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

use perfecthash_sys::*;
use std::fmt::Write;
use std::mem::{align_of, offset_of, size_of, size_of_val};
use std::path::Path;

// Unused extern declarations would otherwise never reach the linker.
#[test]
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

#[test]
fn linked_hash_abi_version() {
    // SAFETY: No arguments or preconditions.
    assert_eq!(
        unsafe { PhOnlineJitGetHashAbiVersion() },
        PH_ONLINE_JIT_HASH_ABI_VERSION
    );
}

#[test]
fn fold_matches_native_vectors() {
    // Same pair and seed as tests/PilotDeviceBuildTests.cu.
    for (low, expected) in [(6742, 0x6f2088bb9e9d221e), (41951, 0xe87b89ad9e9d221e)] {
        assert_eq!(PhFoldKey128(PH_KEY128 { Low: low, High: 0 }, 42), expected);
    }
}

// Make the target C compiler check Rust's layouts and constants against
// the actual header, including the SDK when an override is in use.
#[test]
fn header_matches_bindings() {
    let mut source = String::from(
        r#"/*++ Generated OnlineJit ABI checks. --*/
#include <PerfectHash/PerfectHashOnlineJit.h>
#define CHECK(Expr, Value) _Static_assert((Expr) == (Value), #Expr)
"#,
    );
    macro_rules! check {
        ($c:expr, $value:expr) => {
            writeln!(source, "CHECK({}, {});", $c, $value).unwrap()
        };
    }
    macro_rules! layout {
        ($ty:ident $(, $field:ident)* $(,)?) => {
            check!(stringify!(sizeof($ty)), size_of::<$ty>());
            check!(stringify!(_Alignof($ty)), align_of::<$ty>());
            $(
                check!(stringify!(offsetof($ty, $field)), offset_of!($ty, $field));
                check!(
                    stringify!(sizeof((($ty *)0)->$field)),
                    size_of_val(&$ty::default().$field)
                );
            )*
        };
    }
    macro_rules! constants {
        ($($name:ident),+ $(,)?) => {
            $(check!(stringify!($name), $name);)+
        };
    }

    layout!(PH_ONLINE_JIT_HASH_FUNCTION);
    layout!(PH_ONLINE_JIT_BACKEND);
    layout!(PH_ONLINE_JIT_MAX_ISA);
    layout!(
        PH_ONLINE_JIT_TABLE_INFO,
        KeySizeInBytes,
        OriginalKeySizeInBytes,
        AssignedElementSizeInBytes,
        HashFunctionId,
        MaskFunctionId,
        HashMask,
        IndexMask,
        Seed1,
        Seed2,
        Seed3,
        Seed4,
        Seed5,
        NumberOfKeys,
        NumberOfTableElements,
        DownsizeBitmap,
    );
    layout!(PH_KEY128, Low, High);
    layout!(PH_DOWNSIZE_PLAN128, Mask, Seed, LowBits, OutputBits);
    layout!(
        PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR,
        SizeOfStruct,
        Flags,
        Info,
        TableDataSizeInBytes,
        SecondOffset,
        NumParts,
        SlotsPerPart,
        RemapCount,
        DownsizeMode,
        HashAbiVersion,
        RunCount,
        RunShift,
        RunMask,
        MoveMask,
    );
    layout!(
        PH_ONLINE_JIT_TABLE_METRICS,
        SizeOfStruct,
        AlgorithmId,
        HashFunctionId,
        MaskFunctionId,
        AssignedElementSizeInBytes,
        Flags,
        NumberOfKeys,
        NumberOfTableElements,
        TableDataSizeInBytes,
        NumberOfAttempts,
        NumberOfFailedAttempts,
        NumberOfSolutionsFound,
        NumberOfTableResizeEvents,
        TotalNumberOfAttemptsWithSmallerTableSizes,
    );
    layout!(PH_ONLINE_JIT_ENTRY32, Key, Row);
    layout!(PH_ONLINE_JIT_ENTRY64, Key, Row, Reserved);
    layout!(
        PH_ONLINE_JIT_VERIFY,
        SizeOfStruct,
        Reserved,
        NumberOfSlots,
        Keys,
        Rows,
        Entries,
        Tags,
    );
    constants!(
        PhOnlineJitHashMultiplyShiftR,
        PhOnlineJitHashMultiplyShiftRX,
        PhOnlineJitHashMulshrolate2RX,
        PhOnlineJitHashMulshrolate4RX,
        PhOnlineJitHashXorShiftMultiplyRX,
        PhOnlineJitHashMultiplyXorShiftMultiplyRX,
        PhOnlineJitBackendAuto,
        PhOnlineJitBackendRawDogJit,
        PhOnlineJitBackendLlvmJit,
        PhOnlineJitMaxIsaAuto,
        PhOnlineJitMaxIsaAvx,
        PhOnlineJitMaxIsaAvx2,
        PhOnlineJitMaxIsaAvx512,
        PhOnlineJitMaxIsaNeon,
        PhOnlineJitMaxIsaSve,
        PhOnlineJitMaxIsaSve2,
        PH_ONLINE_JIT_CREATE_FLAG_SORT_KEYS,
        PH_ONLINE_JIT_CREATE_FLAG_PRESERVE_KEY_ORDER,
        PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED,
        PH_ONLINE_JIT_CREATE_FLAG_NO_ASSIGNED16,
        PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE,
        PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE,
        PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT,
        PH_ONLINE_JIT_CREATE_FLAG_DISABLE_ODD_SEEDS,
        PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE,
        PH_ONLINE_JIT_CREATE_FLAG_NO_TABLE_RESIZE,
        PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH,
        PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH,
        PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH,
        PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_KERNELS,
        PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_TABLE_DATA,
        PH_ONLINE_JIT_METRICS_ALGORITHM_PILOT_MPHF,
        PH_ONLINE_JIT_HASH_ABI_VERSION,
        PH_ONLINE_JIT_CUDA_DEFAULT_ATTEMPTS_BEFORE_RESIZE,
        PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED,
        PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE,
        PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS,
        PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX,
        PH_ONLINE_JIT_CUDA_DOWNSIZE_WIDE,
    );

    check!(
        "PH_ONLINE_JIT_TAG8(UINT64_MAX)",
        PH_ONLINE_JIT_TAG8(u64::MAX)
    );

    let out = Path::new(env!("OUT_DIR"));
    let path = out.join("abi.c");
    std::fs::write(&path, source).unwrap();
    let target = env!("PERFECTHASH_TARGET");
    cc::Build::new()
        .cargo_metadata(false)
        .host(target)
        .target(target)
        .out_dir(out)
        .opt_level(0)
        .std("c11")
        .include(env!("PERFECTHASH_HEADER_DIR"))
        .file(path)
        .try_compile_intermediates()
        .expect("OnlineJit ABI mismatch or C compiler error");
}
