// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

use perfecthash_sys::*;
use std::fmt::Write;
use std::mem::{align_of, offset_of, size_of, size_of_val};
use std::path::Path;

#[test]
fn linked_hash_abi_version() {
    // SAFETY: No arguments or preconditions.
    assert_eq!(
        unsafe { PhOnlineJitGetHashAbiVersion() },
        PH_ONLINE_JIT_HASH_ABI_VERSION
    );
}

#[cfg(perfecthash_bundled)]
#[test]
fn flag_pointers_across_host_calls() {
    use std::ptr::{null, null_mut};
    use PH_ONLINE_JIT_CREATE_FLAGS as Create;

    let keys = [1u32, 3, 5, 7];
    let values = [0u32, 42, u32::MAX, 42];
    let flags = Create::FAST_RANGE | Create::KEYS_ARE_SORTED;
    let mut context = null_mut();
    let mut table = null_mut();
    let mut value = 0;
    let mut source = null_mut();

    // SAFETY: One thread owns the context, all inputs live through their
    // calls and each output has writable storage of the declared type.
    unsafe {
        assert_eq!(
            PhOnlineJitGetHashAbiVersion(),
            PH_ONLINE_JIT_HASH_ABI_VERSION
        );
        assert_eq!(PhOnlineJitOpen(&mut context), 0);
        assert_eq!(PhOnlineJitSetMaxConcurrency(context, 1), 0);
        let fixed = PH_ONLINE_JIT_BEST_GRAPH_FLAGS::FIXED_ATTEMPTS;
        assert_eq!(
            PhOnlineJitSetBestGraphOptions32(context, 1, 32, &fixed, null(), 0),
            0
        );
        assert_eq!(
            PhOnlineJitSetBestGraphOptions64(context, 0, 0, null(), null(), 0),
            0
        );
        assert_eq!(
            PhOnlineJitCreateTable32WithOutputs32(
                context,
                PhOnlineJitHashMultiplyShiftRX,
                keys.as_ptr(),
                keys.len() as u64,
                &flags,
                values.as_ptr(),
                &mut table,
            ),
            0
        );
        assert_eq!(PhOnlineJitGetOutput32(table, keys[2].into(), &mut value), 0);
        assert_eq!(value, values[2]);
        let mut batch = [0u32; 4];
        assert_eq!(
            PhOnlineJitGetOutput32BatchForKeys32(
                table,
                keys.as_ptr(),
                keys.len(),
                batch.as_mut_ptr(),
            ),
            0
        );
        assert_eq!(batch, values);
        assert_eq!(
            PhOnlineJitGetCudaSourceEx(
                table,
                &PH_ONLINE_JIT_CUDA_SOURCE_FLAGS::OMIT_KERNELS,
                &mut source,
                null_mut(),
            ),
            0
        );
        assert!(!source.is_null());
        PhOnlineJitFreeCudaSource(source);
        PhOnlineJitReleaseTable(table);
        PhOnlineJitClose(context);
    }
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
#include <stdio.h>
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

    layout!(PH_ONLINE_JIT_CREATE_FLAGS, AsULong);
    layout!(PH_ONLINE_JIT_COMPILE_FLAGS, AsULong);
    layout!(PH_ONLINE_JIT_CUDA_SOURCE_FLAGS, AsULong);
    layout!(PH_ONLINE_JIT_BEST_GRAPH_FLAGS, AsULong);
    layout!(PH_ONLINE_JIT_CUDA_PTX_FLAGS, AsULong);
    layout!(PH_ONLINE_JIT_CUDA_BUILD_FLAGS, AsULong);
    layout!(PH_ONLINE_JIT_CPU_AFFINITY_FLAGS, AsULong);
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
        PH_ONLINE_JIT_CUDA_PTX_OPTIONS,
        SizeOfStruct,
        Flags,
        TargetSmMajor,
        TargetSmMinor,
        ItemsPerThread,
        Reserved,
        SymbolPrefix,
        TableDataDeviceVa,
        OrderedKeysDeviceVa,
    );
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
    );
    layout!(
        PH_ONLINE_JIT_CUDA_BUILD_OPTIONS,
        SizeOfStruct,
        Flags,
        BaseSeed,
        Stream,
        Resource,
        HostControl,
        OrderedKeys,
        SlotToRowId,
    );
    layout!(
        PH_ONLINE_JIT_CPU_AFFINITY_INFO,
        SizeOfStruct,
        Flags,
        WorkingSetSizeInBytes,
        RecommendedGroupMask,
        RecommendedCpuId,
        RecommendedProcessorGroup,
        RecommendedGroupProcessorIndex,
        Reserved,
        PermittedCpuCount,
        RecommendedMatchingCpuCount,
        L1DataCacheSizeInBytes,
        L2MaxCoreSizeInBytes,
        L3MinSliceSizeInBytes,
        L3MaxSliceSizeInBytes,
        RecommendedL3SizeInBytes,
        Reserved2,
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
        PH_ONLINE_JIT_METRICS_ALGORITHM_PILOT_MPHF,
        PH_ONLINE_JIT_HASH_ABI_VERSION,
        PH_ONLINE_JIT_CPU_DEFAULT_MAX_SOLVE_ATTEMPTS,
        PH_ONLINE_JIT_CUDA_DEFAULT_MAX_SOLVE_ATTEMPTS,
        PH_ONLINE_JIT_E_MAXIMUM_SOLVE_ATTEMPTS_REACHED,
        PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED,
        PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE,
        PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS,
        PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX,
        PH_ONLINE_JIT_CUDA_DOWNSIZE_WIDE,
    );

    #[cfg(perfecthash_pilot_projection)]
    check!(
        "PH_ONLINE_JIT_PILOT_FOLD_MULTIPLIER",
        format_args!("{PH_ONLINE_JIT_PILOT_FOLD_MULTIPLIER}ULL")
    );
    check!(
        "PH_ONLINE_JIT_TAG8(UINT64_MAX)",
        PH_ONLINE_JIT_TAG8(u64::MAX)
    );

    // Bitfield reads are not constant expressions in C. Run the checks
    // in a standalone C program built by this test, never by build.rs.
    source.push_str("int\nmain(\n    void\n    )\n{\n");
    macro_rules! bits {
        ($ty:ident, $($(#[$attr:meta])* $field:ident => $flag:ident),+ $(,)?) => {
            $(
                $(#[$attr])*
                writeln!(
                    source,
                    r#"    {{
        {0} Flags = {{ 0 }};
        Flags.{1} = 1;
        if (Flags.AsULong != {2}) {{
            fprintf(stderr, "{0}.{1} mismatch\n");
            return 1;
        }}
    }}"#,
                    stringify!($ty),
                    stringify!($field),
                    $ty::$flag.AsULong,
                ).unwrap();
            )+
        };
    }
    bits!(
        PH_ONLINE_JIT_CREATE_FLAGS,
        SortKeys => SORT_KEYS,
        PreserveKeyOrder => PRESERVE_KEY_ORDER,
        KeysAreSorted => KEYS_ARE_SORTED,
        NoAssigned16 => NO_ASSIGNED16,
        Bipartite => BIPARTITE,
        FastRange => FAST_RANGE,
        CompactPilot => COMPACT_PILOT,
        DisableOddSeeds => DISABLE_ODD_SEEDS,
        CudaSolve => CUDA_SOLVE,
        #[cfg(perfecthash_cache_skew)]
        CacheSkew => CACHE_SKEW,
        #[cfg(perfecthash_cache_skew)]
        DisableCacheSkew => DISABLE_CACHE_SKEW,
        #[cfg(perfecthash_large_pages)]
        LargePages => LARGE_PAGES,
        #[cfg(perfecthash_large_pages)]
        DisableLargePages => DISABLE_LARGE_PAGES,
        #[cfg(perfecthash_pilot_projection)]
        PilotTryLow64 => PILOT_TRY_LOW64,
        #[cfg(perfecthash_pilot_projection)]
        PilotTryFold => PILOT_TRY_FOLD,
        #[cfg(perfecthash_pilot_aes)]
        PilotAes => PILOT_AES,
    );
    bits!(
        PH_ONLINE_JIT_COMPILE_FLAGS,
        StrictVectorWidth => STRICT_VECTOR_WIDTH,
        PrefetchBatch => PREFETCH_BATCH,
        DeepPrefetchBatch => DEEP_PREFETCH_BATCH,
    );
    bits!(
        PH_ONLINE_JIT_CUDA_SOURCE_FLAGS,
        OmitKernels => OMIT_KERNELS,
        OmitTableData => OMIT_TABLE_DATA,
    );
    bits!(
        PH_ONLINE_JIT_BEST_GRAPH_FLAGS,
        FixedAttempts => FIXED_ATTEMPTS,
        TuneBestGraph => TUNE_BEST_GRAPH,
        TuneWithScore => TUNE_WITH_SCORE,
        Shortlist5 => SHORTLIST_5,
    );
    bits!(
        PH_ONLINE_JIT_CUDA_PTX_FLAGS,
        OmitKernels => OMIT_KERNELS,
        BakeDevicePointers => BAKE_DEVICE_POINTERS,
        StreamIo => STREAM_IO,
        CheckMembership => CHECK_MEMBERSHIP,
        Parameterized => PARAMETERIZED,
        DirectOnly => DIRECT_ONLY,
    );
    bits!(
        PH_ONLINE_JIT_CUDA_BUILD_FLAGS,
        OrderedKeys => ORDERED_KEYS,
        SlotToRowId => SLOT_TO_ROW_ID,
    );
    bits!(
        PH_ONLINE_JIT_CPU_AFFINITY_FLAGS,
        HasRecommendation => HAS_RECOMMENDATION,
        AsymmetricL3 => ASYMMETRIC_L3,
        PreferLargeL3 => PREFER_LARGE_L3,
    );
    source.push_str("    return 0;\n}\n");

    let out = Path::new(env!("OUT_DIR"));
    let path = out.join("abi.c");
    let exe = out.join(format!("abi-check{}", std::env::consts::EXE_SUFFIX));
    std::fs::write(&path, source).unwrap();
    let target = env!("PERFECTHASH_TARGET");
    let compiler = cc::Build::new()
        .cargo_metadata(false)
        .host(target)
        .target(target)
        .out_dir(out)
        .opt_level(0)
        .std("c11")
        .include(env!("PERFECTHASH_HEADER_DIR"))
        .get_compiler();
    let mut build = compiler.to_command();
    build.current_dir(out).arg(&path);
    if compiler.is_like_msvc() {
        build.arg(format!("/Fe{}", exe.display()));
    } else {
        build.arg("-o").arg(&exe);
    }
    assert!(
        build.status().unwrap().success(),
        "OnlineJit ABI mismatch or C compiler error"
    );
    assert!(std::process::Command::new(&exe).status().unwrap().success());
}
