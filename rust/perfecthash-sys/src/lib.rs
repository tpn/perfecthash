// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

//! Raw bindings to the host API in `PerfectHashOnlineJit.h`.
//!
//! Functions returning `i32` report an HRESULT. Check it before using any
//! outputs. Keep contexts alive through the release of all their tables.
//! Finish all lookups before recompiling or releasing a table. Callers are
//! responsible for the allocation, alignment, lengths and lifetimes of
//! buffers passed to these functions. See the C header for each contract.
//!
//! The bundled build limits CHM construction to one solver to avoid races
//! on shared graph state. Apply the same limit with external SDKs and use
//! a Windows SDK that synchronizes the coordinator and solver stop flag.
//! This limit does not apply to concurrent queries.
//!
//! The bundled build clears thread-local state on every CHM creation
//! failure. With an affected external SDK, isolate CHM creation on a fresh
//! thread and join it before cleanup on another thread. Early failures in
//! those SDKs can leave a dangling thread-local pointer. The safe crate
//! handles this isolation automatically.
//!
//! The separate device-only API provided by PerfectHashCuda is excluded.

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]

use core::ffi::{c_char, c_void};
use core::marker::{PhantomData, PhantomPinned};

// Cargo can keep multiple native build variants in the same deps
// directory. Give rustc distinct crate hashes even when only the native
// objects differ. Otherwise a transitive dependency can pick up an old
// rlib compiled with different linker flags. Direct ABI probes need no
// Cargo environment.
const _: Option<&str> = option_env!("OUT_DIR");

/// Whether this library uses the bundled native build with its host adaptations.
pub const BUNDLED: bool = cfg!(perfecthash_bundled);

/// An opaque handle obtained from [`PhOnlineJitOpen`].
#[repr(C)]
pub struct PH_ONLINE_JIT_CONTEXT {
    _private: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// An opaque table owned by the caller until [`PhOnlineJitReleaseTable`].
#[repr(C)]
pub struct PH_ONLINE_JIT_TABLE {
    _private: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// Accept the full C enum representation, including future values.
pub type PH_ONLINE_JIT_HASH_FUNCTION = u32;
pub const PhOnlineJitHashMultiplyShiftR: PH_ONLINE_JIT_HASH_FUNCTION = 0;
pub const PhOnlineJitHashMultiplyShiftRX: PH_ONLINE_JIT_HASH_FUNCTION = 1;
pub const PhOnlineJitHashMulshrolate2RX: PH_ONLINE_JIT_HASH_FUNCTION = 2;
pub const PhOnlineJitHashMulshrolate4RX: PH_ONLINE_JIT_HASH_FUNCTION = 3;
pub const PhOnlineJitHashXorShiftMultiplyRX: PH_ONLINE_JIT_HASH_FUNCTION = 4;
pub const PhOnlineJitHashMultiplyXorShiftMultiplyRX: PH_ONLINE_JIT_HASH_FUNCTION = 5;

pub type PH_ONLINE_JIT_BACKEND = u32;
pub const PhOnlineJitBackendAuto: PH_ONLINE_JIT_BACKEND = 0;
pub const PhOnlineJitBackendRawDogJit: PH_ONLINE_JIT_BACKEND = 1;
pub const PhOnlineJitBackendLlvmJit: PH_ONLINE_JIT_BACKEND = 2;

pub type PH_ONLINE_JIT_MAX_ISA = u32;
pub const PhOnlineJitMaxIsaAuto: PH_ONLINE_JIT_MAX_ISA = 0;
pub const PhOnlineJitMaxIsaAvx: PH_ONLINE_JIT_MAX_ISA = 1;
pub const PhOnlineJitMaxIsaAvx2: PH_ONLINE_JIT_MAX_ISA = 2;
pub const PhOnlineJitMaxIsaAvx512: PH_ONLINE_JIT_MAX_ISA = 3;
pub const PhOnlineJitMaxIsaNeon: PH_ONLINE_JIT_MAX_ISA = 4;
pub const PhOnlineJitMaxIsaSve: PH_ONLINE_JIT_MAX_ISA = 5;
pub const PhOnlineJitMaxIsaSve2: PH_ONLINE_JIT_MAX_ISA = 6;

pub const PH_ONLINE_JIT_CREATE_FLAG_SORT_KEYS: u32 = 1 << 0;
pub const PH_ONLINE_JIT_CREATE_FLAG_PRESERVE_KEY_ORDER: u32 = 1 << 1;
pub const PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED: u32 = 1 << 2;
pub const PH_ONLINE_JIT_CREATE_FLAG_NO_ASSIGNED16: u32 = 1 << 3;
pub const PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE: u32 = 1 << 4;
pub const PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE: u32 = 1 << 5;
pub const PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT: u32 = 1 << 6;
pub const PH_ONLINE_JIT_CREATE_FLAG_DISABLE_ODD_SEEDS: u32 = 1 << 7;
pub const PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE: u32 = 1 << 8;
#[cfg(perfecthash_cache_skew)]
pub const PH_ONLINE_JIT_CREATE_FLAG_CACHE_SKEW: u32 = 1 << 10;
#[cfg(perfecthash_cache_skew)]
pub const PH_ONLINE_JIT_CREATE_FLAG_DISABLE_CACHE_SKEW: u32 = 1 << 11;
#[cfg(perfecthash_large_pages)]
pub const PH_ONLINE_JIT_CREATE_FLAG_LARGE_PAGES: u32 = 1 << 12;
#[cfg(perfecthash_large_pages)]
pub const PH_ONLINE_JIT_CREATE_FLAG_DISABLE_LARGE_PAGES: u32 = 1 << 13;
#[cfg(perfecthash_pilot_projection)]
pub const PH_ONLINE_JIT_CREATE_FLAG_PILOT_TRY_LOW64: u32 = 1 << 14;
#[cfg(perfecthash_pilot_projection)]
pub const PH_ONLINE_JIT_CREATE_FLAG_PILOT_TRY_FOLD: u32 = 1 << 15;
#[cfg(perfecthash_pilot_aes)]
pub const PH_ONLINE_JIT_CREATE_FLAG_PILOT_AES: u32 = 1 << 16;
#[cfg(perfecthash_pilot_projection)]
pub const PH_ONLINE_JIT_PILOT_FOLD_MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;
pub const PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH: u32 = 1 << 0;
pub const PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH: u32 = 1 << 1;
pub const PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH: u32 = 1 << 2;
pub const PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_KERNELS: u32 = 1 << 0;
pub const PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_TABLE_DATA: u32 = 1 << 1;
pub const PH_ONLINE_JIT_CUDA_PTX_FLAG_OMIT_KERNELS: u32 = 1 << 0;
pub const PH_ONLINE_JIT_CUDA_PTX_FLAG_BAKE_DEVICE_POINTERS: u32 = 1 << 1;
pub const PH_ONLINE_JIT_CUDA_PTX_FLAG_STREAM_IO: u32 = 1 << 2;
pub const PH_ONLINE_JIT_CUDA_PTX_FLAG_CHECK_MEMBERSHIP: u32 = 1 << 3;
pub const PH_ONLINE_JIT_CUDA_PTX_FLAG_PARAMETERIZED: u32 = 1 << 4;
pub const PH_ONLINE_JIT_CUDA_PTX_FLAG_DIRECT_ONLY: u32 = 1 << 5;
pub const PH_ONLINE_JIT_METRICS_ALGORITHM_PILOT_MPHF: u32 = 100;
pub const PH_ONLINE_JIT_HASH_ABI_VERSION: u32 = 3;
pub const PH_ONLINE_JIT_CPU_DEFAULT_MAX_SOLVE_ATTEMPTS: u32 = 4096;
pub const PH_ONLINE_JIT_CUDA_DEFAULT_MAX_SOLVE_ATTEMPTS: u32 = 128;
pub const PH_ONLINE_JIT_E_MAXIMUM_SOLVE_ATTEMPTS_REACHED: i32 = 0xE0040082u32 as i32;
pub const PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED: i32 = 0xE004041Fu32 as i32;
pub const PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE: u32 = 0;
pub const PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS: u32 = 1;
pub const PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX: u32 = 2;
pub const PH_ONLINE_JIT_CUDA_DOWNSIZE_WIDE: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PH_ONLINE_JIT_TABLE_INFO {
    pub KeySizeInBytes: u32,
    pub OriginalKeySizeInBytes: u32,
    pub AssignedElementSizeInBytes: u32,
    pub HashFunctionId: u32,
    pub MaskFunctionId: u32,
    pub HashMask: u32,
    pub IndexMask: u32,
    pub Seed1: u32,
    pub Seed2: u32,
    pub Seed3: u32,
    pub Seed4: u32,
    pub Seed5: u32,
    pub NumberOfKeys: u64,
    pub NumberOfTableElements: u64,
    pub DownsizeBitmap: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PH_KEY128 {
    pub Low: u64,
    pub High: u64,
}
pub type PPH_KEY128 = *mut PH_KEY128;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PH_DOWNSIZE_PLAN128 {
    pub Mask: PH_KEY128,
    pub Seed: u64,
    pub LowBits: u32,
    pub OutputBits: u32,
}
pub type PPH_DOWNSIZE_PLAN128 = *mut PH_DOWNSIZE_PLAN128;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PH_ONLINE_JIT_CUDA_PTX_OPTIONS {
    pub SizeOfStruct: u32,
    pub Flags: u32,
    pub TargetSmMajor: u32,
    pub TargetSmMinor: u32,
    pub ItemsPerThread: u32,
    pub Reserved: u32,
    pub SymbolPrefix: *const c_char,
    pub TableDataDeviceVa: u64,
    pub OrderedKeysDeviceVa: u64,
}
pub type PPH_ONLINE_JIT_CUDA_PTX_OPTIONS = *mut PH_ONLINE_JIT_CUDA_PTX_OPTIONS;

impl Default for PH_ONLINE_JIT_CUDA_PTX_OPTIONS {
    fn default() -> Self {
        Self {
            SizeOfStruct: 0,
            Flags: 0,
            TargetSmMajor: 0,
            TargetSmMinor: 0,
            ItemsPerThread: 0,
            Reserved: 0,
            SymbolPrefix: core::ptr::null(),
            TableDataDeviceVa: 0,
            OrderedKeysDeviceVa: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR {
    pub SizeOfStruct: u32,
    pub Flags: u32,
    pub Info: PH_ONLINE_JIT_TABLE_INFO,
    pub TableDataSizeInBytes: u64,
    pub SecondOffset: u32,
    pub NumParts: u32,
    pub SlotsPerPart: u32,
    pub RemapCount: u32,
    pub DownsizeMode: u16,
    pub HashAbiVersion: u16,
    pub RunCount: u32,
    pub RunShift: [u32; 4],
    pub RunMask: [u32; 4],
    pub MoveMask: [u64; 6],
}
pub type PPH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR = *mut PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PH_ONLINE_JIT_TABLE_METRICS {
    pub SizeOfStruct: u32,
    pub AlgorithmId: u32,
    pub HashFunctionId: u32,
    pub MaskFunctionId: u32,
    pub AssignedElementSizeInBytes: u32,
    pub Flags: u32,
    pub NumberOfKeys: u64,
    pub NumberOfTableElements: u64,
    pub TableDataSizeInBytes: u64,
    pub NumberOfAttempts: u64,
    pub NumberOfFailedAttempts: u64,
    pub NumberOfSolutionsFound: u64,
}

pub const PH_ONLINE_JIT_CPU_AFFINITY_FLAG_HAS_RECOMMENDATION: u32 = 1 << 0;
pub const PH_ONLINE_JIT_CPU_AFFINITY_FLAG_ASYMMETRIC_L3: u32 = 1 << 1;
pub const PH_ONLINE_JIT_CPU_AFFINITY_FLAG_PREFER_LARGE_L3: u32 = 1 << 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PH_ONLINE_JIT_CPU_AFFINITY_INFO {
    pub SizeOfStruct: u32,
    pub Flags: u32,
    pub WorkingSetSizeInBytes: u64,
    pub RecommendedGroupMask: u64,
    pub RecommendedCpuId: u32,
    pub RecommendedProcessorGroup: u16,
    pub RecommendedGroupProcessorIndex: u8,
    pub Reserved: u8,
    pub PermittedCpuCount: u32,
    pub RecommendedMatchingCpuCount: u32,
    pub L1DataCacheSizeInBytes: u32,
    pub L2MaxCoreSizeInBytes: u32,
    pub L3MinSliceSizeInBytes: u32,
    pub L3MaxSliceSizeInBytes: u32,
    pub RecommendedL3SizeInBytes: u32,
    pub Reserved2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PH_ONLINE_JIT_ENTRY32 {
    pub Key: u32,
    pub Row: u32,
}
pub type PPH_ONLINE_JIT_ENTRY32 = *mut PH_ONLINE_JIT_ENTRY32;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PH_ONLINE_JIT_ENTRY64 {
    pub Key: u64,
    pub Row: u32,
    pub Reserved: u32,
}
pub type PPH_ONLINE_JIT_ENTRY64 = *mut PH_ONLINE_JIT_ENTRY64;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PH_ONLINE_JIT_VERIFY {
    pub SizeOfStruct: u32,
    pub Reserved: u32,
    pub NumberOfSlots: usize,
    pub Keys: *const c_void,
    pub Rows: *const u32,
    pub Entries: *const c_void,
    pub Tags: *const u8,
}
pub type PPH_ONLINE_JIT_VERIFY = *mut PH_ONLINE_JIT_VERIFY;

impl Default for PH_ONLINE_JIT_VERIFY {
    fn default() -> Self {
        Self {
            SizeOfStruct: 0,
            Reserved: 0,
            NumberOfSlots: 0,
            Keys: core::ptr::null(),
            Rows: core::ptr::null(),
            Entries: core::ptr::null(),
            Tags: core::ptr::null(),
        }
    }
}

/// The header's inline fold for a seeded 128-bit projection.
pub const fn PhFoldKey128(Key: PH_KEY128, Seed: u64) -> u64 {
    let mut value = Key.High ^ Seed;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value ^= Key.Low;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// Compute a verification tag. Zero-extend 32-bit keys before calling.
pub const fn PH_ONLINE_JIT_TAG8(Key: u64) -> u8 {
    (Key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8
}

unsafe extern "C" {
    pub fn PhOnlineJitGetHashAbiVersion() -> u32;
    pub fn PhOnlineJitOpen(ContextPointer: *mut *mut PH_ONLINE_JIT_CONTEXT) -> i32;
    pub fn PhOnlineJitClose(Context: *mut PH_ONLINE_JIT_CONTEXT);
    pub fn PhOnlineJitSetMaxConcurrency(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        MaxConcurrency: u32,
    ) -> i32;
    pub fn PhOnlineJitSetMaxSolveAttempts(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        MaxSolveAttempts: u32,
    ) -> i32;
    pub fn PhOnlineJitSetCudaSolveOptions(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        DeviceOrdinal: i32,
        CuConcurrency: u32,
        MaxSolveAttempts: u32,
    ) -> i32;
    #[cfg(perfecthash_fast_range_options)]
    pub fn PhOnlineJitSetFastRangeOptions(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        Bank1Ratio: f64,
        Bank2Ratio: f64,
        Preset: u32,
    ) -> i32;
    pub fn PhOnlineJitSetDeterministicRngSeed(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        RngSeed: u64,
        Enabled: u32,
    ) -> i32;
    pub fn PhOnlineJitSetCreateSeeds(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        Seeds: *const u32,
        SeedCount: u32,
    ) -> i32;
    pub fn PhOnlineJitCreateTable32(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        HashFunction: PH_ONLINE_JIT_HASH_FUNCTION,
        Keys: *const u32,
        NumberOfKeys: u64,
        TablePointer: *mut *mut PH_ONLINE_JIT_TABLE,
    ) -> i32;
    pub fn PhOnlineJitCreateTable32Ex(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        HashFunction: PH_ONLINE_JIT_HASH_FUNCTION,
        Keys: *const u32,
        NumberOfKeys: u64,
        Flags: u32,
        TablePointer: *mut *mut PH_ONLINE_JIT_TABLE,
    ) -> i32;
    pub fn PhOnlineJitCreateTable64(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        HashFunction: PH_ONLINE_JIT_HASH_FUNCTION,
        Keys: *const u64,
        NumberOfKeys: u64,
        TablePointer: *mut *mut PH_ONLINE_JIT_TABLE,
    ) -> i32;
    pub fn PhOnlineJitCreateTable64Ex(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        HashFunction: PH_ONLINE_JIT_HASH_FUNCTION,
        Keys: *const u64,
        NumberOfKeys: u64,
        Flags: u32,
        TablePointer: *mut *mut PH_ONLINE_JIT_TABLE,
    ) -> i32;
    pub fn PhDownsizeKeys128(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        Keys: *const PH_KEY128,
        NumberOfKeys: u64,
        OutputBits: u32,
        Plan: *mut PH_DOWNSIZE_PLAN128,
        Projected: *mut c_void,
    ) -> i32;
    pub fn PhOnlineJitCreateTable128(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        HashFunction: PH_ONLINE_JIT_HASH_FUNCTION,
        Keys: *const PH_KEY128,
        NumberOfKeys: u64,
        TablePointer: *mut *mut PH_ONLINE_JIT_TABLE,
    ) -> i32;
    pub fn PhOnlineJitCreateTable128Ex(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        HashFunction: PH_ONLINE_JIT_HASH_FUNCTION,
        Keys: *const PH_KEY128,
        NumberOfKeys: u64,
        Flags: u32,
        TablePointer: *mut *mut PH_ONLINE_JIT_TABLE,
    ) -> i32;
    pub fn PhOnlineJitGetDownsizePlan128(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Plan: *mut PH_DOWNSIZE_PLAN128,
    ) -> i32;
    /// Index a known member. Use [`PhOnlineJitFind128`] to check membership.
    #[cfg(perfecthash_index128)]
    pub fn PhOnlineJitIndex128(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Key: PH_KEY128,
        Index: *mut u32,
    ) -> i32;
    /// Index known members using disjoint input and output buffers.
    #[cfg(perfecthash_index128_batch)]
    pub fn PhOnlineJitIndex128Batch(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const PH_KEY128,
        NumberOfKeys: usize,
        Indexes: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitFind128(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Key: PH_KEY128,
        Index: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitFind128Batch(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const PH_KEY128,
        NumberOfKeys: usize,
        Indexes: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitCompileTable(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        Table: *mut PH_ONLINE_JIT_TABLE,
        Backend: PH_ONLINE_JIT_BACKEND,
        VectorWidth: u32,
        JitMaxIsa: PH_ONLINE_JIT_MAX_ISA,
    ) -> i32;
    pub fn PhOnlineJitCompileTableEx(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        Table: *mut PH_ONLINE_JIT_TABLE,
        Backend: PH_ONLINE_JIT_BACKEND,
        VectorWidth: u32,
        JitMaxIsa: PH_ONLINE_JIT_MAX_ISA,
        Flags: u32,
        EffectiveBackend: *mut PH_ONLINE_JIT_BACKEND,
        EffectiveVectorWidth: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitGetCudaSource(
        Table: *mut PH_ONLINE_JIT_TABLE,
        SourceText: *mut *mut c_char,
        SourceSize: *mut usize,
    ) -> i32;
    pub fn PhOnlineJitGetCudaSourceEx(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Flags: u32,
        SourceText: *mut *mut c_char,
        SourceSize: *mut usize,
    ) -> i32;
    pub fn PhOnlineJitFreeCudaSource(SourceText: *mut c_char);
    pub fn PhOnlineJitGetCudaPtxSupportedFlags() -> u32;
    pub fn PhOnlineJitGetCudaPtxEx(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Options: *const PH_ONLINE_JIT_CUDA_PTX_OPTIONS,
        PtxText: *mut *mut c_char,
        PtxSize: *mut usize,
    ) -> i32;
    pub fn PhOnlineJitFreeCudaPtx(PtxText: *mut c_char);
    pub fn PhOnlineJitGetCudaTableData(
        Table: *mut PH_ONLINE_JIT_TABLE,
        TableData: *mut *mut c_void,
        TableDataSize: *mut usize,
        TableDataElementSize: *mut u32,
        NumberOfTableElements: *mut usize,
    ) -> i32;
    pub fn PhOnlineJitFreeCudaTableData(TableData: *mut c_void);
    pub fn PhOnlineJitGetCudaTableDescriptor(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Descriptor: *mut PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR,
    ) -> i32;
    #[cfg(perfecthash_pilot_import)]
    pub fn PhOnlineJitImportCompactPilot(
        Descriptor: *const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR,
        TableData: *const c_void,
        TableDataSize: usize,
        TablePointer: *mut *mut PH_ONLINE_JIT_TABLE,
    ) -> i32;
    pub fn PhOnlineJitGetTableInfo(
        Table: *mut PH_ONLINE_JIT_TABLE,
        TableInfo: *mut PH_ONLINE_JIT_TABLE_INFO,
    ) -> i32;
    pub fn PhOnlineJitGetTableMetrics(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Metrics: *mut PH_ONLINE_JIT_TABLE_METRICS,
    ) -> i32;
    pub fn PhOnlineGetRawTableMetrics(
        RawPerfectHashTable: *mut c_void,
        Metrics: *mut PH_ONLINE_JIT_TABLE_METRICS,
    ) -> i32;
    #[cfg(perfecthash_cpu_affinity)]
    pub fn PhOnlineJitQueryRecommendedCpuAffinityForSize(
        WorkingSetSizeInBytes: u64,
        AffinityInfo: *mut PH_ONLINE_JIT_CPU_AFFINITY_INFO,
    ) -> i32;
    #[cfg(perfecthash_cpu_affinity)]
    pub fn PhOnlineJitGetTableRecommendedCpuAffinity(
        Table: *const PH_ONLINE_JIT_TABLE,
        AffinityInfo: *mut PH_ONLINE_JIT_CPU_AFFINITY_INFO,
    ) -> i32;
    pub fn PhOnlineCreateRawTableWithConcurrency(
        RawPerfectHashOnline: *mut c_void,
        AlgorithmId: u32,
        HashFunctionId: u32,
        MaskFunctionId: u32,
        KeySizeInBytes: u32,
        NumberOfKeys: u64,
        KeysArray: *mut c_void,
        KeysLoadFlags: *mut c_void,
        TableCreateFlags: *mut c_void,
        TableCreateParameters: *mut c_void,
        MaximumConcurrency: u32,
        RawPerfectHashTablePointer: *mut *mut c_void,
    ) -> i32;
    pub fn PhOnlineJitIndex32(Table: *mut PH_ONLINE_JIT_TABLE, Key: u32, Index: *mut u32) -> i32;
    pub fn PhOnlineJitIndex64(Table: *mut PH_ONLINE_JIT_TABLE, Key: u64, Index: *mut u32) -> i32;
    pub fn PhOnlineJitIndex32x2(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const u32,
        Indexes: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitFind64(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Key: u64,
        OrderedKeys: *const u64,
        Index: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitIndex32x4(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const u32,
        Indexes: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitIndex32x8(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const u32,
        Indexes: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitIndex32x16(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const u32,
        Indexes: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitIndex32Batch(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const u32,
        NumberOfKeys: usize,
        Indexes: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitIndex64Batch(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const u64,
        NumberOfKeys: usize,
        Indexes: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitIndex32BatchPrefetch(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const u32,
        NumberOfKeys: usize,
        Indexes: *mut u32,
    ) -> i32;
    #[cfg(perfecthash_streaming)]
    pub fn PhOnlineJitIndex32BatchStreaming(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const u32,
        NumberOfKeys: usize,
        Indexes: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitIndex64BatchPrefetch(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const u64,
        NumberOfKeys: usize,
        Indexes: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitLookupExact32(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const u32,
        NumberOfKeys: usize,
        Verify: *const PH_ONLINE_JIT_VERIFY,
        Rows: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitLookupExact64(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const u64,
        NumberOfKeys: usize,
        Verify: *const PH_ONLINE_JIT_VERIFY,
        Rows: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitReleaseTable(Table: *mut PH_ONLINE_JIT_TABLE);
}
