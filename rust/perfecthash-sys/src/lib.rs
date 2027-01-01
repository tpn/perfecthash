// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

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
//! Check [`PhOnlineJitGetHashAbiVersion`] against [`PH_ONLINE_JIT_HASH_ABI_VERSION`]
//! before using any flag pointers. A null input pointer selects all-zero flags.
//! Combine constants from the same group with `|` and pass a reference.
//! The separate device-only functions provided by PerfectHashCuda are excluded.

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

// Rust has no native bitfields. Mirror the C union through its unsigned
// word and keep each group distinct, including across FFI calls.
/// Table creation and the layout reported by descriptors and metrics.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PH_ONLINE_JIT_CREATE_FLAGS {
    pub AsULong: u32,
}
pub type PPH_ONLINE_JIT_CREATE_FLAGS = *mut PH_ONLINE_JIT_CREATE_FLAGS;
pub type PCPH_ONLINE_JIT_CREATE_FLAGS = *const PH_ONLINE_JIT_CREATE_FLAGS;

impl PH_ONLINE_JIT_CREATE_FLAGS {
    pub const SORT_KEYS: Self = Self { AsULong: 1 << 0 };
    pub const PRESERVE_KEY_ORDER: Self = Self { AsULong: 1 << 1 };
    pub const KEYS_ARE_SORTED: Self = Self { AsULong: 1 << 2 };
    pub const NO_ASSIGNED16: Self = Self { AsULong: 1 << 3 };
    pub const BIPARTITE: Self = Self { AsULong: 1 << 4 };
    pub const FAST_RANGE: Self = Self { AsULong: 1 << 5 };
    pub const COMPACT_PILOT: Self = Self { AsULong: 1 << 6 };
    pub const DISABLE_ODD_SEEDS: Self = Self { AsULong: 1 << 7 };
    pub const CUDA_SOLVE: Self = Self { AsULong: 1 << 8 };
    #[cfg(perfecthash_cache_skew)]
    pub const CACHE_SKEW: Self = Self { AsULong: 1 << 10 };
    #[cfg(perfecthash_cache_skew)]
    pub const DISABLE_CACHE_SKEW: Self = Self { AsULong: 1 << 11 };
    #[cfg(perfecthash_large_pages)]
    pub const LARGE_PAGES: Self = Self { AsULong: 1 << 12 };
    #[cfg(perfecthash_large_pages)]
    pub const DISABLE_LARGE_PAGES: Self = Self { AsULong: 1 << 13 };
    #[cfg(perfecthash_pilot_projection)]
    pub const PILOT_TRY_LOW64: Self = Self { AsULong: 1 << 14 };
    #[cfg(perfecthash_pilot_projection)]
    pub const PILOT_TRY_FOLD: Self = Self { AsULong: 1 << 15 };
    #[cfg(perfecthash_pilot_aes)]
    pub const PILOT_AES: Self = Self { AsULong: 1 << 16 };
}

/// Vector width and batch prefetch settings for JIT compilation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PH_ONLINE_JIT_COMPILE_FLAGS {
    pub AsULong: u32,
}
pub type PPH_ONLINE_JIT_COMPILE_FLAGS = *mut PH_ONLINE_JIT_COMPILE_FLAGS;
pub type PCPH_ONLINE_JIT_COMPILE_FLAGS = *const PH_ONLINE_JIT_COMPILE_FLAGS;

impl PH_ONLINE_JIT_COMPILE_FLAGS {
    pub const STRICT_VECTOR_WIDTH: Self = Self { AsULong: 1 << 0 };
    pub const PREFETCH_BATCH: Self = Self { AsULong: 1 << 1 };
    pub const DEEP_PREFETCH_BATCH: Self = Self { AsULong: 1 << 2 };
}

/// Parts to omit from generated CUDA source.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PH_ONLINE_JIT_CUDA_SOURCE_FLAGS {
    pub AsULong: u32,
}
pub type PPH_ONLINE_JIT_CUDA_SOURCE_FLAGS = *mut PH_ONLINE_JIT_CUDA_SOURCE_FLAGS;
pub type PCPH_ONLINE_JIT_CUDA_SOURCE_FLAGS = *const PH_ONLINE_JIT_CUDA_SOURCE_FLAGS;

impl PH_ONLINE_JIT_CUDA_SOURCE_FLAGS {
    pub const OMIT_KERNELS: Self = Self { AsULong: 1 << 0 };
    pub const OMIT_TABLE_DATA: Self = Self { AsULong: 1 << 1 };
}

/// Search and tuning options for CHM table creation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PH_ONLINE_JIT_BEST_GRAPH_FLAGS {
    pub AsULong: u32,
}
pub type PPH_ONLINE_JIT_BEST_GRAPH_FLAGS = *mut PH_ONLINE_JIT_BEST_GRAPH_FLAGS;
pub type PCPH_ONLINE_JIT_BEST_GRAPH_FLAGS = *const PH_ONLINE_JIT_BEST_GRAPH_FLAGS;

impl PH_ONLINE_JIT_BEST_GRAPH_FLAGS {
    pub const FIXED_ATTEMPTS: Self = Self { AsULong: 1 << 0 };
    pub const TUNE_BEST_GRAPH: Self = Self { AsULong: 1 << 1 };
    pub const TUNE_WITH_SCORE: Self = Self { AsULong: 1 << 2 };
    pub const SHORTLIST_5: Self = Self { AsULong: 1 << 3 };
}

/// PTX generation options and supported features.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PH_ONLINE_JIT_CUDA_PTX_FLAGS {
    pub AsULong: u32,
}
pub type PPH_ONLINE_JIT_CUDA_PTX_FLAGS = *mut PH_ONLINE_JIT_CUDA_PTX_FLAGS;
pub type PCPH_ONLINE_JIT_CUDA_PTX_FLAGS = *const PH_ONLINE_JIT_CUDA_PTX_FLAGS;

impl PH_ONLINE_JIT_CUDA_PTX_FLAGS {
    pub const OMIT_KERNELS: Self = Self { AsULong: 1 << 0 };
    pub const BAKE_DEVICE_POINTERS: Self = Self { AsULong: 1 << 1 };
    pub const STREAM_IO: Self = Self { AsULong: 1 << 2 };
    pub const CHECK_MEMBERSHIP: Self = Self { AsULong: 1 << 3 };
    pub const PARAMETERIZED: Self = Self { AsULong: 1 << 4 };
    pub const DIRECT_ONLY: Self = Self { AsULong: 1 << 5 };
}

/// Optional outputs for a CUDA build.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PH_ONLINE_JIT_CUDA_BUILD_FLAGS {
    pub AsULong: u32,
}
pub type PPH_ONLINE_JIT_CUDA_BUILD_FLAGS = *mut PH_ONLINE_JIT_CUDA_BUILD_FLAGS;
pub type PCPH_ONLINE_JIT_CUDA_BUILD_FLAGS = *const PH_ONLINE_JIT_CUDA_BUILD_FLAGS;

impl PH_ONLINE_JIT_CUDA_BUILD_FLAGS {
    pub const ORDERED_KEYS: Self = Self { AsULong: 1 << 0 };
    pub const SLOT_TO_ROW_ID: Self = Self { AsULong: 1 << 1 };
}

/// Processor and cache recommendations returned by the host.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PH_ONLINE_JIT_CPU_AFFINITY_FLAGS {
    pub AsULong: u32,
}
pub type PPH_ONLINE_JIT_CPU_AFFINITY_FLAGS = *mut PH_ONLINE_JIT_CPU_AFFINITY_FLAGS;
pub type PCPH_ONLINE_JIT_CPU_AFFINITY_FLAGS = *const PH_ONLINE_JIT_CPU_AFFINITY_FLAGS;

impl PH_ONLINE_JIT_CPU_AFFINITY_FLAGS {
    pub const HAS_RECOMMENDATION: Self = Self { AsULong: 1 << 0 };
    pub const ASYMMETRIC_L3: Self = Self { AsULong: 1 << 1 };
    pub const PREFER_LARGE_L3: Self = Self { AsULong: 1 << 2 };
}

macro_rules! combine_flags {
    ($($ty:ident),+ $(,)?) => {
        $(
            impl core::ops::BitOr for $ty {
                type Output = Self;
                fn bitor(self, rhs: Self) -> Self {
                    Self { AsULong: self.AsULong | rhs.AsULong }
                }
            }
        )+
    };
}

combine_flags!(
    PH_ONLINE_JIT_CREATE_FLAGS,
    PH_ONLINE_JIT_COMPILE_FLAGS,
    PH_ONLINE_JIT_CUDA_SOURCE_FLAGS,
    PH_ONLINE_JIT_BEST_GRAPH_FLAGS,
    PH_ONLINE_JIT_CUDA_PTX_FLAGS,
    PH_ONLINE_JIT_CUDA_BUILD_FLAGS,
    PH_ONLINE_JIT_CPU_AFFINITY_FLAGS,
);

#[cfg(perfecthash_pilot_projection)]
pub const PH_ONLINE_JIT_PILOT_FOLD_MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;
pub const PH_ONLINE_JIT_METRICS_ALGORITHM_PILOT_MPHF: u32 = 100;
pub const PH_ONLINE_JIT_HASH_ABI_VERSION: u32 = 4;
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
    pub Flags: PH_ONLINE_JIT_CUDA_PTX_FLAGS,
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
            Flags: Default::default(),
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
    pub Flags: PH_ONLINE_JIT_CREATE_FLAGS,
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
pub struct PH_ONLINE_JIT_CUDA_MEMORY_RESOURCE {
    _private: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PH_ONLINE_JIT_CUDA_BUILD_OPTIONS {
    pub SizeOfStruct: u32,
    pub Flags: PH_ONLINE_JIT_CUDA_BUILD_FLAGS,
    pub BaseSeed: u64,
    pub Stream: *mut c_void,
    pub Resource: *const PH_ONLINE_JIT_CUDA_MEMORY_RESOURCE,
    pub HostControl: *mut u32,
    pub OrderedKeys: *mut c_void,
    pub SlotToRowId: *mut u32,
}

impl Default for PH_ONLINE_JIT_CUDA_BUILD_OPTIONS {
    fn default() -> Self {
        Self {
            SizeOfStruct: 0,
            Flags: Default::default(),
            BaseSeed: 0,
            Stream: core::ptr::null_mut(),
            Resource: core::ptr::null(),
            HostControl: core::ptr::null_mut(),
            OrderedKeys: core::ptr::null_mut(),
            SlotToRowId: core::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PH_ONLINE_JIT_TABLE_METRICS {
    pub SizeOfStruct: u32,
    pub AlgorithmId: u32,
    pub HashFunctionId: u32,
    pub MaskFunctionId: u32,
    pub AssignedElementSizeInBytes: u32,
    pub Flags: PH_ONLINE_JIT_CREATE_FLAGS,
    pub NumberOfKeys: u64,
    pub NumberOfTableElements: u64,
    pub TableDataSizeInBytes: u64,
    pub NumberOfAttempts: u64,
    pub NumberOfFailedAttempts: u64,
    pub NumberOfSolutionsFound: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PH_ONLINE_JIT_CPU_AFFINITY_INFO {
    pub SizeOfStruct: u32,
    pub Flags: PH_ONLINE_JIT_CPU_AFFINITY_FLAGS,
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
    pub fn PhOnlineJitSetBestGraphOptions32(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        BestCoverageType: u32,
        AttemptBudget: u32,
        BestGraphFlags: PCPH_ONLINE_JIT_BEST_GRAPH_FLAGS,
        KeysSubset: *const u32,
        KeysSubsetCount: u64,
    ) -> i32;
    pub fn PhOnlineJitSetBestGraphOptions64(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        BestCoverageType: u32,
        AttemptBudget: u32,
        BestGraphFlags: PCPH_ONLINE_JIT_BEST_GRAPH_FLAGS,
        KeysSubset: *const u64,
        KeysSubsetCount: u64,
    ) -> i32;
    pub fn PhOnlineJitClearBestGraphOptions(Context: *mut PH_ONLINE_JIT_CONTEXT) -> i32;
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
        Flags: PCPH_ONLINE_JIT_CREATE_FLAGS,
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
        Flags: PCPH_ONLINE_JIT_CREATE_FLAGS,
        TablePointer: *mut *mut PH_ONLINE_JIT_TABLE,
    ) -> i32;
    pub fn PhOnlineJitCreateTable32WithOutputs32(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        HashFunction: PH_ONLINE_JIT_HASH_FUNCTION,
        Keys: *const u32,
        NumberOfKeys: u64,
        Flags: PCPH_ONLINE_JIT_CREATE_FLAGS,
        Values: *const u32,
        TablePointer: *mut *mut PH_ONLINE_JIT_TABLE,
    ) -> i32;
    pub fn PhOnlineJitCreateTable64WithOutputs32(
        Context: *mut PH_ONLINE_JIT_CONTEXT,
        HashFunction: PH_ONLINE_JIT_HASH_FUNCTION,
        Keys: *const u64,
        NumberOfKeys: u64,
        Flags: PCPH_ONLINE_JIT_CREATE_FLAGS,
        Values: *const u32,
        TablePointer: *mut *mut PH_ONLINE_JIT_TABLE,
    ) -> i32;
    pub fn PhOnlineJitGetOutput32(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Key: u64,
        Value: *mut u32,
    ) -> i32;
    #[cfg(perfecthash_output32_batch)]
    pub fn PhOnlineJitGetOutput32BatchForKeys32(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const u32,
        NumberOfKeys: usize,
        Values: *mut u32,
    ) -> i32;
    #[cfg(perfecthash_output32_batch)]
    pub fn PhOnlineJitGetOutput32BatchForKeys64(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Keys: *const u64,
        NumberOfKeys: usize,
        Values: *mut u32,
    ) -> i32;
    pub fn PhOnlineJitGetOutputLabels32(
        Table: *mut PH_ONLINE_JIT_TABLE,
        Labels: *mut *const u32,
        Count: *mut usize,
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
        Flags: PCPH_ONLINE_JIT_CREATE_FLAGS,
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
        Flags: PCPH_ONLINE_JIT_COMPILE_FLAGS,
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
        Flags: PCPH_ONLINE_JIT_CUDA_SOURCE_FLAGS,
        SourceText: *mut *mut c_char,
        SourceSize: *mut usize,
    ) -> i32;
    pub fn PhOnlineJitFreeCudaSource(SourceText: *mut c_char);
    pub fn PhOnlineJitGetCudaPtxSupportedFlags(
        SupportedFlags: PPH_ONLINE_JIT_CUDA_PTX_FLAGS,
    ) -> i32;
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
