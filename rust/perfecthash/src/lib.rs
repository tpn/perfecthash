// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

#![doc = include_str!("../README.md")]

mod error;
mod key;

use error::check;
pub use error::Error;
use key::Verification;
use perfecthash_sys as sys;
use std::ptr::{self, NonNull};
use std::sync::{Arc, Mutex, MutexGuard};

/// Exact lookup result for a nonmember.
pub const MISS: u32 = u32::MAX;

/// Supported original key widths. This trait is sealed.
pub trait PerfectHashKey: key::Native {}
impl PerfectHashKey for u32 {}
impl PerfectHashKey for u64 {}
#[cfg(all(
    perfecthash_index128,
    perfecthash_index128_batch,
    target_endian = "little"
))]
impl PerfectHashKey for u128 {}

/// A table over 32-bit keys.
pub type Table32 = Table<u32>;
/// A table over 64-bit keys.
pub type Table64 = Table<u64>;
#[cfg(all(
    perfecthash_index128,
    perfecthash_index128_batch,
    target_endian = "little"
))]
/// A table over 128-bit keys. The native table retains both limbs per key.
pub type Table128 = Table<u128>;

/// CHM hash selection. CompactPilot records this ID but uses its own hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum HashFunction {
    MultiplyShiftR = sys::PhOnlineJitHashMultiplyShiftR,
    MultiplyShiftRX = sys::PhOnlineJitHashMultiplyShiftRX,
    Mulshrolate2RX = sys::PhOnlineJitHashMulshrolate2RX,
    Mulshrolate4RX = sys::PhOnlineJitHashMulshrolate4RX,
    XorShiftMultiplyRX = sys::PhOnlineJitHashXorShiftMultiplyRX,
    MultiplyXorShiftMultiplyRX = sys::PhOnlineJitHashMultiplyXorShiftMultiplyRX,
}

/// Cache target for FastRange bank sizing.
#[cfg(perfecthash_fast_range_options)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum FastRangePreset {
    Auto = 0,
    L1 = 1,
    L2 = 2,
    L3 = 3,
}

/// Table construction algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableMode {
    /// Bipartite CHM supports zero. 64-bit keys must downsize to 32 bits.
    Chm01,
    /// Bucket and pilot solver with full-width 64-bit support.
    CompactPilot,
}

impl TableMode {
    fn solver_concurrency(self, requested: u32) -> u32 {
        // Unadapted CompactPilot pools may create detached workers when
        // the host overrides pthread defaults. A failed join would then
        // let them access the solver's stack after table creation returns.
        match self {
            // CHM workers race on shared graph and context state.
            Self::Chm01 => 1,
            Self::CompactPilot if cfg!(unix) && !sys::BUNDLED => 1,
            Self::CompactPilot => requested,
        }
    }

    fn check_count(self, count: usize) -> Result<(), Error> {
        // CHM rounds the number of edges up to a power of two and uses
        // twice as many vertices. Both counts must fit in native u32s.
        let max = match self {
            Self::Chm01 => 1 << 30,
            Self::CompactPilot => u32::MAX as usize,
        };
        match count {
            0 => Err(Error::EmptyKeys),
            n if n > max => Err(Error::TooManyKeys),
            _ => Ok(()),
        }
    }
}

#[test]
fn construction_limits_follow_solver_and_sdk() {
    for requested in [0, 1, 4] {
        let pilot = if sys::BUNDLED || cfg!(windows) {
            requested
        } else {
            1
        };
        assert_eq!(TableMode::CompactPilot.solver_concurrency(requested), pilot);
        assert_eq!(TableMode::Chm01.solver_concurrency(requested), 1);
    }
}

#[test]
fn chm_solve_budget_is_per_builder() -> Result<(), Error> {
    let mut ctx = Context::new()?;
    let input: Vec<u32> = (0..64u32).map(|i| i.wrapping_mul(2654435761)).collect();
    {
        let _lock = lifecycle();
        // SAFETY: the context is live and no builder holds it. With this
        // Philox seed, the first draw fails and a later one succeeds.
        check(unsafe { sys::PhOnlineJitSetDeterministicRngSeed(ctx.0.as_ref().0.as_ptr(), 1, 1) })?;
    }
    // The deterministic draw above targets this particular layout and hash.
    let builder = |ctx: &mut Context, attempts| {
        ctx.builder()
            .bipartite(true)
            .hash_function(HashFunction::MultiplyShiftRX)
            .max_solve_attempts(attempts)
            .compile(&input)
    };
    assert_eq!(
        builder(&mut ctx, 0).err(),
        Some(Error::HResult(0x80070057u32 as i32))
    );
    assert_eq!(
        builder(&mut ctx, 1).err(),
        Some(Error::HResult(
            sys::PH_ONLINE_JIT_E_MAXIMUM_SOLVE_ATTEMPTS_REACHED
        ))
    );
    ctx.builder()
        .bipartite(true)
        .hash_function(HashFunction::MultiplyShiftRX)
        .compile(&input)?;
    Ok(())
}

#[test]
fn chm_layout_defaults_and_overrides() -> Result<(), Error> {
    fn info(table: &Table32) -> Result<sys::PH_ONLINE_JIT_TABLE_INFO, Error> {
        let mut info = sys::PH_ONLINE_JIT_TABLE_INFO::default();
        // SAFETY: immutable published table and writable output.
        check(unsafe { sys::PhOnlineJitGetTableInfo(table.raw.as_ptr(), &mut info) })?;
        Ok(info)
    }
    let mut ctx = Context::new()?;
    let keys: Vec<_> = (0..1031u32).map(|i| i.wrapping_mul(2654435761)).collect();
    let default = ctx.builder().compile(&keys)?;
    let fast = info(&default)?;
    assert_eq!(fast.HashFunctionId, sys::PhOnlineJitHashXorShiftMultiplyRX);
    // FastRange masks the full assignment width. Bipartite Pow2 masks
    // the number of edges in each bank, rounded to a power of two.
    assert_eq!(fast.IndexMask, u16::MAX as u32);
    for table in [
        ctx.builder().bipartite(true).compile(&keys)?,
        ctx.builder()
            .bipartite(true)
            .create_flags(CreateFlags::FAST_RANGE)
            .create_flags(CreateFlags::default())
            .compile(&keys)?,
        ctx.builder()
            .create_flags(CreateFlags::FAST_RANGE)
            .fast_range(false)
            .compile(&keys)?,
    ] {
        let pow2 = info(&table)?;
        assert_eq!(pow2.IndexMask, 2047);
        assert_eq!(pow2.HashMask, 2047);
    }
    let full = ctx
        .builder()
        .fast_range(false)
        .create_flags(CreateFlags::FAST_RANGE | CreateFlags::NO_ASSIGNED16)
        .compile(&keys)?;
    assert_eq!(info(&full)?.IndexMask, u32::MAX);

    #[cfg(perfecthash_fast_range_options)]
    {
        // With 32K keys, Auto uses L1 and each preset has a distinct
        // total size. Allow for cache-line alignment and page skew.
        use FastRangePreset::*;
        let keys: Vec<_> = (0..32768u32).map(|i| i.wrapping_mul(2654435761)).collect();
        let mut count = |preset| -> Result<u64, Error> {
            let table = ctx
                .builder()
                .fast_range_ratios(0.5, 3.5)
                .fast_range_preset(preset)
                .compile(&keys)?;
            Ok(info(&table)?.NumberOfTableElements)
        };
        let (auto, l1, l2, l3) = (count(Auto)?, count(L1)?, count(L2)?, count(L3)?);
        assert_eq!(auto, l1);
        assert!(l2 < l3 && l3 < l1);
        let custom = ctx
            .builder()
            .fast_range_preset(L2)
            .fast_range_ratios(0.5, 3.5)
            .compile(&keys)?;
        assert!(info(&custom)?.NumberOfTableElements >= 4 * keys.len() as u64);
    }
    Ok(())
}

#[test]
fn key_count_limits() {
    for (mode, limit) in [
        (TableMode::Chm01, 1 << 30),
        (TableMode::CompactPilot, u32::MAX as usize),
    ] {
        assert_eq!(mode.check_count(0), Err(Error::EmptyKeys));
        assert_eq!(mode.check_count(limit), Ok(()));
        assert_eq!(mode.check_count(limit + 1), Err(Error::TooManyKeys));
    }
}

/// Native JIT selection. The bundled build supports RawDog. Explicit LLVM
/// requests fail for bipartite Chm01 and CompactPilot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Backend {
    Auto = sys::PhOnlineJitBackendAuto,
    RawDog = sys::PhOnlineJitBackendRawDogJit,
    Llvm = sys::PhOnlineJitBackendLlvmJit,
}

/// Logical keys per batch. Instruction width depends on the target CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VectorWidth {
    /// Native default (scalar for Chm01, 16 for CompactPilot).
    Auto = 0,
    Scalar = 1,
    X2 = 2,
    X4 = 4,
    X8 = 8,
    X16 = 16,
}

/// Optional table creation flags. Combine compatible flags with `|`.
/// Each constant requires support in the selected SDK header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CreateFlags(sys::PH_ONLINE_JIT_CREATE_FLAGS);

impl CreateFlags {
    /// Use FastRange for Chm01 (the default).
    pub const FAST_RANGE: Self = Self(sys::PH_ONLINE_JIT_CREATE_FLAGS::FAST_RANGE);
    /// Assign Chm01 slots in input order instead of sorting keys.
    pub const PRESERVE_KEY_ORDER: Self = Self(sys::PH_ONLINE_JIT_CREATE_FLAGS::PRESERVE_KEY_ORDER);
    /// The supplied keys are already in ascending order.
    pub const KEYS_ARE_SORTED: Self = Self(sys::PH_ONLINE_JIT_CREATE_FLAGS::KEYS_ARE_SORTED);
    /// Disable 16-bit Chm01 assignments even for small tables.
    pub const NO_ASSIGNED16: Self = Self(sys::PH_ONLINE_JIT_CREATE_FLAGS::NO_ASSIGNED16);
    /// Allow even seeds in the Chm01 solver.
    pub const DISABLE_ODD_SEEDS: Self = Self(sys::PH_ONLINE_JIT_CREATE_FLAGS::DISABLE_ODD_SEEDS);
    /// Use the CPU AES mapping for CompactPilot. Choose [`Backend::Auto`]
    /// to allow portable lookup on a CPU without hardware AES.
    #[cfg(perfecthash_pilot_aes)]
    pub const PILOT_AES: Self = Self(sys::PH_ONLINE_JIT_CREATE_FLAGS::PILOT_AES);
    /// Request skew between Chm01 banks. Implies FastRange.
    #[cfg(perfecthash_cache_skew)]
    pub const CACHE_SKEW: Self = Self(sys::PH_ONLINE_JIT_CREATE_FLAGS::CACHE_SKEW);
    /// Disable Chm01 bank skew. Implies FastRange.
    #[cfg(perfecthash_cache_skew)]
    pub const DISABLE_CACHE_SKEW: Self = Self(sys::PH_ONLINE_JIT_CREATE_FLAGS::DISABLE_CACHE_SKEW);
    /// Request large pages even for small tables. Allocation is best effort.
    #[cfg(perfecthash_large_pages)]
    pub const LARGE_PAGES: Self = Self(sys::PH_ONLINE_JIT_CREATE_FLAGS::LARGE_PAGES);
    /// Request ordinary pages for the lookup buffer.
    #[cfg(perfecthash_large_pages)]
    pub const DISABLE_LARGE_PAGES: Self =
        Self(sys::PH_ONLINE_JIT_CREATE_FLAGS::DISABLE_LARGE_PAGES);

    fn intersects(self, other: Self) -> bool {
        self.0.AsULong & other.0.AsULong != 0
    }

    fn remove(&mut self, other: Self) {
        self.0.AsULong &= !other.0.AsULong;
    }
}

impl std::ops::BitOr for CreateFlags {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Combine flags with `|`. The default is empty.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompileFlags(sys::PH_ONLINE_JIT_COMPILE_FLAGS);

impl CompileFlags {
    /// Reject an unsupported logical width instead of accepting a narrower one.
    pub const STRICT_VECTOR_WIDTH: Self =
        Self(sys::PH_ONLINE_JIT_COMPILE_FLAGS::STRICT_VECTOR_WIDTH);
    /// Request software prefetch for batches.
    pub const PREFETCH_BATCH: Self = Self(sys::PH_ONLINE_JIT_COMPILE_FLAGS::PREFETCH_BATCH);
    /// Require the CompactPilot D32 ring (Auto or X16, AVX2/AVX-512 or NEON).
    pub const DEEP_PREFETCH_BATCH: Self =
        Self(sys::PH_ONLINE_JIT_COMPILE_FLAGS::DEEP_PREFETCH_BATCH);
}

impl std::ops::BitOr for CompileFlags {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

// ComponentRelease tears down shared components only when the first
// factory closes. Retain that factory until the last overlapping context
// (including all of its tables) has gone away. Count ContextInner objects,
// not Arc references, so the last drop and a concurrent open are serialized.
struct Factories {
    first: Option<NonNull<sys::PH_ONLINE_JIT_CONTEXT>>,
    live: usize,
}

// SAFETY: handles are thread independent and only accessed under the lock.
unsafe impl Send for Factories {}

// Queries only read a stable table and never acquire this lock.
fn lifecycle() -> MutexGuard<'static, Factories> {
    static LOCK: Mutex<Factories> = Mutex::new(Factories {
        first: None,
        live: 0,
    });
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

struct ContextInner(NonNull<sys::PH_ONLINE_JIT_CONTEXT>);

// SAFETY: The native handles have no thread affinity. Every access to this
// context, including destruction on the last owner's thread, holds lifecycle().
unsafe impl Send for ContextInner {}
unsafe impl Sync for ContextInner {}

impl Drop for ContextInner {
    fn drop(&mut self) {
        let mut factories = lifecycle();
        factories.live -= 1;
        if factories.first != Some(self.0) {
            // SAFETY: last Arc, all dependent tables have been released.
            unsafe { sys::PhOnlineJitClose(self.0.as_ptr()) }
        }
        if factories.live == 0 {
            // SAFETY: no context can use this retained handle again.
            let first = factories.first.take().unwrap();
            unsafe { sys::PhOnlineJitClose(first.as_ptr()) }
        }
    }
}

/// Owns the native factory. Compiled tables keep it alive independently.
pub struct Context(Arc<ContextInner>);

impl Context {
    /// Open a factory and check the native hash ABI.
    pub fn new() -> Result<Self, Error> {
        let mut factories = lifecycle();
        // SAFETY: no inputs or preconditions.
        let version = unsafe { sys::PhOnlineJitGetHashAbiVersion() };
        if version != sys::PH_ONLINE_JIT_HASH_ABI_VERSION {
            return Err(Error::IncompatibleAbi(version));
        }
        let mut context = ptr::null_mut();
        // SAFETY: writable out pointer, transferred to exactly one owner.
        check(unsafe { sys::PhOnlineJitOpen(&mut context) })?;
        let handle = NonNull::new(context).ok_or(Error::InvalidTable)?;
        factories.first.get_or_insert(handle);
        factories.live += 1;
        Ok(Self(Arc::new(ContextInner(handle))))
    }

    /// Start with XorShiftMultiplyRX, FastRange Chm01, RawDog, a requested
    /// width of 16 and exact lookup enabled.
    pub fn builder(&mut self) -> TableBuilder<'_> {
        TableBuilder {
            context: &self.0,
            mode: TableMode::Chm01,
            hash: HashFunction::XorShiftMultiplyRX,
            fast_range: true,
            exact: true,
            backend: Backend::RawDog,
            width: VectorWidth::X16,
            create_flags: CreateFlags::default(),
            #[cfg(perfecthash_fast_range_options)]
            bank_options: (0.0, 0.0, 0),
            flags: CompileFlags::default(),
            max_concurrency: 0,
            max_solve_attempts: sys::PH_ONLINE_JIT_CPU_DEFAULT_MAX_SOLVE_ATTEMPTS,
        }
    }
}

/// Exclusively borrows its context until compilation finishes.
#[must_use]
pub struct TableBuilder<'a> {
    context: &'a Arc<ContextInner>,
    mode: TableMode,
    hash: HashFunction,
    fast_range: bool,
    exact: bool,
    backend: Backend,
    width: VectorWidth,
    create_flags: CreateFlags,
    #[cfg(perfecthash_fast_range_options)]
    bank_options: (f64, f64, u32),
    flags: CompileFlags,
    max_concurrency: u32,
    max_solve_attempts: u32,
}

impl TableBuilder<'_> {
    /// Choose the solver.
    pub fn mode(mut self, mode: TableMode) -> Self {
        self.mode = mode;
        self
    }

    /// Select CompactPilot or switch back to Chm01. CompactPilot ignores
    /// the Chm01 layout and bank sizing.
    pub fn compact_pilot(self, enabled: bool) -> Self {
        self.mode(if enabled {
            TableMode::CompactPilot
        } else {
            TableMode::Chm01
        })
    }

    /// Enable FastRange (default) or use power-of-two bipartite Chm01.
    pub fn fast_range(mut self, enabled: bool) -> Self {
        // An explicit layout overrides a previously supplied flag.
        self.create_flags.remove(CreateFlags::FAST_RANGE);
        self.fast_range = enabled;
        self
    }

    /// Select power-of-two bipartite Chm01. False restores FastRange.
    pub fn bipartite(self, enabled: bool) -> Self {
        self.fast_range(!enabled)
    }

    /// Enable checked membership (default). Disable it to skip the Rust
    /// verification array for index-only use. The native 128-bit table
    /// always retains its own keys.
    pub fn exact(mut self, enabled: bool) -> Self {
        self.exact = enabled;
        self
    }

    /// Select a curated hash.
    pub fn hash_function(mut self, hash: HashFunction) -> Self {
        self.hash = hash;
        self
    }

    /// Choose the compilation backend.
    pub fn backend(mut self, backend: Backend) -> Self {
        self.backend = backend;
        self
    }

    /// Set the requested logical batch width.
    pub fn vector_width(mut self, width: VectorWidth) -> Self {
        self.width = width;
        self
    }

    /// Replace the creation flags. [`CreateFlags::FAST_RANGE`] overrides
    /// a previous power-of-two layout. Incompatible combinations fail in
    /// `compile` with the native invalid argument HRESULT.
    pub fn create_flags(mut self, flags: CreateFlags) -> Self {
        self.create_flags = flags;
        self
    }

    /// Size the two FastRange Chm01 banks in elements per key. Zero derives
    /// that bank's size from the other. Two zeros restore default sizing.
    #[cfg(perfecthash_fast_range_options)]
    pub fn fast_range_ratios(mut self, bank1: f64, bank2: f64) -> Self {
        self.bank_options = (bank1, bank2, 0);
        self
    }

    /// Size FastRange banks for a cache target. Replaces any custom ratios.
    #[cfg(perfecthash_fast_range_options)]
    pub fn fast_range_preset(mut self, preset: FastRangePreset) -> Self {
        // The native enum reserves zero for no preset, before Auto.
        self.bank_options = (0.0, 0.0, preset as u32 + 1);
        self
    }

    /// Replace the set of compile flags.
    pub fn compile_flags(mut self, flags: CompileFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Cap CompactPilot construction workers (zero selects the native default).
    /// Chm01 always uses a single solver to avoid shared graph races.
    /// External Unix SDKs also use one CompactPilot worker because the host
    /// can override thread join behavior. This cap never limits queries.
    pub fn max_concurrency(mut self, limit: u32) -> Self {
        self.max_concurrency = limit;
        self
    }

    /// Set the positive Chm01 search budget (default 4096).
    /// CompactPilot has its own solver and ignores this setting.
    pub fn max_solve_attempts(mut self, limit: u32) -> Self {
        self.max_solve_attempts = limit;
        self
    }

    /// Solve and compile a nonempty set of distinct keys. The returned table
    /// owns any verification data and has no borrow of the input or context.
    ///
    /// For external Unix SDKs, Chm01 requires failure-safe thread pools.
    /// Legacy pools may terminate the process under thread limits before
    /// the requested solver concurrency takes effect.
    pub fn compile<K: PerfectHashKey>(self, keys: &[K]) -> Result<Table<K>, Error> {
        self.mode.check_count(keys.len())?;

        // Older SDKs can leave a stack pointer in native TLS on early
        // CHM failures. Isolate those calls until the worker exits. The
        // bundled library clears its TLS on every creation exit.
        let mut table = match self.mode {
            TableMode::Chm01 if !sys::BUNDLED => std::thread::scope(|scope| {
                std::thread::Builder::new()
                    .spawn_scoped(scope, || self.create(keys))
                    .map_err(|_| Error::WorkerUnavailable)?
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })?,
            TableMode::Chm01 | TableMode::CompactPilot => self.create(keys)?,
        };
        if self.exact {
            table.verification = Some(K::Verification::build(&table, keys)?);
        }
        Ok(table)
    }

    fn create<K: PerfectHashKey>(&self, keys: &[K]) -> Result<Table<K>, Error> {
        let fast_range = self.mode == TableMode::Chm01
            && (self.fast_range || self.create_flags.intersects(CreateFlags::FAST_RANGE));
        let layout = match self.mode {
            TableMode::Chm01 if fast_range => sys::PH_ONLINE_JIT_CREATE_FLAGS::FAST_RANGE,
            TableMode::Chm01 => sys::PH_ONLINE_JIT_CREATE_FLAGS::BIPARTITE,
            TableMode::CompactPilot => sys::PH_ONLINE_JIT_CREATE_FLAGS::COMPACT_PILOT,
        };
        let mut flags = self.create_flags;
        flags.remove(CreateFlags::FAST_RANGE);
        #[cfg(perfecthash_cache_skew)]
        if !fast_range
            && flags.intersects(CreateFlags::CACHE_SKEW | CreateFlags::DISABLE_CACHE_SKEW)
        {
            // Both skew flags would force FastRange even with a Pow2 request.
            return Err(Error::HResult(0x80070057u32 as i32));
        }
        let flags = flags.0 | layout;
        let concurrency = self.mode.solver_concurrency(self.max_concurrency);
        let lock = lifecycle();
        let context = self.context.0.as_ptr();
        let mut raw = ptr::null_mut();
        // SAFETY: exclusive lifecycle access, valid original-width keys for
        // the entire call. Neither solver retains the input slice.
        unsafe {
            check(sys::PhOnlineJitSetMaxConcurrency(context, concurrency))?;
            if self.mode == TableMode::Chm01 {
                check(sys::PhOnlineJitSetMaxSolveAttempts(
                    context,
                    self.max_solve_attempts,
                ))?;
            }
            // Bank sizing persists on the native context. Restore the
            // all-zero defaults before a plain, Pow2 or CompactPilot build.
            #[cfg(perfecthash_fast_range_options)]
            {
                let (bank1, bank2, preset) = if fast_range {
                    self.bank_options
                } else {
                    (0.0, 0.0, 0)
                };
                check(sys::PhOnlineJitSetFastRangeOptions(
                    context, bank1, bank2, preset,
                ))?;
            }
            check(K::CREATE(
                context,
                self.hash as u32,
                keys.as_ptr().cast(),
                keys.len() as u64,
                &flags,
                &mut raw,
            ))?;
        }
        let mut table = Table {
            raw: NonNull::new(raw).ok_or(Error::InvalidTable)?,
            _context: Arc::clone(self.context),
            len: keys.len(),
            verification: None,
            backend: Backend::Auto,
            width: VectorWidth::Auto,
        };
        let (mut backend, mut width) = (0, 0);
        // SAFETY: uniquely owned, unpublished table and writable outputs.
        let status = unsafe {
            sys::PhOnlineJitCompileTableEx(
                context,
                raw,
                self.backend as u32,
                self.width as u32,
                sys::PhOnlineJitMaxIsaAuto,
                &self.flags.0,
                &mut backend,
                &mut width,
            )
        };
        // Release before propagating errors: Table::drop takes the same lock.
        drop(lock);
        check(status)?;
        table.width = match width {
            1 => VectorWidth::Scalar,
            2 => VectorWidth::X2,
            4 => VectorWidth::X4,
            8 => VectorWidth::X8,
            16 => VectorWidth::X16,
            _ => return Err(Error::InvalidTable),
        };
        table.backend = match backend {
            sys::PhOnlineJitBackendAuto => Backend::Auto,
            sys::PhOnlineJitBackendRawDogJit => Backend::RawDog,
            sys::PhOnlineJitBackendLlvmJit => Backend::Llvm,
            _ => return Err(Error::InvalidTable),
        };
        Ok(table)
    }
}

/// Immutable JIT code and optional verification data, safe to share across threads.
pub struct Table<K: PerfectHashKey> {
    raw: NonNull<sys::PH_ONLINE_JIT_TABLE>,
    _context: Arc<ContextInner>,
    len: usize,
    verification: Option<K::Verification>,
    backend: Backend,
    width: VectorWidth,
}

// SAFETY: PerfectHashOnlineJit.h permits concurrent lookups on stable
// tables. Compilation finishes before publication. There is no recompile,
// the verification entries are immutable, and Drop requires exclusive access.
// Native per-query scratch lives on the calling thread's stack.
unsafe impl<K: PerfectHashKey> Send for Table<K> {}
unsafe impl<K: PerfectHashKey> Sync for Table<K> {}

impl<K: PerfectHashKey> Drop for Table<K> {
    fn drop(&mut self) {
        let _lock = lifecycle();
        // SAFETY: sole owner, no outstanding queries. The context Arc is
        // dropped after this method returns and releases the lock.
        unsafe { sys::PhOnlineJitReleaseTable(self.raw.as_ptr()) }
    }
}

impl<K: PerfectHashKey> Table<K> {
    /// Number of distinct keys used to build the table.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the table has no keys. Construction requires at least one.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether checked membership is enabled.
    pub fn is_exact(&self) -> bool {
        self.verification.is_some()
    }

    /// Effective logical width selected by the native compiler.
    pub fn vector_width(&self) -> VectorWidth {
        self.width
    }

    /// Effective backend. Auto indicates portable CompactPilot lookup.
    pub fn backend(&self) -> Backend {
        self.backend
    }

    fn batch(&self, keys: &[K], out: &mut [u32]) -> Result<(), Error> {
        if keys.len() != out.len() {
            return Err(Error::LengthMismatch);
        }
        if keys.is_empty() {
            return Ok(());
        }
        // SAFETY: matching key width, equal lengths, disjoint slices.
        check(unsafe {
            K::BATCH(
                self.raw.as_ptr(),
                keys.as_ptr().cast(),
                keys.len(),
                out.as_mut_ptr(),
            )
        })
    }

    /// Write the slot for each member and [`MISS`] otherwise. Both slices
    /// must have the same length. Compares full original keys, even for CHM
    /// projections. Returns [`Error::ExactLookupDisabled`] on index-only tables.
    pub fn lookup_exact(&self, keys: &[K], out: &mut [u32]) -> Result<(), Error> {
        let verification = self
            .verification
            .as_ref()
            .ok_or(Error::ExactLookupDisabled)?;
        if keys.len() != out.len() {
            return Err(Error::LengthMismatch);
        }
        if keys.is_empty() {
            return Ok(());
        }
        // SAFETY: live table with matching verification data, equal
        // lengths, disjoint slices and the key layout selected by K.
        check(unsafe { verification.lookup(self.raw.as_ptr(), keys, out) })
    }

    /// Return a member's slot or `None` for a miss.
    pub fn lookup_one(&self, key: K) -> Result<Option<u32>, Error> {
        let mut out = [MISS];
        self.lookup_exact(&[key], &mut out)?;
        Ok((out[0] != MISS).then_some(out[0]))
    }
}

impl Table32 {
    /// Width-specific spelling of [`Self::lookup_exact`].
    #[inline]
    pub fn lookup_exact_32(&self, keys: &[u32], out: &mut [u32]) -> Result<(), Error> {
        self.lookup_exact(keys, out)
    }

    /// Fast index for a known member. For arbitrary keys use [`Self::lookup_one`].
    /// A nonmember can alias a member or yield an out-of-range slot.
    #[inline]
    pub fn index(&self, key: u32) -> u32 {
        let mut slot = MISS;
        // SAFETY: stable 32-bit table and writable slot.
        let status = unsafe { sys::PhOnlineJitIndex32(self.raw.as_ptr(), key, &mut slot) };
        if status < 0 {
            MISS
        } else {
            slot
        }
    }

    /// Index known members without allocating. OnlineJit dispatches to
    /// the compiled batch kernel (x16/x8/x4/x2 plus a scalar tail) in a
    /// single call so that prefetch can look ahead across vector boundaries.
    pub fn index_many(&self, keys: &[u32], out: &mut [u32]) -> Result<(), Error> {
        self.batch(keys, out)
    }

    /// Index known members on an asymmetric FastRange Chm01 table.
    /// Prefetch bank 2 with a 64-key lead for this call only. Unsupported
    /// layouts, including banks that round to equal sizes, return an error.
    #[cfg(perfecthash_streaming)]
    pub fn index_many_streaming(&self, keys: &[u32], out: &mut [u32]) -> Result<(), Error> {
        if keys.len() != out.len() {
            return Err(Error::LengthMismatch);
        }
        // SAFETY: stable 32-bit table, equal lengths, disjoint slices.
        // Even for empty slices the native call checks the layout.
        check(unsafe {
            sys::PhOnlineJitIndex32BatchStreaming(
                self.raw.as_ptr(),
                keys.as_ptr(),
                keys.len(),
                out.as_mut_ptr(),
            )
        })
    }
}

impl Table64 {
    /// Width-specific spelling of [`Self::lookup_exact`].
    #[inline]
    pub fn lookup_exact_64(&self, keys: &[u64], out: &mut [u32]) -> Result<(), Error> {
        self.lookup_exact(keys, out)
    }

    /// Index a known member. Use [`Self::lookup_one`] to check membership.
    #[inline]
    pub fn index64(&self, key: u64) -> Result<u32, Error> {
        let mut slot = MISS;
        // SAFETY: stable 64-bit table and writable slot.
        check(unsafe { sys::PhOnlineJitIndex64(self.raw.as_ptr(), key, &mut slot) })?;
        Ok(slot)
    }

    /// Index known members through the native 64-bit batch kernel.
    pub fn index_many(&self, keys: &[u64], out: &mut [u32]) -> Result<(), Error> {
        self.batch(keys, out)
    }
}

#[cfg(all(
    perfecthash_index128,
    perfecthash_index128_batch,
    target_endian = "little"
))]
impl Table128 {
    /// Width-specific spelling of [`Self::lookup_exact`].
    #[inline]
    pub fn lookup_exact_128(&self, keys: &[u128], out: &mut [u32]) -> Result<(), Error> {
        self.lookup_exact(keys, out)
    }

    /// Index a known member. Use [`Self::lookup_one`] to check membership.
    #[inline]
    pub fn index128(&self, key: u128) -> Result<u32, Error> {
        let mut slot = MISS;
        let pair = sys::PH_KEY128 {
            Low: key as u64,
            High: (key >> 64) as u64,
        };
        // SAFETY: stable 128-bit table, both limbs by value and writable slot.
        check(unsafe { sys::PhOnlineJitIndex128(self.raw.as_ptr(), pair, &mut slot) })?;
        Ok(slot)
    }

    /// Index known members through the native 128-bit batch kernel.
    pub fn index_many(&self, keys: &[u128], out: &mut [u32]) -> Result<(), Error> {
        self.batch(keys, out)
    }
}
