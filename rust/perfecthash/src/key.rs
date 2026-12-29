// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

use crate::{Error, PerfectHashKey, Table, MISS};
use perfecthash_sys as sys;
use std::mem::size_of;

type Context = *mut sys::PH_ONLINE_JIT_CONTEXT;
type Handle = *mut sys::PH_ONLINE_JIT_TABLE;

// Private supertrait ties key slices to the corresponding C layout and
// entry points. Downstream crates cannot supply arbitrary implementations.
pub trait Native: Copy + Send + Sync {
    type Raw;
    type Verification: Verification<Self>;
    const CREATE: unsafe extern "C" fn(
        Context,
        u32,
        *const Self::Raw,
        u64,
        u32,
        *mut Handle,
    ) -> i32;
    const BATCH: unsafe extern "C" fn(Handle, *const Self::Raw, usize, *mut u32) -> i32;
}

pub trait Verification<K>: Sized + Send + Sync {
    fn build(table: &Table<K>, keys: &[K]) -> Result<Self, Error>
    where
        K: PerfectHashKey;
    // The table must be live and the input/output lengths must agree.
    unsafe fn lookup(&self, table: Handle, keys: &[K], out: &mut [u32]) -> i32;
}

pub trait Packed: PerfectHashKey {
    type Entry: Copy + Send + Sync;
    const LOOKUP: unsafe extern "C" fn(
        Handle,
        *const Self,
        usize,
        *const sys::PH_ONLINE_JIT_VERIFY,
        *mut u32,
    ) -> i32;
    fn entry(self, slot: u32) -> Self::Entry;
    fn slot(entry: &Self::Entry) -> u32;
}

impl<K: Packed> Verification<K> for Vec<K::Entry> {
    fn build(table: &Table<K>, keys: &[K]) -> Result<Self, Error> {
        // Both solvers can assign slots in a different order from the input.
        // Packed entries select the native prefetch producer for D32 exact lookup.
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(keys.len())
            .map_err(|_| Error::AllocationFailed)?;
        entries.resize(keys.len(), keys[0].entry(MISS));
        let mut slots = [0; 512];
        for chunk in keys.chunks(slots.len()) {
            table.batch(chunk, &mut slots[..chunk.len()])?;
            for (&key, &slot) in chunk.iter().zip(&slots) {
                let entry = entries.get_mut(slot as usize).ok_or(Error::InvalidTable)?;
                if K::slot(entry) != MISS {
                    return Err(Error::InvalidTable);
                }
                *entry = key.entry(slot);
            }
        }
        Ok(entries)
    }

    unsafe fn lookup(&self, table: Handle, keys: &[K], out: &mut [u32]) -> i32 {
        let verify = sys::PH_ONLINE_JIT_VERIFY {
            SizeOfStruct: size_of::<sys::PH_ONLINE_JIT_VERIFY>() as u32,
            NumberOfSlots: self.len(),
            Entries: self.as_ptr().cast(),
            ..Default::default()
        };
        // SAFETY: K selects the matching packed entry layout. The slice and
        // verification entries live through this synchronous call.
        unsafe { K::LOOKUP(table, keys.as_ptr(), keys.len(), &verify, out.as_mut_ptr()) }
    }
}

impl Native for u32 {
    type Raw = u32;
    type Verification = Vec<sys::PH_ONLINE_JIT_ENTRY32>;
    const CREATE: unsafe extern "C" fn(Context, u32, *const Self, u64, u32, *mut Handle) -> i32 =
        sys::PhOnlineJitCreateTable32Ex;
    const BATCH: unsafe extern "C" fn(Handle, *const Self, usize, *mut u32) -> i32 =
        sys::PhOnlineJitIndex32Batch;
}

impl Packed for u32 {
    type Entry = sys::PH_ONLINE_JIT_ENTRY32;
    const LOOKUP: unsafe extern "C" fn(
        Handle,
        *const Self,
        usize,
        *const sys::PH_ONLINE_JIT_VERIFY,
        *mut u32,
    ) -> i32 = sys::PhOnlineJitLookupExact32;
    fn entry(self, slot: u32) -> Self::Entry {
        Self::Entry {
            Key: self,
            Row: slot,
        }
    }
    fn slot(entry: &Self::Entry) -> u32 {
        entry.Row
    }
}

impl Native for u64 {
    type Raw = u64;
    type Verification = Vec<sys::PH_ONLINE_JIT_ENTRY64>;
    const CREATE: unsafe extern "C" fn(Context, u32, *const Self, u64, u32, *mut Handle) -> i32 =
        sys::PhOnlineJitCreateTable64Ex;
    const BATCH: unsafe extern "C" fn(Handle, *const Self, usize, *mut u32) -> i32 =
        sys::PhOnlineJitIndex64Batch;
}

impl Packed for u64 {
    type Entry = sys::PH_ONLINE_JIT_ENTRY64;
    const LOOKUP: unsafe extern "C" fn(
        Handle,
        *const Self,
        usize,
        *const sys::PH_ONLINE_JIT_VERIFY,
        *mut u32,
    ) -> i32 = sys::PhOnlineJitLookupExact64;
    fn entry(self, slot: u32) -> Self::Entry {
        Self::Entry {
            Key: self,
            Row: slot,
            Reserved: 0,
        }
    }
    fn slot(entry: &Self::Entry) -> u32 {
        entry.Row
    }
}

#[cfg(all(
    perfecthash_index128,
    perfecthash_index128_batch,
    target_endian = "little"
))]
impl Native for u128 {
    // Little-endian u128 slices have Low followed by High exactly as in
    // repr(C) PH_KEY128. Check the stride and alignment before borrowing.
    type Raw = sys::PH_KEY128;
    type Verification = ();
    const CREATE: unsafe extern "C" fn(
        Context,
        u32,
        *const Self::Raw,
        u64,
        u32,
        *mut Handle,
    ) -> i32 = {
        assert!(size_of::<u128>() == size_of::<Self::Raw>());
        assert!(std::mem::align_of::<u128>() >= std::mem::align_of::<Self::Raw>());
        sys::PhOnlineJitCreateTable128Ex
    };
    const BATCH: unsafe extern "C" fn(Handle, *const Self::Raw, usize, *mut u32) -> i32 =
        sys::PhOnlineJitIndex128Batch;
}

#[cfg(all(
    perfecthash_index128,
    perfecthash_index128_batch,
    target_endian = "little"
))]
impl Verification<u128> for () {
    fn build(_: &Table<u128>, _: &[u128]) -> Result<Self, Error> {
        // The native table already owns the original pairs in slot order.
        Ok(())
    }

    unsafe fn lookup(&self, table: Handle, keys: &[u128], out: &mut [u32]) -> i32 {
        // SAFETY: same PH_KEY128 layout as in CREATE and BATCH above.
        unsafe {
            sys::PhOnlineJitFind128Batch(table, keys.as_ptr().cast(), keys.len(), out.as_mut_ptr())
        }
    }
}
