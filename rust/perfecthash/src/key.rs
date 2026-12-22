// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

use perfecthash_sys as sys;

type Context = *mut sys::PH_ONLINE_JIT_CONTEXT;
type Table = *mut sys::PH_ONLINE_JIT_TABLE;

// Private supertrait ties the key and entry layouts to the corresponding
// C signatures. Downstream crates cannot supply arbitrary implementations.
pub trait Native: Copy + Send + Sync {
    type Entry: Copy + Send + Sync;
    const CREATE: unsafe extern "C" fn(Context, u32, *const Self, u64, u32, *mut Table) -> i32;
    const BATCH: unsafe extern "C" fn(Table, *const Self, usize, *mut u32) -> i32;
    const LOOKUP: unsafe extern "C" fn(
        Table,
        *const Self,
        usize,
        *const sys::PH_ONLINE_JIT_VERIFY,
        *mut u32,
    ) -> i32;
    fn entry(self, slot: u32) -> Self::Entry;
    fn slot(entry: &Self::Entry) -> u32;
}

impl Native for u32 {
    type Entry = sys::PH_ONLINE_JIT_ENTRY32;
    const CREATE: unsafe extern "C" fn(Context, u32, *const Self, u64, u32, *mut Table) -> i32 =
        sys::PhOnlineJitCreateTable32Ex;
    const BATCH: unsafe extern "C" fn(Table, *const Self, usize, *mut u32) -> i32 =
        sys::PhOnlineJitIndex32Batch;
    const LOOKUP: unsafe extern "C" fn(
        Table,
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
    type Entry = sys::PH_ONLINE_JIT_ENTRY64;
    const CREATE: unsafe extern "C" fn(Context, u32, *const Self, u64, u32, *mut Table) -> i32 =
        sys::PhOnlineJitCreateTable64Ex;
    const BATCH: unsafe extern "C" fn(Table, *const Self, usize, *mut u32) -> i32 =
        sys::PhOnlineJitIndex64Batch;
    const LOOKUP: unsafe extern "C" fn(
        Table,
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
